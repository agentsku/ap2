import httpx2
import pytest
from ucp.client import CircuitBreaker, UCPClient
from ucp.core import ConflictError, RequestContext, UCPError
from ucp.jose import LocalSigner, published_jwks
from ucp.protocol import verify_order_webhook
from ucp.server import KeyRing, RequestPipeline, Shop, dispatch_outbox
from ucp.testing import (
    FakeAgentIdentity,
    FakePaymentPort,
    StaticProfileFetcher,
    create_fake_shop,
    fake_payment,
)
from ucp.testing.stores import FakeIdempotencyStore
from ucp.transports import rest
from ucp.transports._asgi import decode_asgi_headers, read_asgi_body

from ap2 import Party, PaymentInstrument, close_mandate, closed_checkout_mandate
from ap2.testing import DEMO_MERCHANT, create_fake_ap2_shop
from ap2.ucp import (
    AP2_EXTENSION,
    AP2ClientExtension,
    AP2Extension,
    build_ap2_payment,
    checkout_nonce,
    mandate_fields,
    verify_merchant_authorization,
)

BASE = "https://shop.example"
CTX = RequestContext("https://agent.example")
LINES = [{"item": {"id": "sku-sneakers-42"}, "quantity": 1}]
CREATE = {"checkout": {"line_items": LINES}}


class Buyer:
    def __init__(self):
        self.key = LocalSigner.generate(kid="buyer")

    async def resolve(self, checkout_id: str, ctx: RequestContext):
        return self.key.public_jwk()


async def test_signed_checkout_rotation_and_webhook():
    agent = FakeAgentIdentity.create()
    doc = agent.profile_document()
    webhook = "https://agent.example/hooks/orders"
    doc["ucp"]["capabilities"]["dev.ucp.shopping.order"][0]["config"] = {"webhook_url": webhook}
    buyer = Buyer()
    shop = create_fake_ap2_shop(user_keys=buyer, payment_mode="timeout")
    old = LocalSigner.generate(kid="old")
    shop.keys = KeyRing(old)
    pipeline = RequestPipeline(
        shop,
        profile_fetcher=StaticProfileFetcher({agent.profile_url: doc}),
        idempotency=FakeIdempotencyStore(),
    )
    app = rest.create_app(shop, pipeline=pipeline, mcp_path="/mcp")
    async with (
        httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app)) as http,
        UCPClient(
            agent_profile_url=agent.profile_url,
            signer=agent.key,
            http=http,
            circuit_breaker=CircuitBreaker(failure_threshold=1),
            extensions=[AP2ClientExtension()],
        ) as client,
    ):
        merchant = await client.discover(BASE)
        assert merchant.profile.binding_for("rest") and merchant.profile.binding_for("mcp")
        original = (await merchant.create_checkout(line_items=LINES, idempotency_key="create")).data
        replay = (await merchant.create_checkout(line_items=LINES, idempotency_key="create")).data
        assert replay.raw == original.raw
        assert checkout_nonce(original) and original.version == 1
        current = (await merchant.update_checkout(original.id, line_items=LINES, version=1)).data
        assert checkout_nonce(current) != checkout_nonce(original) and current.version == 2
        shop.keys = KeyRing(LocalSigner.generate(kid="new"), old)

        async def sign(checkout, key):
            token = verify_merchant_authorization(
                checkout.raw, signing_keys=merchant.profile.signing_keys
            )
            nonce = checkout_nonce(checkout)
            assert nonce
            return await close_mandate(closed_checkout_mandate(token), signer=key, nonce=nonce)

        for bad in [await sign(original, buyer.key), await sign(current, agent.key)]:
            with pytest.raises(UCPError) as err:
                await merchant.complete_checkout(
                    current.id,
                    payment=fake_payment(),
                    extension_fields=mandate_fields(bad),
                    require_capability=AP2_EXTENSION,
                    idempotency_key="pay",
                )
            assert err.value.http_status == 400 and err.value.messages
        pending = (
            await merchant.complete_checkout(
                current.id,
                version=2,
                payment=await build_ap2_payment(
                    current.raw,
                    signing_keys=merchant.profile.signing_keys,
                    signer=buyer.key,
                    payee=DEMO_MERCHANT,
                    instrument=PaymentInstrument(id="card", type="card"),
                    handler_id="demo",
                ),
                extension_fields=mandate_fields(await sign(current, buyer.key)),
                require_capability=AP2_EXTENSION,
                idempotency_key="pay",
            )
        ).data
        assert pending.status == "complete_in_progress"
        assert checkout_nonce(pending) is None
        completed = await shop.reconcile_checkout(current.id)
        assert completed == await shop.reconcile_checkout(current.id)
        order_id = completed["order"]["id"]
        assert (await merchant.get_order(order_id)).data.checkout_id == current.id
        with pytest.raises(UCPError):
            await shop.handle_operation("get_order", {"id": order_id}, CTX)
    assert shop.outbox and len(await shop.outbox.pending()) == 1
    assert (await shop.outbox.pending())[0].destination_url == webhook
    received = []

    async def receiver(scope, receive, send):
        body = await read_asgi_body(receive, max_bytes=1_048_576)
        assert scope["path"] == "/hooks/orders"
        assert shop.keys
        event = verify_order_webhook(
            url=webhook,
            headers=decode_asgi_headers(scope),
            body=body,
            signing_keys=published_jwks(shop.keys),
            merchant_host="shop.example",
        )
        received.append(event)
        await send({"type": "http.response.start", "status": 202, "headers": []})
        await send({"type": "http.response.body", "body": b""})

    async with httpx2.AsyncClient(transport=httpx2.ASGITransport(app=receiver)) as http:
        assert await dispatch_outbox(shop.outbox, http=http, signer=shop.keys) == 1
    assert received[0].order.id == order_id and received[0].event_type == "order.created"


async def test_invalid_mutations_and_decline():
    """BUG-08: the declined checkout was re-offered, so a retry reaches the provider again."""

    class Declines(FakePaymentPort):
        async def authorize(self, checkout, instrument, key):
            return {"status": "failed"}

    shop = create_fake_shop()
    shop.payment = Declines()
    created = await shop.handle_operation("create_checkout", CREATE, CTX)
    for field in ["status", "_user_jwk", "_nonce", "totals", "id", "version"]:
        with pytest.raises(UCPError):
            await shop.handle_operation(
                "update_checkout", {"id": created["id"], "checkout": {field: "completed"}}, CTX
            )
    for lines in [[{"sku_id": "fake"}], [{"quantity": -1}], ["x"]]:
        with pytest.raises(UCPError):
            await shop.handle_operation("create_checkout", {"checkout": {"line_items": lines}}, CTX)
    assert await shop.handle_operation("get_checkout", {"id": created["id"]}, CTX) == created
    with pytest.raises(UCPError, match="declined"):
        await shop.handle_operation(
            "complete_checkout", {"id": created["id"], "checkout": {"payment": fake_payment()}}, CTX
        )
    with pytest.raises(UCPError, match="declined"):
        await shop.handle_operation(
            "complete_checkout", {"id": created["id"], "checkout": {"payment": fake_payment()}}, CTX
        )
    shop.payment = None
    with pytest.raises(UCPError, match="provider"):
        await shop.handle_operation(
            "complete_checkout", {"id": created["id"], "checkout": {"payment": fake_payment()}}, CTX
        )
    with pytest.raises(ValueError):
        Shop(extensions=[AP2Extension(merchant=Party(name="only"), user_keys=Buyer())])
    with pytest.raises(UCPError):
        await shop.handle_operation("get_product", {}, CTX)


async def test_ap2_requires_both_proofs_and_exact_instrument():
    """Checks, in order:

    - Malformed payments fail request validation before any mandate work (PROTO-05).
    - BUG-08: re-offered, freshly sealed.
    """
    buyer = Buyer()
    shop = create_fake_ap2_shop(user_keys=buyer)
    assert shop.keys
    keys = published_jwks(shop.keys)
    created = await shop.handle_operation("create_checkout", CREATE, CTX)
    signed = verify_merchant_authorization(created, signing_keys=keys)
    mandate = await close_mandate(
        closed_checkout_mandate(signed), signer=buyer.key, nonce=created["ap2"]["nonce"]
    )

    async def attempt(payment):
        return await shop.handle_operation(
            "complete_checkout",
            {
                "id": created["id"],
                "checkout": {"ap2": {"checkout_mandate": mandate}, "payment": payment},
            },
            CTX,
        )

    for invalid in [{}, {"instruments": [{}]}]:
        with pytest.raises(UCPError) as err:
            await attempt(invalid)
        assert err.value.reason == "invalid_request"
    payment = await build_ap2_payment(
        created,
        signing_keys=keys,
        signer=buyer.key,
        payee=DEMO_MERCHANT,
        instrument=PaymentInstrument(id="card", type="card"),
        handler_id="handler",
    )
    payment["instruments"][0]["id"] = "different-card"
    with pytest.raises(UCPError, match="Payment mandate rejected"):
        await attempt(payment)
    assert isinstance(shop.payment, FakePaymentPort)
    assert not shop.payment._records
    reoffered = await shop.handle_operation("get_checkout", {"id": created["id"]}, CTX)
    assert reoffered["status"] == "ready_for_complete"
    assert reoffered["ap2"]["nonce"] != created["ap2"]["nonce"]


async def test_restart_cannot_downgrade_or_replace_buyer_key():
    """Restarted with AP2 merely optional: the persisted lock must still be enforced."""
    buyer = Buyer()
    first = create_fake_ap2_shop(user_keys=buyer)
    created = await first.handle_operation("create_checkout", CREATE, CTX)
    cid = created["id"]
    assert first.keys and first.checkout
    public = published_jwks(first.keys)
    claim = closed_checkout_mandate(verify_merchant_authorization(created, signing_keys=public))
    attacker = LocalSigner.generate(kid="attacker")
    forged = await close_mandate(claim, signer=attacker, nonce=created["ap2"]["nonce"])
    restarted = Shop(
        checkout=first.checkout,
        payment=first.payment,
        keys=first.keys,
        extensions=[AP2Extension(merchant=DEMO_MERCHANT, user_keys=buyer, policy="optional")],
    )
    assert await restarted.handle_operation("get_checkout", {"id": cid}, CTX) == created
    with pytest.raises(UCPError):
        await restarted.handle_operation(
            "get_checkout", {"id": cid}, RequestContext("https://other.example")
        )
    with pytest.raises(ConflictError):
        await restarted.handle_operation(
            "update_checkout", {"id": cid, "checkout": {"version": 2}}, CTX
        )
    for patch, reason in [
        ({}, "mandate_required"),
        (
            {"_user_jwk": attacker.public_jwk(), "ap2": {"checkout_mandate": forged}},
            "invalid_request",
        ),
        ({"ap2": {"checkout_mandate": forged}}, "mandate_invalid_signature"),
    ]:
        with pytest.raises(UCPError) as err:
            await restarted.handle_operation(
                "complete_checkout",
                {"id": cid, "checkout": {"payment": fake_payment(), **patch}},
                CTX,
            )
        assert err.value.reason == reason
    assert isinstance(first.payment, FakePaymentPort)
    assert not first.payment._records
