"""Regression and branch-coverage tests for v0.2.0 security, AP2, and client updates."""

from datetime import UTC, datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

import httpcore2
import httpx2
import pytest
from ucp.client import UCPClient
from ucp.client.profile_fetcher import _SSRFGuardedBackend
from ucp.core import RequestContext
from ucp.jose import JOSEError, JWSAlgorithm, LocalSigner, published_jwks
from ucp.protocol import sign_order_webhook, verify_order_webhook
from ucp.server import KeyRing, OutboxEvent, PipelineConfig, RequestPipeline, dispatch_outbox
from ucp.testing import (
    FakeAgentIdentity,
    StaticProfileFetcher,
    assert_signer_contract,
    create_fake_shop,
)
from ucp.testing.stores import FakeAuditStore, FakeIdempotencyStore, FakeOutboxStore
from ucp.transports import rest

from ap2 import (
    PISP,
    AcceptableItem,
    AgentRecurrenceConstraint,
    AllowedMerchantsConstraint,
    AllowedPISPsConstraint,
    AmountRangeConstraint,
    BudgetConstraint,
    LineItemRequirement,
    LineItemsConstraint,
    OpenCheckoutMandate,
    OpenPaymentMandate,
    Party,
    PaymentAmount,
    PaymentContext,
    PaymentInstrument,
    close_mandate,
    closed_checkout_mandate,
    closed_payment_mandate,
    issue_checkout_receipt,
    issue_open_mandate,
    issue_payment_receipt,
    issue_receipt,
    verify_payment_mandate,
    verify_receipt,
)
from ap2.sdjwt import ARRAY_DIGEST_KEY, disclosure_digest, make_disclosure, resolve_delegate_payload
from ap2.testing import DEMO_MERCHANT, create_fake_ap2_shop
from ap2.ucp import (
    AP2ClientExtension,
    complete_ap2_checkout,
    sign_merchant_authorization,
)
from ap2.verifier import MandateVerificationError, next_recurrence_due


def test_sdjwt_nested_disclosures_and_claim_shadowing() -> None:
    """Checks, in order:

    - Claim shadowing rejected.
    - Duplicate digest reference rejected.
    """
    d_item = make_disclosure({"id": "sku-1"}, salt="s1")
    d_prop = make_disclosure("extra", name="note", salt="s2")
    inner = {
        "vct": "mandate.checkout.open.1",
        "items": [{ARRAY_DIGEST_KEY: disclosure_digest(d_item)}],
        "_sd": [disclosure_digest(d_prop)],
    }
    d_root = make_disclosure(inner, salt="s0")
    payload = {"delegate_payload": [{ARRAY_DIGEST_KEY: disclosure_digest(d_root)}]}
    resolved = resolve_delegate_payload(payload, (d_root, d_item, d_prop))
    assert resolved == {
        "vct": "mandate.checkout.open.1",
        "items": [{"id": "sku-1"}],
        "note": "extra",
    }

    d_shadow = make_disclosure("evil", name="vct", salt="s3")
    shadow_inner = {"vct": "mandate.checkout.open.1", "_sd": [disclosure_digest(d_shadow)]}
    d_shadow_root = make_disclosure(shadow_inner, salt="s4")
    with pytest.raises(JOSEError, match="shadows"):
        resolve_delegate_payload(
            {"delegate_payload": [{ARRAY_DIGEST_KEY: disclosure_digest(d_shadow_root)}]},
            (d_shadow_root, d_shadow),
        )

    dup_inner = {
        "items": [
            {ARRAY_DIGEST_KEY: disclosure_digest(d_item)},
            {ARRAY_DIGEST_KEY: disclosure_digest(d_item)},
        ]
    }
    d_dup_root = make_disclosure(dup_inner, salt="s5")
    with pytest.raises(JOSEError, match="Duplicate"):
        resolve_delegate_payload(
            {"delegate_payload": [{ARRAY_DIGEST_KEY: disclosure_digest(d_dup_root)}]},
            (d_dup_root, d_item),
        )


async def test_recurrence_frequencies_zoneinfo_and_offline_budget() -> None:
    tz = ZoneInfo("Asia/Tbilisi")
    anchor = datetime(2026, 1, 31, 1, 0, tzinfo=tz)
    assert next_recurrence_due(anchor, "ON_DEMAND", 1) is None
    for freq in ("DAILY", "WEEKLY", "BIWEEKLY", "MONTHLY", "QUARTERLY", "ANNUALLY"):
        assert next_recurrence_due(anchor, freq, 2) is not None
        assert next_recurrence_due(datetime(2026, 1, 31, 12, tzinfo=UTC), freq, 2) is not None

    with pytest.raises(MandateVerificationError, match="Missing recurrence"):
        next_recurrence_due(datetime(2026, 1, 31, 12), "MONTHLY", 1)
    with pytest.raises(MandateVerificationError, match="Unknown recurrence"):
        next_recurrence_due(anchor, "HOURLY", 1)
    with pytest.raises(MandateVerificationError, match="Unknown recurrence"):
        next_recurrence_due(datetime(2026, 1, 31, 12, tzinfo=UTC), "HOURLY", 1)

    user = LocalSigner.generate(kid="user")
    agent = LocalSigner.generate(kid="agent")
    merchant = LocalSigner.generate(kid="merchant")
    now = datetime(2026, 3, 1, 12, 0, tzinfo=UTC)
    chk_payload = {
        "ucp": {"version": "2026-08-25"},
        "id": "chk-1",
        "status": "ready_for_complete",
        "currency": "USD",
        "links": [],
        "line_items": [
            {
                "id": "li-1",
                "item": {"id": "sku-1", "title": "A", "price": 500},
                "quantity": 1,
                "totals": [{"type": "total", "amount": 500}],
            }
        ],
        "totals": [{"type": "total", "amount": 500}],
    }
    detached = await sign_merchant_authorization(chk_payload, signer=merchant)
    from ucp.jose import b64url_encode, jcs

    chk_jwt = detached.replace("..", f".{b64url_encode(jcs(chk_payload))}.")
    open_pay = await issue_open_mandate(
        OpenPaymentMandate(
            constraints=(
                BudgetConstraint(max=1000, currency="USD"),
                AllowedPISPsConstraint(allowed=(PISP(domain_name="PISP.EXAMPLE."),)),
                AgentRecurrenceConstraint(frequency="ON_DEMAND", max_occurrences=3),
            )
        ),
        signer=user,
        agent_jwk=agent.public_jwk(),
        issued_at=now,
        expires_at=now + timedelta(days=30),
    )
    closed_pay = await close_mandate(
        closed_payment_mandate(
            closed_checkout_mandate(chk_jwt),
            payee=Party(id="shop", website="https://shop.example"),
            amount=PaymentAmount(amount=500, currency="USD"),
            instrument=PaymentInstrument(id="card", type="card"),
        ),
        signer=agent,
        nonce="n-1",
        issued_at=now,
        open_mandate=open_pay,
    )
    verified = verify_payment_mandate(
        closed_pay,
        user_jwk=user.public_jwk(),
        nonce="n-1",
        validation_only=True,
        context=PaymentContext(
            pisp=PISP(domain_name="pisp.example"),
            prior_occurrences=0,
            budget_spent={"USD": 0},
        ),
        now=now,
    )
    assert verified.reserved is False


async def test_ssrf_backend_multi_ip_fallback_and_discovered_shop_ap2_helper() -> None:
    """Invalid negative Content-Length rejected cleanly."""
    attempts: list[str] = []

    class FlakyFirstIP(httpcore2.AsyncNetworkBackend):
        async def connect_tcp(
            self,
            host: str,
            port: int,
            timeout: float | None = None,  # noqa: ASYNC109 - httpcore2 backend interface
            local_address: str | None = None,
            socket_options: Any = None,
        ) -> Any:
            del port, timeout, local_address, socket_options
            attempts.append(host)
            if host == "93.184.216.34":
                raise OSError("unreachable")
            return object()

    backend = _SSRFGuardedBackend(
        lambda _h, _p: ["93.184.216.34", "93.184.216.35"], inner=FlakyFirstIP()
    )
    await backend.connect_tcp("dual.example", 443)
    assert attempts == ["93.184.216.34", "93.184.216.35"]

    class Buyer:
        def __init__(self) -> None:
            self.key = LocalSigner.generate(kid="buyer")

        async def resolve(self, checkout_id: str, ctx: RequestContext):
            del checkout_id, ctx
            return self.key.public_jwk()

    agent = FakeAgentIdentity.create()
    buyer = Buyer()
    shop = create_fake_ap2_shop(user_keys=buyer)
    shop.keys = KeyRing(LocalSigner.generate(kid="m1"))
    pipe = RequestPipeline(
        shop,
        profile_fetcher=StaticProfileFetcher({agent.profile_url: agent.profile_document()}),
        idempotency=FakeIdempotencyStore(),
    )
    app = rest.create_app(shop, pipeline=pipe)
    async with (
        httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app)) as http,
        UCPClient(
            agent_profile_url=agent.profile_url,
            signer=agent.key,
            http=http,
            extensions=[AP2ClientExtension()],
        ) as client,
    ):
        merchant = await client.discover("https://shop.example")
        cart = (
            await merchant.create_cart(
                line_items=[{"item": {"id": "sku-sneakers-42"}, "quantity": 1}]
            )
        ).data
        assert (await merchant.get_cart(cart.id)).data.id == cart.id
        await merchant.update_cart(
            cart.id, line_items=[{"item": {"id": "sku-sneakers-42"}, "quantity": 2}]
        )
        await merchant.cancel_cart(cart.id)

        chk = (
            await merchant.create_checkout(
                line_items=[{"item": {"id": "sku-sneakers-42"}, "quantity": 1}]
            )
        ).data
        completed = (
            await complete_ap2_checkout(
                merchant,
                chk,
                signer=buyer.key,
                payee=DEMO_MERCHANT,
                instrument=PaymentInstrument(id="card", type="card"),
                handler_id="demo",
            )
        ).data
        assert completed.status == "completed"
        bad_cl = await http.post(
            "https://shop.example/ucp/carts",
            headers={"Content-Length": "-5"},
            content=b"{}",
        )
        assert bad_cl.status_code == 400


async def test_unified_signer_single_pass_kms_and_bare_signing_key() -> None:
    """Checks, in order:

    - Single-pass detached merchant authorization via KMS Signer.
    - Single-pass webhook signing via KMS Signer.
    - End-to-end delegated AP2 checkout + outbox using async KMSSigner on client & server.
    - Bare LocalSigner also works directly on Shop(keys=...).
    - Exactly 1 merchant signature for create_checkout (no speculative double-sign).
    """

    class KMSSigner:
        """Async KMS-style `Signer` (never exposes private key; tracks single-pass calls)."""

        def __init__(self, active: LocalSigner, *retiring: LocalSigner) -> None:
            self._ring = KeyRing(active, *retiring)
            self.sign_calls = 0

        @property
        def kid(self) -> str:
            return self._ring.kid

        @property
        def alg(self) -> JWSAlgorithm:
            return self._ring.alg

        def public_jwk(self) -> dict[str, Any]:
            return self._ring.public_jwk()

        def public_jwks(self) -> list[dict[str, Any]]:
            return self._ring.public_jwks()

        async def sign(self, data: bytes) -> bytes:
            self.sign_calls += 1
            return await self._ring.sign(data)

    k_old = LocalSigner.generate(kid="m-old")
    k_active = LocalSigner.generate(kid="m-active")
    kms_merchant = KMSSigner(k_active, k_old)
    await assert_signer_contract(k_active)
    await assert_signer_contract(KeyRing(k_active, k_old))
    await assert_signer_contract(kms_merchant)
    kms_merchant.sign_calls = 0

    auth = await sign_merchant_authorization({"id": "c1"}, signer=kms_merchant)
    assert auth.count(".") == 2 and kms_merchant.sign_calls == 1

    body = b'{"event_type":"order.created","order":{"ucp":{"version":"2026-08-25"},"id":"o1","checkout_id":"c1","permalink_url":"https://shop.example/orders/o1","line_items":[],"fulfillment":{},"currency":"USD","totals":[{"type":"total","amount":100}]}}'
    wh_headers = await sign_order_webhook(
        url="https://agent.example/hook", body=body, signer=kms_merchant, webhook_id="wh-1"
    )
    assert kms_merchant.sign_calls == 2
    ev = verify_order_webhook(
        url="https://agent.example/hook",
        headers=wh_headers,
        body=body,
        signing_keys=published_jwks(kms_merchant),
        merchant_host="shop.example",
    )
    assert ev.order.id == "o1"

    user_kms = KMSSigner(LocalSigner.generate(kid="buyer-kms"))
    agent_raw = LocalSigner.generate(kid="agent-kms")
    agent_kms = KMSSigner(agent_raw)
    agent_doc = {
        "ucp": {
            "version": "2026-08-25",
            "services": {},
            "capabilities": {
                "dev.ucp.shopping.checkout": [{"version": "2026-08-25"}],
                "dev.ucp.common.payment.ap2_mandate": [
                    {"version": "2026-08-25", "extends": "dev.ucp.shopping.checkout"}
                ],
            },
            "payment_handlers": {},
        },
        "keys": published_jwks(agent_kms),
    }

    class KMSBuyerResolver:
        async def resolve(self, checkout_id: str, ctx: RequestContext):
            del checkout_id, ctx
            return (published_jwks(user_kms))[0]

    bare_shop = create_fake_ap2_shop(user_keys=KMSBuyerResolver())
    bare_shop.keys = LocalSigner.generate(kid="bare-key")
    assert len((await bare_shop.profile_document())["keys"]) == 1

    shop = create_fake_ap2_shop(user_keys=KMSBuyerResolver())
    shop.keys = kms_merchant
    kms_merchant.sign_calls = 0
    agent_url = "https://agent.example/.well-known/ucp"
    pipe = RequestPipeline(
        shop,
        profile_fetcher=StaticProfileFetcher({agent_url: agent_doc}),
        idempotency=FakeIdempotencyStore(),
    )
    app = rest.create_app(shop, pipeline=pipe)

    now = datetime.now(UTC)
    open_chk = await issue_open_mandate(
        OpenCheckoutMandate(
            constraints=(
                AllowedMerchantsConstraint(allowed=(DEMO_MERCHANT,)),
                LineItemsConstraint(
                    items=(
                        LineItemRequirement(
                            id="req-1",
                            acceptable_items=(AcceptableItem(id="sku-sneakers-42"),),
                            quantity=1,
                        ),
                    )
                ),
            )
        ),
        signer=user_kms,
        agent_jwk=agent_raw.public_jwk(),
        expires_at=now + timedelta(hours=1),
        issued_at=now,
    )
    open_pay = await issue_open_mandate(
        OpenPaymentMandate(constraints=(AmountRangeConstraint(max=20_000, currency="USD"),)),
        signer=user_kms,
        agent_jwk=agent_raw.public_jwk(),
        expires_at=now + timedelta(hours=1),
        issued_at=now,
    )
    assert user_kms.sign_calls == 2

    async with (
        httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app)) as http,
        UCPClient(
            agent_profile_url=agent_url,
            signer=agent_kms,
            http=http,
            extensions=[AP2ClientExtension()],
        ) as client,
    ):
        merchant = await client.discover("https://shop.example")
        chk = (
            await merchant.create_checkout(
                line_items=[{"item": {"id": "sku-sneakers-42"}, "quantity": 1}]
            )
        ).data
        assert kms_merchant.sign_calls == 1
        done = (
            await complete_ap2_checkout(
                merchant,
                chk,
                signer=agent_kms,
                payee=DEMO_MERCHANT,
                instrument=PaymentInstrument(id="card", type="card"),
                handler_id="demo",
                open_checkout_mandate=open_chk,
                open_payment_mandate=open_pay,
                issued_at=now,
            )
        ).data
        assert done.status == "completed"

    receipt_jwt = await issue_receipt(
        open_chk.serialize(), issuer="https://shop.example", signer=kms_merchant, issued_at=now
    )
    receipt = verify_receipt(
        receipt_jwt,
        issuer="https://shop.example",
        verifier_jwk=(published_jwks(kms_merchant))[0],
        now=now,
    )
    assert receipt.result == "success"

    outbox = FakeOutboxStore()
    await outbox.enqueue(
        OutboxEvent("evt-kms", "https://agent.example/hook", {"id": "o1"}, now.timestamp())
    )
    async with httpx2.AsyncClient(
        transport=httpx2.MockTransport(lambda _r: httpx2.Response(204))
    ) as http:
        assert await dispatch_outbox(outbox, http=http, signer=kms_merchant) == 1


async def test_ap2_receipt_helpers_and_production_store_guardrails() -> None:
    """Production pipeline guardrails reject in-memory stores and missing ProfileFetcher."""
    key = LocalSigner.generate(kid="rcpt-ec")
    ed_key = LocalSigner.generate("Ed25519", kid="rcpt-ed")
    now = datetime(2026, 12, 15, 12, 0, tzinfo=UTC)
    pres = await close_mandate(
        closed_checkout_mandate("a.b.c"), signer=key, nonce="n-1", issued_at=now
    )

    chk_rcpt = await issue_checkout_receipt(
        pres,
        issuer="https://shop.example",
        signer=key,
        order_id="ord-42",
        issued_at=now,
        expires_at=now + timedelta(minutes=10),
    )
    parsed_chk = verify_receipt(
        chk_rcpt,
        issuer="https://shop.example",
        verifier_jwk=key.public_jwk(),
        presentation=pres,
        now=now,
    )
    assert parsed_chk.result == "success" and parsed_chk.model_extra == {"order_id": "ord-42"}
    assert parsed_chk.exp == int((now + timedelta(minutes=10)).timestamp())

    chk_rcpt_async = await issue_checkout_receipt(
        pres, issuer="https://shop.example", signer=key, order_id="ord-43", issued_at=now
    )
    assert verify_receipt(
        chk_rcpt_async, issuer="https://shop.example", verifier_jwk=key.public_jwk(), now=now
    ).model_extra == {"order_id": "ord-43"}

    pay_rcpt = await issue_payment_receipt(
        pres, issuer="https://cp.example", signer=key, payment_id="pay-9", issued_at=now
    )
    assert verify_receipt(
        pay_rcpt, issuer="https://cp.example", verifier_jwk=key.public_jwk(), now=now
    ).model_extra == {"payment_id": "pay-9"}

    pay_err = await issue_payment_receipt(
        pres,
        issuer="https://cp.example",
        signer=key,
        payment_id="ignored-on-err",
        error="unresolved_constraint",
        error_description="budget exceeded",
        issued_at=now,
    )
    parsed_err = verify_receipt(
        pay_err, issuer="https://cp.example", verifier_jwk=key.public_jwk(), now=now
    )
    assert parsed_err.result == "error" and parsed_err.error == "unresolved_constraint"
    assert parsed_err.model_extra == {}

    with pytest.raises(ValueError, match="expires_at"):
        await issue_checkout_receipt(
            pres, issuer="https://shop.example", signer=key, issued_at=now, expires_at=now
        )
    with pytest.raises(ValueError, match="ECDSA"):
        await issue_receipt(pres, issuer="https://shop.example", signer=ed_key, issued_at=now)

    shop = create_fake_shop()
    prod = PipelineConfig.production()

    class PersistentIdem(FakeIdempotencyStore):
        is_in_memory = False

    class PersistentAudit(FakeAuditStore):
        is_in_memory = False

    with pytest.raises(ValueError, match="IdempotencyStore"):
        RequestPipeline(shop, config=prod)
    with pytest.raises(ValueError, match="IdempotencyStore"):
        RequestPipeline(shop, config=prod, idempotency=FakeIdempotencyStore())
    with pytest.raises(ValueError, match="AuditStore"):
        RequestPipeline(shop, config=prod, idempotency=PersistentIdem())
    with pytest.raises(ValueError, match="AuditStore"):
        RequestPipeline(shop, config=prod, idempotency=PersistentIdem(), audit=FakeAuditStore())
    with pytest.raises(ValueError, match="ProfileFetcher"):
        RequestPipeline(shop, config=prod, idempotency=PersistentIdem(), audit=PersistentAudit())
    ok_pipe = RequestPipeline(
        shop,
        config=prod,
        idempotency=PersistentIdem(),
        audit=PersistentAudit(),
        profile_fetcher=StaticProfileFetcher(),
    )
    assert ok_pipe.config.allow_in_memory_stores is False
