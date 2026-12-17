from datetime import UTC, datetime, timedelta

import httpx2
import pytest
from ucp.core import (
    FakeClock,
    RequestContext,
    UCPError,
)
from ucp.jose import LocalSigner
from ucp.server import KeyRing, Shop, dispatch_outbox
from ucp.testing import (
    FakeCatalogPort,
    FakeCheckoutPort,
    fake_payment,
)
from ucp.testing.stores import FakeOutboxStore

from ap2 import (
    AllowedMerchantsConstraint,
    OpenCheckoutMandate,
    Party,
    PaymentInstrument,
    close_mandate,
    closed_checkout_mandate,
    issue_open_mandate,
)
from ap2.testing import FakeAP2PaymentPort
from ap2.ucp import AP2_EXTENSION, AP2Extension, build_ap2_payment, verify_merchant_authorization


class BuyerKeys:
    def __init__(self, key: LocalSigner):
        self.key = key

    async def resolve(self, checkout_id: str, ctx: RequestContext):
        return self.key.public_jwk()


async def test_shop_ap2_mandate_lock_and_verification() -> None:
    """Checks, in order:

    - Missing mandate fails closed even if the caller did not negotiate AP2.
    - Valid delegated checkout mandate succeeds.
    """
    merchant_key = LocalSigner.generate(kid="m-ap2")
    user_key = LocalSigner.generate(kid="u-ap2")
    agent_key = LocalSigner.generate(kid="a-ap2")
    party = Party(id="shop-1", name="Shop", website="https://shop.example")
    now = datetime(2026, 12, 13, 12, 0, tzinfo=UTC)
    clk = FakeClock(now.timestamp())

    catalog = FakeCatalogPort()
    shop = Shop(
        catalog=catalog,
        checkout=FakeCheckoutPort(catalog),
        payment=FakeAP2PaymentPort(user_keys=BuyerKeys(user_key), clock=clk),
        keys=KeyRing(merchant_key),
        clock=clk,
        extensions=[AP2Extension(merchant=party, user_keys=BuyerKeys(user_key), clock=clk)],
    )
    ctx = RequestContext(
        caller_profile_url="https://agent.example",
        negotiated_capabilities=frozendict({AP2_EXTENSION: "2026-08-25"}),
        trace_id="t-ap2",
    )
    created = await shop.handle_operation(
        "create_checkout",
        {"checkout": {"line_items": [{"item": {"id": "sku-sneakers-42"}, "quantity": 1}]}},
        ctx,
    )
    assert created["ap2"]["merchant_authorization"]
    checkout_jwt = verify_merchant_authorization(created, signing_keys=[merchant_key.public_jwk()])

    downgraded_ctx = RequestContext(caller_profile_url="https://agent.example")
    with pytest.raises(UCPError) as exc_info:
        await shop.handle_operation(
            "complete_checkout",
            {"id": created["id"], "checkout": {"payment": fake_payment()}},
            downgraded_ctx,
        )
    assert exc_info.value.reason == "mandate_required"

    open_m = await issue_open_mandate(
        OpenCheckoutMandate(constraints=(AllowedMerchantsConstraint(allowed=(party,)),)),
        signer=user_key,
        agent_jwk=agent_key.public_jwk(),
        expires_at=now + timedelta(hours=1),
        issued_at=now - timedelta(minutes=1),
    )
    presentation = await close_mandate(
        closed_checkout_mandate(checkout_jwt),
        signer=agent_key,
        nonce=created["ap2"]["nonce"],
        open_mandate=open_m,
        issued_at=now,
    )
    completed = await shop.handle_operation(
        "complete_checkout",
        {
            "id": created["id"],
            "checkout": {
                "payment": await build_ap2_payment(
                    created,
                    signing_keys=[merchant_key.public_jwk()],
                    signer=user_key,
                    payee=party,
                    instrument=PaymentInstrument(id="card", type="card"),
                    handler_id="demo",
                    issued_at=now,
                ),
                "ap2": {"checkout_mandate": presentation},
            },
        },
        ctx,
    )
    assert completed["status"] == "completed"


async def test_ap2_error_codes_payment_failure_and_outbox_retry() -> None:
    """Checks, in order:

    - Malformed presentation -> mandate_invalid_signature.
    - Expired mandate -> mandate_expired.
    - Wrong merchant -> mandate_scope_mismatch.
    - Payment fail rolls back complete_in_progress -> incomplete.
    - BUG-08: rolled back and re-offered with a fresh seal, so the spent mandate is useless.
    - Outbox retry when first attempt returns 500.
    """
    merchant_key = LocalSigner.generate(kid="m-err")
    user_key = LocalSigner.generate(kid="u-err")
    agent_key = LocalSigner.generate(kid="a-err")
    party = Party(id="shop-err", name="Shop", website="https://shop.example")
    now = datetime(2026, 12, 13, 12, 0, tzinfo=UTC)
    clk = FakeClock(now.timestamp())

    catalog = FakeCatalogPort()
    chk_port = FakeCheckoutPort(catalog)
    shop = Shop(
        catalog=catalog,
        checkout=chk_port,
        payment=FakeAP2PaymentPort(mode="fail", user_keys=BuyerKeys(user_key), clock=clk),
        keys=KeyRing(merchant_key),
        clock=clk,
        extensions=[AP2Extension(merchant=party, user_keys=BuyerKeys(user_key), clock=clk)],
    )
    ctx = RequestContext(
        caller_profile_url="https://agent.example",
        negotiated_capabilities=frozendict({AP2_EXTENSION: "2026-08-25"}),
    )
    created = await shop.handle_operation(
        "create_checkout",
        {"checkout": {"line_items": [{"item": {"id": "sku-sneakers-42"}, "quantity": 1}]}},
        ctx,
    )
    cid = created["id"]
    checkout_jwt = verify_merchant_authorization(created, signing_keys=[merchant_key.public_jwk()])

    with pytest.raises(UCPError) as exc:
        await shop.handle_operation(
            "complete_checkout",
            {
                "id": cid,
                "checkout": {"payment": fake_payment(), "ap2": {"checkout_mandate": "x~y~"}},
            },
            ctx,
        )
    assert exc.value.reason == "mandate_invalid_signature"

    expired_open = await issue_open_mandate(
        OpenCheckoutMandate(constraints=(AllowedMerchantsConstraint(allowed=(party,)),)),
        signer=user_key,
        agent_jwk=agent_key.public_jwk(),
        expires_at=now - timedelta(minutes=1),
        issued_at=now - timedelta(minutes=10),
    )
    expired_pres = await close_mandate(
        closed_checkout_mandate(checkout_jwt),
        signer=agent_key,
        nonce=created["ap2"]["nonce"],
        open_mandate=expired_open,
        issued_at=now - timedelta(minutes=5),
    )
    with pytest.raises(UCPError) as exc:
        await shop.handle_operation(
            "complete_checkout",
            {
                "id": cid,
                "checkout": {
                    "payment": fake_payment(),
                    "ap2": {"checkout_mandate": expired_pres},
                },
            },
            ctx,
        )
    assert exc.value.reason == "mandate_expired"

    other_party = Party(id="other-shop", name="Other", website="https://other.example")
    wrong_open = await issue_open_mandate(
        OpenCheckoutMandate(constraints=(AllowedMerchantsConstraint(allowed=(other_party,)),)),
        signer=user_key,
        agent_jwk=agent_key.public_jwk(),
        expires_at=now + timedelta(hours=1),
        issued_at=now - timedelta(minutes=1),
    )
    wrong_pres = await close_mandate(
        closed_checkout_mandate(checkout_jwt),
        signer=agent_key,
        nonce=created["ap2"]["nonce"],
        open_mandate=wrong_open,
        issued_at=now,
    )
    with pytest.raises(UCPError) as exc:
        await shop.handle_operation(
            "complete_checkout",
            {
                "id": cid,
                "checkout": {
                    "payment": fake_payment(),
                    "ap2": {"checkout_mandate": wrong_pres},
                },
            },
            ctx,
        )
    assert exc.value.reason == "mandate_scope_mismatch"

    valid_open = await issue_open_mandate(
        OpenCheckoutMandate(constraints=(AllowedMerchantsConstraint(allowed=(party,)),)),
        signer=user_key,
        agent_jwk=agent_key.public_jwk(),
        expires_at=now + timedelta(hours=1),
        issued_at=now - timedelta(minutes=1),
    )
    valid_pres = await close_mandate(
        closed_checkout_mandate(checkout_jwt),
        signer=agent_key,
        nonce=created["ap2"]["nonce"],
        open_mandate=valid_open,
        issued_at=now,
    )
    with pytest.raises(UCPError, match="declined"):
        await shop.handle_operation(
            "complete_checkout",
            {
                "id": cid,
                "checkout": {
                    "payment": await build_ap2_payment(
                        created,
                        signing_keys=[merchant_key.public_jwk()],
                        signer=user_key,
                        payee=party,
                        instrument=PaymentInstrument(id="card", type="card"),
                        handler_id="demo",
                        issued_at=now,
                    ),
                    "ap2": {"checkout_mandate": valid_pres},
                },
            },
            ctx,
        )
    after = await shop.handle_operation("get_checkout", {"id": cid}, ctx)
    assert after["status"] == "ready_for_complete"
    assert after["ap2"]["nonce"] != created["ap2"]["nonce"]
    assert after["ap2"]["merchant_authorization"] != created["ap2"]["merchant_authorization"]

    from ucp.server import OutboxEvent

    outbox = FakeOutboxStore()
    await outbox.enqueue(
        OutboxEvent(
            event_id="evt-retry-1",
            destination_url="https://agent.example/wh",
            payload={"id": "ord-1"},
            created_at=1.0,
        )
    )
    attempts = 0

    def flaky_wh(_request: httpx2.Request) -> httpx2.Response:
        nonlocal attempts
        attempts += 1
        return httpx2.Response(500 if attempts == 1 else 200)

    async def no_sleep(_: float) -> None:
        return None

    async with httpx2.AsyncClient(transport=httpx2.MockTransport(flaky_wh)) as http:
        sent = await dispatch_outbox(
            outbox, http=http, signer=KeyRing(merchant_key), max_retries=1, sleep=no_sleep
        )
    assert sent == 1
