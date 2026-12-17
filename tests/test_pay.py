"""Phase 4: one-call `MerchantSession.pay()` with AP2 and sequential presentation (SEC-24)."""

from __future__ import annotations

from typing import Any

import httpx2
import pytest
from ucp.client import UCPClient
from ucp.core import RequestContext, UCPError
from ucp.jose import LocalSigner
from ucp.server import RequestPipeline
from ucp.testing import FakeAgentIdentity, FakeIdempotencyStore, StaticProfileFetcher

from ap2 import (
    AllowedMerchantsConstraint,
    AmountRangeConstraint,
    PaymentInstrument,
    issue_open_mandates,
)
from ap2.sdjwt import sd_hash
from ap2.testing import DEMO_MERCHANT, create_fake_ap2_shop
from ap2.ucp import AP2ClientExtension

CARD = PaymentInstrument(id="card-1", type="card")
LINE = [{"item": {"id": "sku-sneakers-42"}, "quantity": 1}]


class Keys:
    def __init__(self, key: LocalSigner) -> None:
        self.key = key

    async def resolve(self, checkout_id: str, ctx: RequestContext) -> dict[str, Any]:
        return self.key.public_jwk()


class Harness:
    def __init__(self, ext: AP2ClientExtension) -> None:
        self.buyer = LocalSigner.generate(kid="buyer")
        self.agent = FakeAgentIdentity.create()
        self.ext = ext
        shop = create_fake_ap2_shop(user_keys=Keys(self.buyer))
        pipe = RequestPipeline(
            shop,
            profile_fetcher=StaticProfileFetcher(
                {self.agent.profile_url: self.agent.profile_document()}
            ),
            idempotency=FakeIdempotencyStore(),
        )
        self.app = shop.asgi_app(public_base_url="https://shop.example", pipeline=pipe)

    async def __aenter__(self):
        self.http = httpx2.AsyncClient(transport=httpx2.ASGITransport(app=self.app))
        self.client = UCPClient(
            agent_profile_url=self.agent.profile_url,
            signer=self.agent.key,
            allowed_hosts=["shop.example"],
            http=self.http,
            extensions=[self.ext],
        )
        self.shop = await self.client.connect("shop.example")
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.http.aclose()

    async def checkout(self):
        return (await self.shop.create_checkout(line_items=LINE)).data


async def test_pay_completes_a_human_present_ap2_checkout_in_one_call():
    """Checks, in order:

    - Verified by the extension.
    - A completed checkout is not payable.
    """
    async with Harness(AP2ClientExtension()) as h:
        checkout = await h.checkout()
        done = await h.shop.pay(
            checkout, signer=h.buyer, payee=DEMO_MERCHANT, instrument=CARD, handler_id="demo"
        )
        assert done.data.status == "completed" and done.data.order
        assert done.data.raw["ap2"]["checkout_receipt"]
        with pytest.raises(UCPError) as again:
            await h.shop.pay(
                checkout, signer=h.buyer, payee=DEMO_MERCHANT, instrument=CARD, handler_id="d"
            )
        assert again.value.reason == "checkout_not_ready"


async def test_pay_presents_open_mandates_for_an_autonomous_agent():
    """Released on completion."""
    agent_mandate_key = LocalSigner.generate(kid="agent-mandate")
    async with Harness(AP2ClientExtension(signer=agent_mandate_key)) as h:
        opened = await issue_open_mandates(
            user_signer=h.buyer,
            agent_jwk=agent_mandate_key.public_jwk(),
            checkout_constraints=[AllowedMerchantsConstraint(allowed=(DEMO_MERCHANT,))],
            payment_constraints=[AmountRangeConstraint(max=100_000, currency="USD")],
        )
        done = await h.shop.pay(
            await h.checkout(),
            payee=DEMO_MERCHANT,
            instrument=CARD,
            handler_id="demo",
            open_mandates=opened,
        )
        assert done.data.status == "completed"
        assert h.ext.presented() == frozenset()


async def test_sequential_presentation_locks_an_open_mandate_until_it_resolves():
    """Checks, in order:

    - Preparing a payment presents the open mandate; the presentation stays unresolved.
    - Another checkout offer cannot present it meanwhile; retrying the same offer is fine.
    - An ambiguous failure (5xx) keeps it locked.
    - A definitive rejection (4xx) releases it, and `release()` clears it by hand.
    """
    agent_mandate_key = LocalSigner.generate(kid="agent-mandate")
    async with Harness(AP2ClientExtension(signer=agent_mandate_key)) as h:
        opened = await issue_open_mandates(
            user_signer=h.buyer,
            agent_jwk=agent_mandate_key.public_jwk(),
            checkout_constraints=[AllowedMerchantsConstraint(allowed=(DEMO_MERCHANT,))],
        )
        assert opened.checkout is not None
        ref = sd_hash(opened.checkout)
        options = {"payee": DEMO_MERCHANT, "instrument": CARD, "handler_id": "demo",
                   "open_mandates": opened}  # fmt: skip
        first, second = await h.checkout(), await h.checkout()
        plan = await h.ext.prepare_payment(h.shop, first, options)
        assert plan is not None and h.ext.presented() == {ref}
        with pytest.raises(UCPError) as blocked:
            await h.shop.pay(second, **options)
        assert blocked.value.reason == "mandate_in_flight"
        assert await h.ext.prepare_payment(h.shop, first, options)

        await h.ext.payment_settled(plan, result=None, error=UCPError("gateway", code=502))
        assert h.ext.presented() == {ref}
        await h.ext.payment_settled(plan, result=None, error=UCPError("rejected", code=400))
        assert h.ext.presented() == frozenset()
        await h.ext.prepare_payment(h.shop, second, options)
        h.ext.release(ref)
        assert h.ext.presented() == frozenset()


async def test_pay_validates_its_ap2_options():
    """Not an AP2 checkout: another extension (or none) handles it."""
    async with Harness(AP2ClientExtension()) as h:
        checkout = await h.checkout()
        with pytest.raises(UCPError, match="Unknown AP2 pay"):
            await h.shop.pay(checkout, signer=h.buyer, payee=DEMO_MERCHANT, colour="red")
        with pytest.raises(UCPError, match="needs a signer"):
            await h.shop.pay(checkout, payee=DEMO_MERCHANT, instrument=CARD, handler_id="d")
        unsealed = await h.ext.prepare_payment(h.shop, checkout.model_copy(update={"raw": {}}), {})
        assert unsealed is None
