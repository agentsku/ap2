"""Single-command demo: a UCP shop with the AP2 mandate extension and an AP2-capable agent.

The merchant registers `AP2Extension` (every checkout is security-locked and carries a signed
`ap2.merchant_authorization`); the agent registers `AP2ClientExtension` (verifies that signature
and declares `dev.ucp.common.payment.ap2_mandate`) and completes with `complete_ap2_checkout`.
"""

from __future__ import annotations

import asyncio
from typing import Any

import httpx2
from ucp.client import UCPClient
from ucp.core import RequestContext
from ucp.jose import LocalSigner
from ucp.server import RequestPipeline
from ucp.testing import FakeAgentIdentity, FakeIdempotencyStore, StaticProfileFetcher

from ap2 import PaymentInstrument
from ap2.testing import DEMO_MERCHANT, create_fake_ap2_shop
from ap2.ucp import AP2ClientExtension, checkout_nonce


class BuyerKeys:
    """Merchant-side record of the buyer's (user's) public key, e.g. a registered passkey."""

    def __init__(self, key: LocalSigner) -> None:
        self.key = key

    async def resolve(self, checkout_id: str, ctx: RequestContext) -> dict[str, Any]:
        del checkout_id, ctx
        return self.key.public_jwk()


async def main() -> None:
    """Run a human-present AP2 checkout end to end: the buyer signs both closed mandates.

    The in-memory `Fake*` doubles stand in for production adapters; a real deployment uses a
    shared, persistent `IdempotencyStore`.
    """
    buyer = LocalSigner.generate(kid="buyer-passkey")
    shop = create_fake_ap2_shop(user_keys=BuyerKeys(buyer))
    agent = FakeAgentIdentity.create()
    pipe = RequestPipeline(
        shop,
        profile_fetcher=StaticProfileFetcher({agent.profile_url: agent.profile_document()}),
        idempotency=FakeIdempotencyStore(),
    )
    app = shop.asgi_app(public_base_url="https://shop.example", pipeline=pipe)

    async with (
        httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app)) as http,
        UCPClient(
            agent_profile_url=agent.profile_url,
            signer=agent.key,
            allowed_hosts=["shop.example"],
            http=http,
            extensions=[AP2ClientExtension()],
        ) as client,
    ):
        merchant = await client.connect("https://shop.example")
        print(f"Connected to {merchant.host} over {merchant.transport} (UCP {merchant.version})")

        checkout = (
            await merchant.create_checkout(
                line_items=[{"item": {"id": "sku-sneakers-42"}, "quantity": 1}]
            )
        ).data
        print(f"Checkout {checkout.id} sealed by merchant (nonce {checkout_nonce(checkout)})")

        completed = (
            await merchant.pay(
                checkout,
                signer=buyer,
                payee=DEMO_MERCHANT,
                instrument=PaymentInstrument(id="card-1", type="card"),
                handler_id="demo",
            )
        ).data
        print(f"Completed checkout {completed.id} ({completed.status}) with AP2 mandates")


if __name__ == "__main__":
    asyncio.run(main())
