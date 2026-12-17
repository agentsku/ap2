import json

import httpx2
import pytest
from ucp.client import UCPClient
from ucp.jose import LocalSigner, b64url_decode, jws_verify
from ucp.protocol import (
    AgentProfile,
    AllowlistHostPolicy,
    UCPError,
)
from ucp.testing import fake_payment

from ap2.ucp import (
    AP2_EXTENSION,
    mandate_fields,
    sign_merchant_authorization,
    verify_merchant_authorization,
)


async def test_ap2_merchant_authorization_round_trip() -> None:
    merchant = LocalSigner.generate(kid="merchant_2025")
    checkout = {"id": "chk-1", "currency": "USD", "totals": [{"type": "total", "amount": 100}]}
    signed = {
        **checkout,
        "ap2": {
            "merchant_authorization": await sign_merchant_authorization(checkout, signer=merchant)
        },
    }
    header_b64, empty, _ = signed["ap2"]["merchant_authorization"].split(".")
    assert empty == ""
    assert json.loads(b64url_decode(header_b64)) == {
        "typ": "JWT",
        "alg": "ES256",
        "kid": "merchant_2025",
    }

    checkout_jwt = verify_merchant_authorization(signed, signing_keys=[merchant.public_jwk()])
    assert json.loads(jws_verify(checkout_jwt, merchant.public_jwk()).payload) == checkout

    with pytest.raises(UCPError, match="no ap2"):
        verify_merchant_authorization(checkout, signing_keys=[merchant.public_jwk()])
    with pytest.raises(UCPError) as exc_info:
        verify_merchant_authorization(signed, signing_keys=[])
    assert exc_info.value.reason == "key_not_found"
    with pytest.raises(UCPError, match=r"Invalid ap2\.merchant_authorization"):
        verify_merchant_authorization(
            {**signed, "id": "chk-2"}, signing_keys=[merchant.public_jwk()]
        )
    with pytest.raises(UCPError, match="requires ES256"):
        await sign_merchant_authorization(checkout, signer=LocalSigner.generate("Ed25519", kid="e"))


def _profile(services: list[dict], capabilities: dict) -> dict:
    return {
        "ucp": {
            "version": "2026-08-25",
            "services": {"dev.ucp.shopping": services},
            "capabilities": capabilities,
            "payment_handlers": {},
        }
    }


async def test_client_complete_checkout_requires_negotiated_ap2() -> None:
    profile = _profile(
        [{"transport": "mcp", "endpoint": "https://shop.example/mcp", "version": "2026-08-25"}],
        {"dev.ucp.shopping.checkout": [{"version": "2026-08-25"}]},
    )
    async with httpx2.AsyncClient(
        transport=httpx2.MockTransport(lambda _: httpx2.Response(200, json=profile))
    ) as http:
        client = UCPClient(
            agent_profile_url="https://agent.example/.well-known/ucp",
            policy=AllowlistHostPolicy(["shop.example"]),
            agent=AgentProfile(profile_url="https://agent.example/.well-known/ucp"),
            http=http,
            signer=LocalSigner.generate(kid="agent"),
        )
        with pytest.raises(UCPError, match=f"did not negotiate {AP2_EXTENSION}"):
            await (await client.connect("shop.example")).complete_checkout(
                "chk-1",
                payment=fake_payment(),
                extension_fields=mandate_fields("x~"),
                require_capability=AP2_EXTENSION,
            )
