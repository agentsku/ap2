"""AP2 as a UCP extension: server `AP2Extension`, client helpers, fakes, and schemas."""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, cast

import pytest
from ucp.core import ConflictError, RequestContext, UCPError
from ucp.jose import LocalSigner, published_jwks
from ucp.server import CheckoutExtension, Shop
from ucp.testing import FakePaymentPort, create_fake_shop, fake_payment

from ap2 import Party, PaymentInstrument, close_mandate, closed_checkout_mandate
from ap2.schemas import SCHEMA_MODELS, build_json_schemas, export_schemas
from ap2.testing import DEMO_MERCHANT, FakeAP2PaymentPort, create_fake_ap2_shop
from ap2.ucp import (
    AP2_EXTENSION,
    AP2ClientExtension,
    AP2Extension,
    build_ap2_mandates,
    checkout_nonce,
    mandate_fields,
    sign_merchant_authorization,
    verify_merchant_authorization,
)

CTX = RequestContext("https://agent.example")
CREATE = {"checkout": {"line_items": [{"item": {"id": "sku-sneakers-42"}, "quantity": 1}]}}


class Buyer:
    def __init__(self) -> None:
        self.key = LocalSigner.generate(kid="buyer")

    async def resolve(self, checkout_id: str, ctx: RequestContext) -> dict[str, Any]:
        del checkout_id, ctx
        return self.key.public_jwk()


async def _mandate(shop: Shop, created: dict[str, Any], buyer: Buyer) -> str:
    assert shop.keys
    signed = verify_merchant_authorization(created, signing_keys=published_jwks(shop.keys))
    return await close_mandate(
        closed_checkout_mandate(signed), signer=buyer.key, nonce=created["ap2"]["nonce"]
    )


def _complete(cid: str, patch: dict[str, Any]) -> dict[str, Any]:
    return {"id": cid, "checkout": {"payment": fake_payment(), **patch}}


def test_extension_protocol_and_configuration() -> None:
    ext = AP2Extension(merchant=DEMO_MERCHANT, user_keys=Buyer())
    assert isinstance(ext, CheckoutExtension)
    assert (ext.name, ext.extends, ext.field) == (
        AP2_EXTENSION,
        "dev.ucp.shopping.checkout",
        "ap2",
    )
    key = LocalSigner.generate(kid="m")
    ext.validate(key)
    with pytest.raises(ValueError, match="Unknown AP2 policy"):
        AP2Extension(merchant=DEMO_MERCHANT, user_keys=Buyer(), policy=cast(Any, "off")).validate(
            key
        )
    with pytest.raises(ValueError, match="merchant identity"):
        ext.validate(None)
    with pytest.raises(ValueError, match="id or a website"):
        Party(name="nameless")

    optional = AP2Extension(merchant=DEMO_MERCHANT, user_keys=Buyer(), policy="optional")
    negotiated = RequestContext(
        "https://agent.example", negotiated_capabilities=frozendict({AP2_EXTENSION: "2026-08-25"})
    )
    assert ext.requires(CTX) and optional.requires(negotiated) and not optional.requires(CTX)


async def test_optional_policy_only_locks_negotiating_callers() -> None:
    buyer = Buyer()
    shop = create_fake_shop(
        payment=FakeAP2PaymentPort(user_keys=buyer),
        extensions=[AP2Extension(merchant=DEMO_MERCHANT, user_keys=buyer, policy="optional")],
    )
    plain = await shop.handle_operation("create_checkout", CREATE, CTX)
    assert "ap2" not in plain
    assert (await shop.handle_operation("complete_checkout", _complete(plain["id"], {}), CTX))[
        "status"
    ] == "completed"


async def test_completion_rejections() -> None:
    """Checks, in order:

    - A non-AP2 payment port cannot authorize a mandate-gated checkout.
    - Records whose private seal is missing or foreign must be refreshed first.
    """
    buyer = Buyer()
    shop = create_fake_ap2_shop(user_keys=buyer)
    created = await shop.handle_operation("create_checkout", CREATE, CTX)
    mandate = await _mandate(shop, created, buyer)

    with pytest.raises(UCPError) as err:
        await shop.handle_operation(
            "complete_checkout",
            _complete(created["id"], {"ap2": {"checkout_mandate": mandate, "extra": 1}}),
            CTX,
        )
    assert err.value.reason == "invalid_request"

    shop.payment = FakePaymentPort()
    with pytest.raises(UCPError, match="AP2 provider required") as err:
        await shop.handle_operation(
            "complete_checkout", _complete(created["id"], mandate_fields(mandate)), CTX
        )
    assert err.value.http_status == 503

    assert shop.checkout is not None
    record = await shop.checkout.load(created["id"], CTX)
    version = record.snapshot["version"]
    other = await shop.handle_operation("create_checkout", CREATE, CTX)
    other_seal = (await shop.checkout.load(other["id"], CTX)).seals[AP2_EXTENSION]
    for seals, reason in [
        (frozendict(), "mandate_required"),
        (frozendict({AP2_EXTENSION: other_seal}), "merchant_authorization_invalid"),
    ]:
        await shop.checkout.save(replace(record, seals=seals), expected_version=version)
        with pytest.raises(ConflictError) as conflict:
            await shop.handle_operation(
                "complete_checkout", _complete(created["id"], mandate_fields(mandate)), CTX
            )
        assert conflict.value.reason == reason


async def test_fake_ap2_payment_port_guards() -> None:
    port = FakeAP2PaymentPort()
    with pytest.raises(UCPError, match="resolver missing"):
        await port.authorize_ap2(cast(Any, None), {}, "k", CTX)
    buyer = Buyer()
    port = FakeAP2PaymentPort(user_keys=buyer)
    port._records["k"] = {"key": "k", "status": "authorized"}
    assert await port.authorize_ap2(cast(Any, None), {}, "k", CTX) == {
        "key": "k",
        "status": "authorized",
    }


async def test_client_helpers() -> None:
    buyer = Buyer()
    shop = create_fake_ap2_shop(user_keys=buyer)
    created = await shop.handle_operation("create_checkout", CREATE, CTX)
    assert shop.keys
    keys = published_jwks(shop.keys)
    assert checkout_nonce(created) == created["ap2"]["nonce"]
    assert checkout_nonce({"ap2": "nope"}) is None and checkout_nonce({}) is None
    assert mandate_fields("m~") == {"ap2": {"checkout_mandate": "m~"}}

    ext = AP2ClientExtension()
    assert ext.name == AP2_EXTENSION
    ext.verify_response("create_checkout", created, keys)
    ext.verify_response("get_order", {"ap2": "ignored"}, [])
    ext.verify_response("get_checkout", {"id": "no-ap2"}, [])
    with pytest.raises(UCPError):
        ext.verify_response("get_checkout", {**created, "id": "tampered"}, keys)

    async def mandates(
        checkout: dict[str, Any], signing_keys: list[dict[str, Any]] = keys
    ) -> tuple[str, dict[str, Any]]:
        return await build_ap2_mandates(
            checkout,
            signing_keys=signing_keys,
            signer=buyer.key,
            payee=DEMO_MERCHANT,
            instrument=PaymentInstrument(id="card", type="card"),
            handler_id="h",
        )

    checkout_mandate, payment = await mandates(created)
    assert checkout_mandate.count("~") >= 1 and payment["instruments"][0]["selected"] is True

    merchant = LocalSigner.generate(kid="merchant-test")

    async def signed(**changes: Any) -> dict[str, Any]:
        body = {k: v for k, v in created.items() if k != "ap2"} | changes
        auth = await sign_merchant_authorization(body, signer=merchant)
        return body | {"ap2": {"merchant_authorization": auth, "nonce": "n-1"}}

    own = [merchant.public_jwk()]
    past = (datetime.now(UTC) - timedelta(minutes=1)).isoformat()
    with pytest.raises(ValueError, match="expired"):
        await mandates(await signed(expires_at=past), own)
    with pytest.raises(ValueError, match="ready checkout"):
        await mandates(await signed(status="incomplete"), own)


async def test_merchant_authorization_rejects_non_ecdsa_signers() -> None:
    with pytest.raises(UCPError, match="ES256/ES384/ES512"):
        await sign_merchant_authorization(
            {"id": "chk"}, signer=LocalSigner.generate("Ed25519", kid="ed")
        )


def test_ap2_json_schemas(tmp_path: Path) -> None:
    schemas = build_json_schemas()
    assert set(schemas) == set(SCHEMA_MODELS)
    for content in schemas.values():
        assert json.loads(content)["$schema"].endswith("2020-12/schema")
    written = export_schemas(tmp_path)
    assert set(written) == set(SCHEMA_MODELS)
    assert all(path.read_text() == schemas[rel] for rel, path in written.items())
