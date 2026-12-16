"""UCP `dev.ucp.common.payment.ap2_mandate` extension helpers.

The business signs the checkout as a detached JWS (`header..signature`) over the RFC 8785
JCS-canonical checkout object with the `ap2` field excluded, using ES256/ES384/ES512 (AP2 forbids
deterministic signatures such as Ed25519 here: `checkout_hash` must not be dictionary-attackable).
The attached form of that JWS is the AP2 `checkout_jwt` a Checkout Mandate binds to; its header
carries `typ: JWT` as in the AP2 examples.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping
from typing import Any

from ucp.core.errors import UCPError
from ucp.jose import (
    ECDSA_ALGORITHMS,
    JOSEError,
    Signer,
    b64url_encode,
    find_jwk,
    jcs,
    jws_header,
    jws_sign,
    jws_verify,
)

CHECKOUT_JWT_TYP = "JWT"


def _signed_checkout_bytes(checkout: Mapping[str, Any]) -> bytes:
    return jcs({k: v for k, v in checkout.items() if k != "ap2"})


async def sign_merchant_authorization(checkout: Mapping[str, Any], *, signer: Signer) -> str:
    """Business side: produce `ap2.merchant_authorization` for a checkout response."""
    try:
        return await jws_sign(
            _signed_checkout_bytes(checkout),
            signer=signer,
            header={"typ": CHECKOUT_JWT_TYP},
            detached=True,
            allowed_algs=ECDSA_ALGORITHMS,
        )
    except JOSEError as exc:
        raise UCPError("AP2 merchant_authorization requires ES256/ES384/ES512") from exc


def verify_merchant_authorization(
    checkout: Mapping[str, Any], *, signing_keys: Collection[Mapping[str, Any]]
) -> str:
    """Verify `ap2.merchant_authorization` and return the attached `checkout_jwt` (h.p.s)."""
    ap2 = checkout.get("ap2")
    token = ap2.get("merchant_authorization") if isinstance(ap2, Mapping) else None
    if not isinstance(token, str):
        raise UCPError("Checkout has no ap2.merchant_authorization")
    payload = _signed_checkout_bytes(checkout)
    try:
        kid = jws_header(token).get("kid")
        jwk = find_jwk(signing_keys, kid if isinstance(kid, str) else None)
        if jwk is None:
            raise UCPError(f"No business signing key for kid={kid!r}", reason="key_not_found")
        jws_verify(
            token,
            jwk,
            allowed_algs=ECDSA_ALGORITHMS,
            detached_payload=payload,
            typ=(CHECKOUT_JWT_TYP, None),
        )
    except JOSEError as exc:
        raise UCPError(
            f"Invalid ap2.merchant_authorization: {exc}", reason="signature_invalid"
        ) from exc
    header_b64, _, sig_b64 = token.split(".")
    return f"{header_b64}.{b64url_encode(payload)}.{sig_b64}"
