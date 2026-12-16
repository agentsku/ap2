"""AP2 v0.2 mandate issuance: open mandates (user), closed mandates (agent or user), receipts.

Human present: the user's key signs a standalone closed mandate (`closed_jwt~d~`).
Human not present: the user signs an open mandate whose `cnf.jwk` names the agent key; the agent
then closes it with a KB-SD-JWT bound by `sd_hash` (`open_jwt~d~~closed_jwt~d~`).

Every token kind has its own explicit `typ` (RFC 8725 §3.11, SEC-22): open mandates `dc+sd-jwt`,
closed mandates `kb+sd-jwt`, receipts `ap2-receipt+jwt`. All signing goes through the single async
`ucp.jose.Signer` and is ECDSA-only (ES256/ES384/ES512): AP2 forbids deterministic signatures.
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import UTC, datetime
from typing import Any

from ucp.jose import (
    ECDSA_ALGORITHMS,
    JOSEError,
    Signer,
    alg_for_jwk,
    import_public_jwk,
    is_signature_key,
    json_compact,
    jws_sign,
    sha256_b64url,
)

from ap2.mandates import (
    ClosedCheckoutMandate,
    ClosedPaymentMandate,
    MandateReceipt,
    OpenCheckoutMandate,
    OpenPaymentMandate,
    Party,
    PaymentAmount,
    PaymentInstrument,
    ReceiptError,
)
from ap2.sdjwt import (
    SD_ALG,
    SDJWT,
    delegate_payload_claim,
    parse_chain,
    sd_hash,
)

OPEN_MANDATE_TYP = "dc+sd-jwt"
CLOSED_MANDATE_TYP = "kb+sd-jwt"
RECEIPT_TYP = "ap2-receipt+jwt"
CHECKOUT_AUDIENCE = "merchant"
PAYMENT_AUDIENCE = "credential-provider"


def _ts(value: datetime | None) -> int:
    if value is not None and value.utcoffset() is None:
        raise ValueError("Timezone required")
    return int((value or datetime.now(UTC)).timestamp())


async def _sign(payload: bytes, signer: Signer, typ: str, what: str) -> str:
    try:
        return await jws_sign(
            payload, signer=signer, header={"typ": typ}, allowed_algs=ECDSA_ALGORITHMS
        )
    except JOSEError as exc:
        raise ValueError(f"AP2 v0.2 {what} must be signed with ECDSA (ES256/ES384/ES512)") from exc


def _prepare_open_mandate(
    mandate: OpenCheckoutMandate | OpenPaymentMandate,
    *,
    agent_jwk: Mapping[str, Any],
    expires_at: datetime,
    issued_at: datetime | None,
) -> tuple[dict[str, Any], str]:
    if (
        "d" in agent_jwk
        or alg_for_jwk(agent_jwk) not in ECDSA_ALGORITHMS
        or not is_signature_key(agent_jwk)
    ):
        raise ValueError("Expected public ECDSA agent key")
    import_public_jwk(agent_jwk)
    delegate_payload, disclosure = delegate_payload_claim(
        mandate.model_dump(mode="json", exclude_none=True)
    )
    payload = {
        "iat": _ts(issued_at),
        "exp": _ts(expires_at),
        "cnf": {"jwk": {k: v for k, v in agent_jwk.items() if k != "d"}},
        "_sd_alg": SD_ALG,
        "delegate_payload": delegate_payload,
    }
    return payload, disclosure


def _prepare_closed_mandate(
    mandate: ClosedCheckoutMandate | ClosedPaymentMandate,
    *,
    nonce: str,
    audience: str | None,
    open_mandate: SDJWT | str | None,
    issued_at: datetime | None,
) -> tuple[dict[str, Any], str, str]:
    resolved_aud = (
        audience
        if audience is not None
        else (CHECKOUT_AUDIENCE if isinstance(mandate, ClosedCheckoutMandate) else PAYMENT_AUDIENCE)
    )
    delegate_payload, disclosure = delegate_payload_claim(
        mandate.model_dump(mode="json", exclude_none=True)
    )
    payload: dict[str, Any] = {
        "iat": _ts(issued_at),
        "aud": resolved_aud,
        "nonce": nonce,
        "_sd_alg": SD_ALG,
        "delegate_payload": delegate_payload,
    }
    prefix = ""
    if open_mandate is not None:
        open_sd = parse_chain(open_mandate)[0] if isinstance(open_mandate, str) else open_mandate
        payload["sd_hash"] = sd_hash(open_sd)
        prefix = open_sd.serialize() + "~"
    return payload, disclosure, prefix


def checkout_hash(checkout_jwt: str) -> str:
    """base64url(SHA-256(checkout_jwt)) binding a Checkout Mandate to the merchant's checkout."""
    return sha256_b64url(checkout_jwt)


def closed_checkout_mandate(checkout_jwt: str) -> ClosedCheckoutMandate:
    """Create a `ClosedCheckoutMandate` bound to `checkout_jwt` via its SHA-256 hash."""
    return ClosedCheckoutMandate(
        checkout_jwt=checkout_jwt, checkout_hash=checkout_hash(checkout_jwt)
    )


def closed_payment_mandate(
    checkout: ClosedCheckoutMandate,
    *,
    payee: Party,
    amount: PaymentAmount,
    instrument: PaymentInstrument,
) -> ClosedPaymentMandate:
    """Payment Mandate bound to a Checkout Mandate via `transaction_id = checkout_hash`."""
    return ClosedPaymentMandate(
        transaction_id=checkout.checkout_hash,
        payee=payee,
        payment_amount=amount,
        payment_instrument=instrument,
    )


async def issue_open_mandate(
    mandate: OpenCheckoutMandate | OpenPaymentMandate,
    *,
    signer: Signer,
    agent_jwk: Mapping[str, Any],
    expires_at: datetime,
    issued_at: datetime | None = None,
) -> SDJWT:
    """User signs an open mandate delegating to the agent key in `cnf.jwk` (RFC 7800)."""
    payload, disclosure = _prepare_open_mandate(
        mandate, agent_jwk=agent_jwk, expires_at=expires_at, issued_at=issued_at
    )
    jwt = await _sign(json_compact(payload), signer, OPEN_MANDATE_TYP, "mandates")
    return SDJWT(jwt=jwt, disclosures=(disclosure,))


async def close_mandate(
    mandate: ClosedCheckoutMandate | ClosedPaymentMandate,
    *,
    signer: Signer,
    nonce: str,
    audience: str | None = None,
    open_mandate: SDJWT | str | None = None,
    issued_at: datetime | None = None,
) -> str:
    """Sign a closed mandate and return the presentation string."""
    payload, disclosure, prefix = _prepare_closed_mandate(
        mandate,
        nonce=nonce,
        audience=audience,
        open_mandate=open_mandate,
        issued_at=issued_at,
    )
    jwt = await _sign(json_compact(payload), signer, CLOSED_MANDATE_TYP, "mandates")
    return prefix + SDJWT(jwt=jwt, disclosures=(disclosure,)).serialize()


def mandate_reference(presentation: str) -> str:
    """Receipt `reference`: hash of the last (closed) SD-JWT in the presentation."""
    return sd_hash(parse_chain(presentation)[-1])


def _build_receipt(
    presentation: str,
    *,
    issuer: str,
    error: ReceiptError | None,
    error_description: str | None,
    issued_at: datetime | None,
    expires_at: datetime | None,
    extra: Mapping[str, Any],
) -> bytes:
    iat = _ts(issued_at)
    exp = _ts(expires_at) if expires_at is not None else None
    if exp is not None and exp <= iat:
        raise ValueError("Receipt expires_at must be after issued_at")
    receipt = MandateReceipt(
        iss=issuer,
        iat=iat,
        exp=exp,
        reference=mandate_reference(presentation),
        result="error" if error else "success",
        error=error,
        error_description=error_description,
        **extra,
    )
    return json_compact(receipt.model_dump(mode="json", exclude_none=True))


async def issue_receipt(
    presentation: str,
    *,
    issuer: str,
    signer: Signer,
    error: ReceiptError | None = None,
    error_description: str | None = None,
    issued_at: datetime | None = None,
    expires_at: datetime | None = None,
    **extra: Any,
) -> str:
    """Verifier (merchant / credential provider) signs a Checkout or Payment Receipt JWT."""
    body = _build_receipt(
        presentation,
        issuer=issuer,
        error=error,
        error_description=error_description,
        issued_at=issued_at,
        expires_at=expires_at,
        extra=extra,
    )
    return await _sign(body, signer, RECEIPT_TYP, "receipts")


async def issue_checkout_receipt(
    presentation: str,
    *,
    issuer: str,
    signer: Signer,
    order_id: str | None = None,
    error: ReceiptError | None = None,
    error_description: str | None = None,
    issued_at: datetime | None = None,
    expires_at: datetime | None = None,
    **extra: Any,
) -> str:
    """Merchant signs an AP2 v0.2 Checkout Receipt JWT (attaching `order_id` on success)."""
    claims = dict(extra)
    if order_id is not None and error is None:
        claims["order_id"] = order_id
    return await issue_receipt(
        presentation,
        issuer=issuer,
        signer=signer,
        error=error,
        error_description=error_description,
        issued_at=issued_at,
        expires_at=expires_at,
        **claims,
    )


async def issue_payment_receipt(
    presentation: str,
    *,
    issuer: str,
    signer: Signer,
    payment_id: str | None = None,
    error: ReceiptError | None = None,
    error_description: str | None = None,
    issued_at: datetime | None = None,
    expires_at: datetime | None = None,
    **extra: Any,
) -> str:
    """Credential provider / processor signs an AP2 v0.2 Payment Receipt JWT."""
    claims = dict(extra)
    if payment_id is not None and error is None:
        claims["payment_id"] = payment_id
    return await issue_receipt(
        presentation,
        issuer=issuer,
        signer=signer,
        error=error,
        error_description=error_description,
        issued_at=issued_at,
        expires_at=expires_at,
        **claims,
    )
