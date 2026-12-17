"""Agent side of the UCP AP2 mandate extension.

Build AP2 checkout & payment mandate credentials for a merchant-authorized checkout, verify
`ap2.merchant_authorization` on every checkout response (`AP2ClientExtension`), and complete a
checkout through a `ucp.client.MerchantSession` in one call (`complete_ap2_checkout`).
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from pydantic import ValidationError
from ucp.client.extensions import PaymentPlan
from ucp.core.errors import UCPError
from ucp.jose import ECDSA_ALGORITHMS, JOSEError, find_jwk, json_strict, jws_header, jws_verify
from ucp.protocol.checkout import checkout_expired, payment_total

from ap2 import (
    RECEIPT_TYP,
    SDJWT,
    ClosedCheckoutMandate,
    ClosedPaymentMandate,
    MandateReceipt,
    Party,
    PaymentAmount,
    PaymentInstrument,
    Signer,
    close_mandate,
    closed_checkout_mandate,
    closed_payment_mandate,
)
from ap2.sdjwt import sd_hash
from ap2.ucp.merchant_authorization import verify_merchant_authorization
from ap2.ucp.server import AP2_EXTENSION, AP2_FIELD

_PAY_OPTIONS = frozenset(
    {"signer", "payee", "instrument", "handler_id", "open_mandates", "issued_at", "provider_nonce"}
)

if TYPE_CHECKING:
    from ucp.client import MerchantSession
    from ucp.core.types import UCPResponse
    from ucp.protocol.models import Checkout

    from ap2.roles import OpenMandates


def _prepare_mandate_claims(
    checkout: dict[str, Any],
    *,
    signing_keys: Collection[Mapping[str, Any]],
    payee: Party,
    instrument: PaymentInstrument,
    issued_at: datetime | None,
    provider_nonce: str | None,
) -> tuple[ClosedCheckoutMandate, ClosedPaymentMandate, str, str]:
    jwt = verify_merchant_authorization(checkout, signing_keys=signing_keys)
    if checkout_expired(checkout, issued_at or datetime.now(UTC)):
        raise ValueError("Checkout has expired")
    total = payment_total(checkout)
    merchant_nonce = checkout["ap2"].get("nonce")
    pay_nonce = provider_nonce or merchant_nonce
    if (
        not total
        or not merchant_nonce
        or not pay_nonce
        or checkout.get("status") != "ready_for_complete"
    ):
        raise ValueError("Expected a ready checkout with total and nonce")
    chk_mandate = closed_checkout_mandate(jwt)
    pay_mandate = closed_payment_mandate(
        chk_mandate,
        payee=payee,
        amount=PaymentAmount(amount=total.amount_minor, currency=total.currency),
        instrument=instrument,
    )
    return chk_mandate, pay_mandate, merchant_nonce, pay_nonce


def _payment_envelope(
    instrument: PaymentInstrument, handler_id: str, pay_token: str
) -> dict[str, Any]:
    return {
        "instruments": [
            {
                "id": instrument.id,
                "type": instrument.type,
                "selected": True,
                "handler_id": handler_id,
                "credential": {"type": "PAYMENT_GATEWAY", "token": pay_token},
            }
        ]
    }


async def build_ap2_mandates(
    checkout: dict[str, Any],
    *,
    signing_keys: Collection[Mapping[str, Any]],
    signer: Signer,
    payee: Party,
    instrument: PaymentInstrument,
    handler_id: str,
    open_checkout_mandate: SDJWT | None = None,
    open_payment_mandate: SDJWT | None = None,
    issued_at: datetime | None = None,
    provider_nonce: str | None = None,
) -> tuple[str, dict[str, Any]]:
    """Verify `ap2.merchant_authorization` and sign `(checkout_mandate, payment)` (agent key)."""
    chk_mandate, pay_mandate, merchant_nonce, pay_nonce = _prepare_mandate_claims(
        checkout,
        signing_keys=signing_keys,
        payee=payee,
        instrument=instrument,
        issued_at=issued_at,
        provider_nonce=provider_nonce,
    )
    checkout_token = await close_mandate(
        chk_mandate,
        signer=signer,
        nonce=merchant_nonce,
        issued_at=issued_at,
        open_mandate=open_checkout_mandate,
    )
    pay_token = await close_mandate(
        pay_mandate,
        signer=signer,
        nonce=pay_nonce,
        issued_at=issued_at,
        open_mandate=open_payment_mandate,
    )
    return checkout_token, _payment_envelope(instrument, handler_id, pay_token)


async def build_ap2_payment(
    checkout: dict[str, Any],
    *,
    signing_keys: Collection[Mapping[str, Any]],
    signer: Signer,
    payee: Party,
    instrument: PaymentInstrument,
    handler_id: str,
    open_mandate: SDJWT | None = None,
    issued_at: datetime | None = None,
    provider_nonce: str | None = None,
) -> dict[str, Any]:
    """Build the local provider's single-instrument payment using a signed checkout."""
    _, payment = await build_ap2_mandates(
        checkout,
        signing_keys=signing_keys,
        signer=signer,
        payee=payee,
        instrument=instrument,
        handler_id=handler_id,
        open_payment_mandate=open_mandate,
        issued_at=issued_at,
        provider_nonce=provider_nonce,
    )
    return payment


def checkout_nonce(checkout: Checkout | Mapping[str, Any]) -> str | None:
    """Return the merchant-issued AP2 `nonce` of a checkout (normalized model or raw dict)."""
    raw = checkout if isinstance(checkout, Mapping) else checkout.raw
    block = raw.get(AP2_FIELD)
    nonce = block.get("nonce") if isinstance(block, Mapping) else None
    return nonce if isinstance(nonce, str) else None


def mandate_fields(checkout_mandate: str) -> dict[str, dict[str, str]]:
    """Extension fields carrying an AP2 Checkout Mandate on `complete_checkout`."""
    return {AP2_FIELD: {"checkout_mandate": checkout_mandate}}


def verify_checkout_receipt(
    token: str, *, signing_keys: Collection[Mapping[str, Any]]
) -> MandateReceipt:
    """Verify a merchant Checkout Receipt (`ap2.checkout_receipt`) against its published keys."""
    try:
        kid = jws_header(token).get("kid")
        jwk = find_jwk(signing_keys, kid if isinstance(kid, str) else None)
        if jwk is None:
            raise UCPError(f"No business signing key for kid={kid!r}", reason="key_not_found")
        decoded = jws_verify(token, jwk, allowed_algs=ECDSA_ALGORITHMS, typ=RECEIPT_TYP)
        return MandateReceipt.model_validate(json_strict(decoded.payload))
    except (JOSEError, ValueError, ValidationError) as exc:
        raise UCPError(f"Invalid ap2.checkout_receipt: {exc}", reason="signature_invalid") from exc


class AP2ClientExtension:
    """Agent-side AP2: verifies `ap2.merchant_authorization` / receipts on checkout responses
    and, as a `ucp.client.PaymentExtension`, signs both mandates inside `MerchantSession.pay()`.

    `pay()` options: `signer` (or the one given here), `payee`, `instrument`, `handler_id`, and
    optionally `open_mandates` (`ap2.roles.OpenMandates`), `issued_at`, `provider_nonce`.

    Sequential presentation (SEC-24): while a presentation of an open mandate is unresolved, the
    same open mandate is not presented for any other checkout offer. Retrying the *same* offer
    (same checkout id and version, deduplicated by the merchant) is allowed. A definitive
    outcome (completion, or any 4xx such as a rejection receipt or a payment decline) releases
    it; ambiguous failures (5xx, transport errors) keep it until `release()`.
    """

    def __init__(self, *, signer: Signer | None = None) -> None:
        self._signer = signer
        self._presented: dict[str, tuple[str, int | None]] = {}

    @property
    def name(self) -> str:
        """The AP2 capability, `dev.ucp.common.payment.ap2_mandate`."""
        return AP2_EXTENSION

    def presented(self) -> frozenset[str]:
        """References (`sd_hash`) of open mandates with an unresolved presentation."""
        return frozenset(self._presented)

    def release(self, reference: str) -> None:
        """Operator recovery: forget an unresolved presentation (after reconciling it)."""
        self._presented.pop(reference, None)

    async def prepare_payment(
        self, session: MerchantSession, checkout: Checkout, options: Mapping[str, Any]
    ) -> PaymentPlan | None:
        """Build the AP2 completion for an AP2-sealed checkout; None for any other checkout."""
        if not isinstance(checkout.raw.get(AP2_FIELD), Mapping):
            return None
        unknown = set(options) - _PAY_OPTIONS
        if unknown:
            raise UCPError(f"Unknown AP2 pay() options: {sorted(unknown)}")
        signer = options.get("signer") or self._signer
        missing = [k for k in ("payee", "instrument", "handler_id") if k not in options]
        if signer is None or missing:
            raise UCPError(f"AP2 pay() needs a signer and {missing or 'nothing else'}")
        opened: OpenMandates | None = options.get("open_mandates")
        held = (opened.checkout, opened.payment) if opened is not None else ()
        references = [sd_hash(m) for m in held if m is not None]
        offer = (checkout.id, checkout.version)
        for reference in references:
            if self._presented.get(reference, offer) != offer:
                raise UCPError(
                    "This open mandate is already presented for another checkout; wait for "
                    "its receipt (sequential presentation)",
                    code=409,
                    reason="mandate_in_flight",
                )
        checkout_mandate, payment = await build_ap2_mandates(
            checkout.raw,
            signing_keys=session.profile.signing_keys,
            signer=signer,
            payee=options["payee"],
            instrument=options["instrument"],
            handler_id=options["handler_id"],
            open_checkout_mandate=opened.checkout if opened else None,
            open_payment_mandate=opened.payment if opened else None,
            issued_at=options.get("issued_at"),
            provider_nonce=options.get("provider_nonce"),
        )
        for reference in references:
            self._presented[reference] = offer
        return PaymentPlan(
            payment=payment,
            extension_fields=mandate_fields(checkout_mandate),
            state=tuple(references),
        )

    async def payment_settled(
        self, plan: PaymentPlan, *, result: Checkout | None, error: UCPError | None
    ) -> None:
        """Release the presented open mandates once the outcome is definitive (completion or any 4xx)."""
        status = error.http_status if error is not None else None
        if result is not None or (status is not None and 400 <= status < 500):
            for reference in plan.state or ():
                self._presented.pop(reference, None)

    def verify_response(
        self,
        operation: str,
        raw: Mapping[str, Any],
        signing_keys: Sequence[Mapping[str, Any]],
    ) -> None:
        """Verify the checkout receipt and `ap2.merchant_authorization` of checkout responses."""
        block = raw.get(AP2_FIELD)
        if not operation.endswith("_checkout") or block is None:
            return
        if isinstance(block, Mapping) and isinstance(block.get("checkout_receipt"), str):
            verify_checkout_receipt(block["checkout_receipt"], signing_keys=signing_keys)
            if "merchant_authorization" not in block:
                return
        verify_merchant_authorization(raw, signing_keys=signing_keys)


async def complete_ap2_checkout(
    session: MerchantSession,
    checkout: Checkout,
    *,
    signer: Signer,
    payee: Party,
    instrument: PaymentInstrument,
    handler_id: str,
    open_checkout_mandate: SDJWT | None = None,
    open_payment_mandate: SDJWT | None = None,
    issued_at: datetime | None = None,
    provider_nonce: str | None = None,
    idempotency_key: str | None = None,
) -> UCPResponse[Checkout]:
    """Sign both AP2 mandates with the agent `signer` and complete `checkout` in one call."""
    checkout_mandate, payment = await build_ap2_mandates(
        checkout.raw,
        signing_keys=session.profile.signing_keys,
        signer=signer,
        payee=payee,
        instrument=instrument,
        handler_id=handler_id,
        open_checkout_mandate=open_checkout_mandate,
        open_payment_mandate=open_payment_mandate,
        issued_at=issued_at,
        provider_nonce=provider_nonce,
    )
    return await session.complete_checkout(
        checkout.id,
        payment=payment,
        version=checkout.version,
        idempotency_key=idempotency_key,
        extension_fields=mandate_fields(checkout_mandate),
        require_capability=AP2_EXTENSION,
    )
