"""Merchant side of the UCP `dev.ucp.common.payment.ap2_mandate` checkout extension.

`AP2Extension` plugs into `ucp.server.MerchantServer(extensions=[...])`. For every locked offer it
signs `ap2.merchant_authorization` (ECDSA detached JWS over the JCS checkout without `ap2`) and a
fresh `nonce`, keeping the attached `checkout_jwt` as the record's private seal. On completion it
verifies the Checkout Mandate before any state change and authorizes through `AP2PaymentPort`.

Every mandate verdict is answered with a signed AP2 Checkout Receipt (PROTO-08): under `ap2` in
the completed checkout on success (`order_id` set), and in the error body's `ap2` block on
rejection (`result: error` with the AP2 error code). Failures that are not a verdict on the
mandate (for example a payment decline) carry no receipt.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from secrets import token_urlsafe
from typing import Any, Literal, Protocol, runtime_checkable

from ucp.core.clock import Clock, SystemClock
from ucp.core.context import RequestContext
from ucp.core.errors import ConflictError, UCPError
from ucp.jose import (
    ECDSA_ALGORITHMS,
    JOSEError,
    Signer,
    b64url_encode,
    find_jwk,
    jcs,
    jws_header,
    jws_sign,
    published_jwks,
)
from ucp.server.extensions import Authorizer
from ucp.server.ports import CheckoutRecord, PaymentPort

from ap2.issuer import CHECKOUT_AUDIENCE, issue_checkout_receipt
from ap2.mandates import Party, ReceiptError, website_host
from ap2.sdjwt import parse_chain
from ap2.ucp.merchant_authorization import CHECKOUT_JWT_TYP
from ap2.verifier import (
    MandateVerificationError,
    VerifiedCheckoutMandate,
    verify_checkout_mandate,
)

AP2_EXTENSION = "dev.ucp.common.payment.ap2_mandate"
"""UCP 2026-08-25 capability name of the AP2 mandate extension."""
CHECKOUT_CAPABILITY = "dev.ucp.shopping.checkout"
AP2_FIELD = "ap2"


class CheckoutMandateRejected(UCPError):
    """HTTP 400: a verdict against the presented Checkout Mandate (answered with a receipt)."""

    def __init__(self, message: str, *, receipt_error: ReceiptError, reason: str) -> None:
        super().__init__(message, code=400, reason=reason)
        self.receipt_error: ReceiptError = receipt_error


class UserKeyResolver(Protocol):
    """Merchant-side lookup of the buyer's public key (for example a registered passkey)."""

    async def resolve(self, checkout_id: str, ctx: RequestContext) -> Mapping[str, Any]:
        """Resolve the authenticated buyer's key from trusted merchant records."""


@runtime_checkable
class AP2PaymentPort(PaymentPort, Protocol):
    """A `PaymentPort` that also authorizes against a verified AP2 Checkout Mandate."""

    async def authorize_ap2(
        self,
        verified: VerifiedCheckoutMandate,
        instrument: dict[str, Any],
        key: str,
        ctx: RequestContext,
    ) -> dict[str, Any]:
        """Verify the credential token and instrument against the checkout before authorization."""


@dataclass(frozen=True, slots=True, kw_only=True)
class AP2Extension:
    """`CheckoutExtension` enforcing AP2 v0.2 mandates on UCP checkout completion.

    `policy="required"` security-locks every checkout; `"optional"` locks only checkouts whose
    caller negotiated `dev.ucp.common.payment.ap2_mandate`. Once locked, a checkout can never be
    completed without a verified Checkout Mandate.
    """

    merchant: Party
    user_keys: UserKeyResolver
    policy: Literal["optional", "required"] = "required"
    clock: Clock = field(default_factory=SystemClock)

    @property
    def name(self) -> str:
        """The AP2 capability, `dev.ucp.common.payment.ap2_mandate`."""
        return AP2_EXTENSION

    @property
    def extends(self) -> str:
        """AP2 extends the checkout capability."""
        return CHECKOUT_CAPABILITY

    @property
    def field(self) -> str:
        """The `ap2` wire field it owns."""
        return AP2_FIELD

    @property
    def audiences(self) -> frozenset[str]:
        """Accepted closed-mandate `aud` values: AP2's `merchant` plus this merchant's origin."""
        host = website_host(self.merchant.website)
        return frozenset({CHECKOUT_AUDIENCE, *([f"https://{host}"] if host else [])})

    @property
    def receipt_issuer(self) -> str:
        """`iss` of Checkout Receipts: the merchant origin, else its id."""
        host = website_host(self.merchant.website)
        return f"https://{host}" if host else str(self.merchant.id)

    def validate(self, signer: Signer | None) -> None:
        """Require a known policy, an identified merchant, and an ECDSA merchant signer."""
        if self.policy not in ("optional", "required"):
            raise ValueError("Unknown AP2 policy")
        if signer is None or not self.merchant.matches(self.merchant):
            raise ValueError("AP2 requires merchant identity, a Signer and a UserKeyResolver")
        if signer.alg not in ECDSA_ALGORITHMS:
            raise ValueError("AP2 checkout_jwt requires an ECDSA (ES256/ES384/ES512) Signer")

    def requires(self, ctx: RequestContext) -> bool:
        """Lock a checkout when AP2 is required or the caller negotiated it."""
        return self.policy == "required" or ctx.supports(AP2_EXTENSION)

    async def seal(
        self, snapshot: dict[str, Any], *, signer: Signer, ctx: RequestContext
    ) -> tuple[dict[str, Any], str]:
        """Sign the offer as `ap2.merchant_authorization` with a fresh nonce; return the block and the
        private `checkout_jwt` seal.
        """
        del ctx
        payload = jcs(snapshot)
        try:
            signature = await jws_sign(
                payload,
                signer=signer,
                header={"typ": CHECKOUT_JWT_TYP},
                detached=True,
                allowed_algs=ECDSA_ALGORITHMS,
            )
        except JOSEError as exc:
            raise UCPError("AP2 checkout_jwt requires an ECDSA signer", code=503) from exc
        checkout_jwt = signature.replace("..", f".{b64url_encode(payload)}.")
        return {"merchant_authorization": signature, "nonce": token_urlsafe(32)}, checkout_jwt

    async def prepare(
        self,
        record: CheckoutRecord,
        patch: dict[str, Any],
        *,
        signer: Signer,
        payment: PaymentPort,
        ctx: RequestContext,
    ) -> Authorizer:
        """Verify the Checkout Mandate before any state change and return the authorizer that charges
        it.
        """
        verified = await self._verify(record, patch, signer, ctx)
        if not isinstance(payment, AP2PaymentPort):
            raise UCPError("AP2 provider required", code=503)
        instruments = patch.get("payment", {}).get("instruments")
        if (
            not isinstance(instruments, list)
            or len(instruments) != 1
            or not isinstance(instruments[0], dict)
        ):
            raise UCPError(
                "One AP2 payment instrument required", code=400, reason="mandate_required"
            )
        instrument = instruments[0]
        credential = instrument.get("credential")
        token = credential.get("token") if isinstance(credential, dict) else None
        if not isinstance(token, str) or not token:
            raise UCPError("Payment mandate required", code=400, reason="mandate_required")

        async def authorize(key: str) -> dict[str, Any]:
            return await payment.authorize_ap2(verified, instrument, key, ctx)

        return authorize

    async def _verify(
        self,
        record: CheckoutRecord,
        patch: dict[str, Any],
        signer: Signer,
        ctx: RequestContext,
    ) -> VerifiedCheckoutMandate:
        block = patch.get(AP2_FIELD, {})
        if set(block) - {"checkout_mandate"}:
            raise CheckoutMandateRejected(
                "Invalid or server-owned fields",
                receipt_error="invalid_mandate",
                reason="invalid_request",
            )
        presentation = block.get("checkout_mandate")
        if not isinstance(presentation, str) or not presentation:
            raise UCPError("AP2 checkout mandate required", code=400, reason="mandate_required")
        snapshot = record.snapshot
        token = record.seals.get(AP2_EXTENSION)
        if not token:
            raise ConflictError("Refresh AP2 checkout before completion", reason="mandate_required")
        merchant_key = find_jwk(published_jwks(signer), jws_header(token).get("kid"))
        if not merchant_key or token.split(".")[1] != b64url_encode(
            jcs({k: v for k, v in snapshot.items() if k != AP2_FIELD})
        ):
            raise ConflictError(
                "Invalid merchant authorization", reason="merchant_authorization_invalid"
            )
        user_key = await self.user_keys.resolve(snapshot["id"], ctx)
        try:
            return verify_checkout_mandate(
                presentation,
                user_jwk=user_key,
                merchant_jwk=merchant_key,
                merchant=self.merchant,
                nonce=snapshot[AP2_FIELD]["nonce"],
                audience=self.audiences,
                expected_checkout_jwt=token,
                now=self.clock.utc_now(),
            )
        except MandateVerificationError as exc:
            raise CheckoutMandateRejected(
                "Checkout mandate rejected", receipt_error=exc.code, reason=exc.reason
            ) from exc

    async def attest(
        self,
        patch: dict[str, Any],
        completed: dict[str, Any] | None,
        *,
        error: UCPError | None,
        signer: Signer,
        ctx: RequestContext,
    ) -> dict[str, Any] | None:
        """Sign the AP2 Checkout Receipt for a mandate verdict (None when there is none).

        No receipt is issued when there is nothing verifiable to reference, or when the error is
        not a verdict on the checkout mandate (for example a declined payment).
        """
        del ctx
        block = patch.get(AP2_FIELD)
        presentation = block.get("checkout_mandate") if isinstance(block, dict) else None
        if not isinstance(presentation, str):
            return None
        try:
            parse_chain(presentation)
        except JOSEError:
            return None
        if error is not None and not isinstance(error, CheckoutMandateRejected):
            return None
        code = error.receipt_error if error is not None else None
        order = completed.get("order") if completed is not None else None
        receipt = await issue_checkout_receipt(
            presentation,
            issuer=self.receipt_issuer,
            signer=signer,
            order_id=order.get("id") if isinstance(order, dict) else None,
            error=code,
            error_description=str(error) if error is not None else None,
            issued_at=self.clock.utc_now(),
        )
        return {"checkout_receipt": receipt}


__all__ = [
    "AP2_EXTENSION",
    "AP2_FIELD",
    "AP2Extension",
    "AP2PaymentPort",
    "CheckoutMandateRejected",
    "UserKeyResolver",
]
