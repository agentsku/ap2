"""AP2 v0.2 operations grouped by the five normative roles (PROTO-09).

| Role                        | Issues / presents                         | Verifies                      |
|-----------------------------|-------------------------------------------|-------------------------------|
| Trusted Surface (user)      | `issue_open_mandates`                     | -                             |
| Shopping Agent              | `close_checkout_mandate`,                 | merchant authorization        |
|                             | `close_payment_mandate`,                  | (`ap2.ucp`)                   |
|                             | `minimize_presentation`                   |                               |
| Merchant                    | `issue_checkout_receipt`                  | `verify_checkout_mandate`     |
| Credential Provider         | `issue_payment_receipt`                   | `verify_payment_mandate`      |
| Merchant Payment Processor  | -                                         | `verify_payment_receipt`      |

Every function is a thin, explicit composition of `ap2.issuer`, `ap2.sdjwt` and `ap2.verifier`;
none performs I/O. All signing uses the single async `ucp.jose.Signer` (ECDSA only).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

from ucp.jose import Signer

from ap2.issuer import (
    CHECKOUT_AUDIENCE,
    PAYMENT_AUDIENCE,
    close_mandate,
    closed_checkout_mandate,
    closed_payment_mandate,
    issue_checkout_receipt,
    issue_open_mandate,
    issue_payment_receipt,
)
from ap2.mandates import (
    CheckoutConstraint,
    ClosedCheckoutMandate,
    MandateReceipt,
    OpenCheckoutMandate,
    OpenPaymentMandate,
    Party,
    PaymentAmount,
    PaymentConstraint,
    PaymentInstrument,
    PaymentReferenceConstraint,
)
from ap2.sdjwt import SDJWT, minimize_presentation, sd_hash
from ap2.verifier import verify_checkout_mandate, verify_payment_mandate, verify_receipt


@dataclass(frozen=True, slots=True)
class OpenMandates:
    """Open mandates a Trusted Surface issued to one agent key (either may be absent)."""

    checkout: SDJWT | None
    payment: SDJWT | None

    @property
    def checkout_reference(self) -> str | None:
        """Hash of the open Checkout Mandate (the `payment.reference` binding target)."""
        return sd_hash(self.checkout) if self.checkout is not None else None


# ------------------------------------------------------------------ Trusted Surface (user)


async def issue_open_mandates(
    *,
    user_signer: Signer,
    agent_jwk: Mapping[str, Any],
    checkout_constraints: Sequence[CheckoutConstraint] = (),
    payment_constraints: Sequence[PaymentConstraint] = (),
    ttl: timedelta = timedelta(hours=1),
    issued_at: datetime | None = None,
    bind_payment_to_checkout: bool = True,
    **payment_fixed: Any,
) -> OpenMandates:
    """Issue the open Checkout and/or Payment Mandate delegating to `agent_jwk`.

    With both constraint sets and `bind_payment_to_checkout`, the open Payment Mandate gets a
    `payment.reference` constraint naming the open Checkout Mandate's hash (PROTO-10), so the
    payment can only settle a checkout closed under that exact delegation. `payment_fixed`
    pre-fixes closed-mandate properties (`payee`, `payment_amount`, `payment_instrument`).
    """
    if ttl <= timedelta(0):
        raise ValueError("ttl must be positive")
    now = issued_at or datetime.now(UTC)
    checkout = None
    if checkout_constraints:
        checkout = await issue_open_mandate(
            OpenCheckoutMandate(constraints=tuple(checkout_constraints)),
            signer=user_signer,
            agent_jwk=agent_jwk,
            expires_at=now + ttl,
            issued_at=now,
        )
    payment = None
    if payment_constraints:
        constraints = list(payment_constraints)
        if checkout is not None and bind_payment_to_checkout:
            constraints.append(
                PaymentReferenceConstraint(conditional_transaction_id=sd_hash(checkout))
            )
        payment = await issue_open_mandate(
            OpenPaymentMandate(constraints=tuple(constraints), **payment_fixed),
            signer=user_signer,
            agent_jwk=agent_jwk,
            expires_at=now + ttl,
            issued_at=now,
        )
    elif payment_fixed:
        raise ValueError("Fixed payment properties need payment constraints")
    return OpenMandates(checkout=checkout, payment=payment)


# ------------------------------------------------------------------ Shopping Agent


async def close_checkout_mandate(
    checkout_jwt: str,
    *,
    signer: Signer,
    nonce: str,
    open_mandate: SDJWT | None = None,
    audience: str = CHECKOUT_AUDIENCE,
    issued_at: datetime | None = None,
) -> str:
    """Close a Checkout Mandate over the merchant's exact `checkout_jwt`.

    Human present: `signer` is the user's key and `open_mandate` is None. Human not present: the
    agent key named in `open_mandate`'s `cnf.jwk` closes it.
    """
    return await close_mandate(
        closed_checkout_mandate(checkout_jwt),
        signer=signer,
        nonce=nonce,
        audience=audience,
        open_mandate=open_mandate,
        issued_at=issued_at,
    )


async def close_payment_mandate(
    checkout: ClosedCheckoutMandate | str,
    *,
    signer: Signer,
    nonce: str,
    payee: Party,
    amount: PaymentAmount,
    instrument: PaymentInstrument,
    open_mandate: SDJWT | None = None,
    audience: str = PAYMENT_AUDIENCE,
    issued_at: datetime | None = None,
) -> str:
    """Close a Payment Mandate bound to the checkout (`transaction_id = checkout_hash`)."""
    closed_checkout = closed_checkout_mandate(checkout) if isinstance(checkout, str) else checkout
    return await close_mandate(
        closed_payment_mandate(closed_checkout, payee=payee, amount=amount, instrument=instrument),
        signer=signer,
        nonce=nonce,
        audience=audience,
        open_mandate=open_mandate,
        issued_at=issued_at,
    )


# ------------------------------------------------------------- Merchant Payment Processor


def verify_payment_receipt(
    token: str,
    *,
    credential_provider: str,
    verifier_jwk: Mapping[str, Any],
    presentation: str | None = None,
    now: datetime | None = None,
    max_age: timedelta = timedelta(minutes=5),
) -> MandateReceipt:
    """Check the Credential Provider's Payment Receipt before settling with the merchant."""
    return verify_receipt(
        token,
        issuer=credential_provider,
        verifier_jwk=verifier_jwk,
        presentation=presentation,
        now=now,
        max_age=max_age,
    )


__all__ = [
    "OpenMandates",
    "close_checkout_mandate",
    "close_payment_mandate",
    "issue_checkout_receipt",
    "issue_open_mandates",
    "issue_payment_receipt",
    "minimize_presentation",
    "verify_checkout_mandate",
    "verify_payment_mandate",
    "verify_payment_receipt",
]
