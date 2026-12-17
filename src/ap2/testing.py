"""AP2 test doubles layered on `ucp.testing`: a mandate-verifying fake payment port and shop."""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime
from threading import Lock
from typing import Any

from ucp.core.clock import Clock
from ucp.core.context import RequestContext
from ucp.core.errors import UCPError
from ucp.server.shop import Shop
from ucp.testing import FakePaymentPort, create_fake_shop

from ap2.mandates import PISP, ClosedPaymentMandate, Party
from ap2.ucp.server import AP2Extension, UserKeyResolver
from ap2.verifier import (
    MandateVerificationError,
    PaymentContext,
    VerifiedCheckoutMandate,
    verify_payment_mandate,
)


class FakePaymentLedger:
    """Single-process, unbounded test-double ledger (BUG-05). A failed validation consumes nothing."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._transactions: set[str] = set()
        self._nonces: set[str] = set()
        self._history: dict[str, PaymentContext] = {}

    def reserve(
        self,
        scope: str,
        mandate: ClosedPaymentMandate,
        nonce: str,
        at: datetime,
        pisp: PISP | None,
        validate: Callable[[PaymentContext], None],
    ) -> None:
        with self._lock:
            if not nonce or nonce in self._nonces or mandate.transaction_id in self._transactions:
                raise MandateVerificationError("Payment replay")
            history = self._history.get(scope, PaymentContext())
            amount = mandate.payment_amount
            spent = dict(history.budget_spent)
            spent.setdefault(amount.currency, 0)
            count = history.prior_occurrences or 0
            first = history.first_payment or history.last_payment
            validate(PaymentContext(pisp, history.last_payment, count, spent, first))
            spent[amount.currency] += amount.amount
            self._history[scope] = PaymentContext(pisp, at, count + 1, spent, first or at)
            self._transactions.add(mandate.transaction_id)
            self._nonces.add(nonce)


DEMO_MERCHANT = Party(id="shop-demo", name="Demo Shop", website="https://shop.example")


class FakeAP2PaymentPort(FakePaymentPort):
    """`AP2PaymentPort` that verifies the Payment Mandate before simulating authorization."""

    def __init__(
        self,
        *,
        mode: str = "authorized",
        user_keys: UserKeyResolver | None = None,
        clock: Clock | None = None,
    ) -> None:
        super().__init__(mode=mode, clock=clock)
        self._user_keys = user_keys
        self._ledger = FakePaymentLedger()

    async def authorize_ap2(
        self,
        verified: VerifiedCheckoutMandate,
        instrument: dict[str, Any],
        key: str,
        ctx: RequestContext,
    ) -> dict[str, Any]:
        """Verify the Payment Mandate against the verified checkout, then authorize like the fake
        port.
        """
        if not self._user_keys:
            raise UCPError("AP2 buyer resolver missing", code=503)
        if key in self._records:
            return self._records[key]
        try:
            verify_payment_mandate(
                instrument["credential"]["token"],
                user_jwk=await self._user_keys.resolve(verified.checkout.id, ctx),
                nonce=verified.nonce,
                checkout=verified,
                ledger=self._ledger,
                now=self._clock.utc_now(),
                expected_instrument=(instrument.get("id"), instrument.get("type")),
            )
        except MandateVerificationError as exc:
            raise UCPError("Payment mandate rejected", code=402, reason=exc.reason) from exc
        return await self.authorize(verified.checkout.raw, instrument, key)


def create_fake_ap2_shop(
    *,
    user_keys: UserKeyResolver,
    with_payment: bool = True,
    handoff_base_url: str | None = None,
    payment_mode: str = "authorized",
    merchant: Party = DEMO_MERCHANT,
) -> Shop:
    """In-memory `Shop` with `AP2Extension(policy="required")` and `FakeAP2PaymentPort`."""
    return create_fake_shop(
        with_payment=with_payment,
        handoff_base_url=handoff_base_url,
        payment=FakeAP2PaymentPort(mode=payment_mode, user_keys=user_keys),
        extensions=[AP2Extension(merchant=merchant, user_keys=user_keys)],
    )


__all__ = ["DEMO_MERCHANT", "FakeAP2PaymentPort", "create_fake_ap2_shop"]
