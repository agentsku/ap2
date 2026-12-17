"""AP2 v0.2 mandate contents, constraints, and receipts.

Amounts are integers in ISO 4217 minor units (e.g. 19900 = USD 199.00), matching UCP. The
AP2 v0.2 text does not pin the unit for `payment.amount_range` / `payment.budget`; this
library uses minor units consistently.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal
from urllib.parse import urlparse

from pydantic import (
    AfterValidator,
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    StrictInt,
    model_validator,
)
from ucp.core.money import normalize_currency

type Currency = Annotated[str, AfterValidator(normalize_currency)]

VCT_CHECKOUT_OPEN = "mandate.checkout.open.1"
VCT_CHECKOUT = "mandate.checkout.1"
VCT_PAYMENT_OPEN = "mandate.payment.open.1"
VCT_PAYMENT = "mandate.payment.1"

type AuthorizationMode = Literal["human_present", "human_not_present"]
type ReceiptError = Literal[
    "invalid_credential", "unresolved_constraint", "invalid_mandate", "mandates_not_supported"
]


class _Strict(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


def website_host(url: str | None) -> str | None:
    """Lower-case HTTPS host of a merchant website (no `www.`), or None if not a clean origin."""
    if not url:
        return None
    try:
        parsed = urlparse(url if "://" in url else f"https://{url}")
        if (
            parsed.username is not None
            or parsed.scheme != "https"
            or parsed.port not in (None, 443)
        ):
            return None
    except ValueError:
        return None
    return (parsed.hostname or "").lower().removeprefix("www.") or None


def normalize_domain(domain: str | None) -> str | None:
    """Normalize a DNS domain for case-insensitive comparison without trailing dot."""
    if not domain:
        return None
    cleaned = domain.strip().lower().rstrip(".")
    return cleaned or None


class Party(_Strict):
    """A merchant or payee identified by id, name, and/or website."""

    id: str | None = None
    name: str | None = None
    website: str | None = None

    @model_validator(mode="after")
    def _identified(self) -> Party:
        if not self.id and not self.website:
            raise ValueError("A Party needs an id or a website (a name alone identifies no one)")
        return self

    def matches(self, other: Party) -> bool:
        """Match by id when both have one, else by website host."""
        if self.id and other.id:
            return self.id == other.id
        if (a := website_host(self.website)) and (b := website_host(other.website)):
            return a == b
        return False


class PaymentInstrument(_Strict):
    """Payment instrument identifier and type selected for a mandate."""

    id: str = Field(min_length=1)
    type: str = Field(min_length=1)
    description: str | None = None


class PaymentAmount(_Strict):
    """Exact minor-unit payment amount and ISO 4217 currency."""

    amount: StrictInt = Field(ge=0)
    currency: Currency


class AcceptableItem(_Strict):
    """Acceptable SKU candidate within a `LineItemRequirement`."""

    id: str
    title: str | None = None


class LineItemRequirement(_Strict):
    """Quantity and acceptable SKU set required for a checkout line item."""

    id: str
    acceptable_items: tuple[AcceptableItem, ...] = Field(min_length=1)
    quantity: StrictInt = Field(ge=1)


class PISP(_Strict):
    """Payment Initiation Service Provider metadata."""

    legal_name: str | None = None
    brand_name: str | None = None
    domain_name: str | None = None

    def matches(self, other: PISP) -> bool:
        """Match two PISP descriptors by normalized `domain_name`."""
        a = normalize_domain(self.domain_name)
        b = normalize_domain(other.domain_name)
        return a is not None and a == b


class AllowedMerchantsConstraint(_Strict):
    """Restricts checkout to one of the specified merchants."""

    type: Literal["checkout.allowed_merchants"] = "checkout.allowed_merchants"
    allowed: tuple[Party, ...] = Field(min_length=1)


class LineItemsConstraint(_Strict):
    """Restricts checkout line items to satisfy the required SKU quantities."""

    type: Literal["checkout.line_items"] = "checkout.line_items"
    items: tuple[LineItemRequirement, ...] = Field(min_length=1)


class AmountRangeConstraint(_Strict):
    """Restricts payment amount to `[min, max]` in minor units for `currency`."""

    type: Literal["payment.amount_range"] = "payment.amount_range"
    min: StrictInt | None = Field(default=None, ge=0)
    max: StrictInt | None = Field(default=None, ge=0)
    currency: Currency

    @model_validator(mode="after")
    def ordered(self):
        """Reject a range whose `min` exceeds its `max`."""
        if self.min is not None and self.max is not None and self.min > self.max:
            raise ValueError("Inverted amount range")
        return self


class BudgetConstraint(_Strict):
    """Restricts cumulative spend including this payment to `max` minor units."""

    type: Literal["payment.budget"] = "payment.budget"
    max: StrictInt = Field(ge=0)
    currency: Currency


class AllowedPayeesConstraint(_Strict):
    """Restricts payment to one of the specified payees."""

    type: Literal["payment.allowed_payees"] = "payment.allowed_payees"
    allowed: tuple[Party, ...] = Field(min_length=1)


class AllowedPaymentInstrumentsConstraint(_Strict):
    """Restricts payment to one of the user's allowed payment instruments."""

    type: Literal["payment.allowed_payment_instruments"] = "payment.allowed_payment_instruments"
    allowed: tuple[PaymentInstrument, ...] = Field(min_length=1)


class AllowedPISPsConstraint(_Strict):
    """Restricts payment initiation to one of the specified PISPs."""

    type: Literal["payment.allowed_pisps"] = "payment.allowed_pisps"
    allowed: tuple[PISP, ...] = Field(min_length=1)


class ExecutionDateConstraint(_Strict):
    """Restricts payment execution to the `[not_before, not_after]` UTC window."""

    type: Literal["payment.execution_date"] = "payment.execution_date"
    not_before: AwareDatetime | None = None
    not_after: AwareDatetime | None = None

    @model_validator(mode="after")
    def ordered(self):
        """Reject a window whose `not_before` is after its `not_after`."""
        if self.not_before and self.not_after and self.not_before > self.not_after:
            raise ValueError("Inverted execution window")
        return self


class AgentRecurrenceConstraint(_Strict):
    """Restricts autonomous recurring payments by frequency and `max_occurrences`."""

    type: Literal["payment.agent_recurrence"] = "payment.agent_recurrence"
    frequency: str
    max_occurrences: StrictInt | None = Field(default=None, ge=1)


class PaymentReferenceConstraint(_Strict):
    """Binds a payment to a conditional transaction identifier or open checkout mandate digest."""

    type: Literal["payment.reference"] = "payment.reference"
    conditional_transaction_id: str


type CheckoutConstraint = Annotated[
    AllowedMerchantsConstraint | LineItemsConstraint, Field(discriminator="type")
]
type PaymentConstraint = Annotated[
    AmountRangeConstraint
    | BudgetConstraint
    | AllowedPayeesConstraint
    | AllowedPaymentInstrumentsConstraint
    | AllowedPISPsConstraint
    | ExecutionDateConstraint
    | AgentRecurrenceConstraint
    | PaymentReferenceConstraint,
    Field(discriminator="type"),
]


class OpenCheckoutMandate(_Strict):
    """User-authorized checkout constraints an agent may close autonomously."""

    vct: Literal["mandate.checkout.open.1"] = VCT_CHECKOUT_OPEN
    constraints: tuple[CheckoutConstraint, ...] = Field(min_length=1)


class ClosedCheckoutMandate(_Strict):
    """Binds a mandate to one exact merchant-signed checkout (`checkout_jwt`)."""

    vct: Literal["mandate.checkout.1"] = VCT_CHECKOUT
    checkout_jwt: str
    checkout_hash: str
    iat: StrictInt | None = None
    exp: StrictInt | None = None


class OpenPaymentMandate(_Strict):
    """User-authorized payment constraints; may pre-fix any closed-mandate property."""

    vct: Literal["mandate.payment.open.1"] = VCT_PAYMENT_OPEN
    constraints: tuple[PaymentConstraint, ...] = Field(min_length=1)
    transaction_id: str | None = None
    payee: Party | None = None
    payment_amount: PaymentAmount | None = None
    payment_instrument: PaymentInstrument | None = None

    @model_validator(mode="after")
    def check_fixed_amount(self):
        """Ensure a fixed `payment_amount` satisfies the mandate's own amount constraints."""
        a = self.payment_amount
        if a:
            for c in self.constraints:
                if isinstance(c, (AmountRangeConstraint, BudgetConstraint)) and (
                    a.currency != c.currency
                    or (c.max is not None and a.amount > c.max)
                    or (
                        isinstance(c, AmountRangeConstraint)
                        and c.min is not None
                        and a.amount < c.min
                    )
                ):
                    raise ValueError("Fixed payment violates amount constraint")
        return self


class ClosedPaymentMandate(_Strict):
    """Authorizes one payment; `transaction_id` is the bound Checkout Mandate's checkout_hash."""

    vct: Literal["mandate.payment.1"] = VCT_PAYMENT
    transaction_id: str
    payee: Party
    payment_amount: PaymentAmount
    payment_instrument: PaymentInstrument
    pisp: PISP | None = None
    execution_date: AwareDatetime | None = None
    risk_data: dict[str, Any] | None = None
    iat: StrictInt | None = None
    exp: StrictInt | None = None


class MandateReceipt(BaseModel):
    """Verifier-signed receipt JWT claims (Checkout / Payment receipts)."""

    model_config = ConfigDict(frozen=True, extra="allow")

    iss: str
    iat: StrictInt
    exp: StrictInt | None = None
    reference: str
    result: Literal["success", "error"]
    error: ReceiptError | None = None
    error_description: str | None = None
