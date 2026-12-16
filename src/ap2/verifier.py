"""AP2 v0.2 verification for Checkout Mandates (merchant) and Payment Mandates (credential
provider), in human-present and human-not-present (delegated) modes.

Checks: ECDSA signatures (user key for open / human-present, `cnf.jwk` agent key for closing),
`typ`, `aud`, `nonce`, `iat` freshness, `exp`, `sd_hash` chain binding, time narrowing along the
chain, `checkout_hash`, merchant `checkout_jwt` signature, unchanged open claims, every
constraint (unknown types fail), and payment-to-checkout binding (transaction id, amount, payee).

Each token kind is pinned to its explicit `typ` (SEC-22): open `dc+sd-jwt`, closed `kb+sd-jwt`,
receipt `ap2-receipt+jwt`, and `checkout_jwt` `JWT` (or absent, as other merchants emit it).
Callers may declare the expected `mode` before parsing, so a stripped closing KB-SD-JWT can never
be read as a different presentation shape (RFC 9901 §7.3).
"""

from __future__ import annotations

import calendar
import hmac
from collections import deque
from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from threading import Lock
from typing import Any, Protocol

from pydantic import BaseModel, StrictInt, ValidationError
from ucp.core.money import Money
from ucp.jose import ECDSA_ALGORITHMS, JOSEError, json_strict, jws_verify, sha256_b64url
from ucp.protocol.checkout import checkout_expired
from ucp.protocol.models import Checkout
from ucp.protocol.versions import parse_checkout

from ap2.issuer import (
    CLOSED_MANDATE_TYP,
    OPEN_MANDATE_TYP,
    RECEIPT_TYP,
    checkout_hash,
    mandate_reference,
)
from ap2.mandates import (
    PISP,
    AgentRecurrenceConstraint,
    AllowedMerchantsConstraint,
    AllowedPayeesConstraint,
    AllowedPaymentInstrumentsConstraint,
    AllowedPISPsConstraint,
    AmountRangeConstraint,
    AuthorizationMode,
    BudgetConstraint,
    ClosedCheckoutMandate,
    ClosedPaymentMandate,
    ExecutionDateConstraint,
    LineItemsConstraint,
    MandateReceipt,
    OpenCheckoutMandate,
    OpenPaymentMandate,
    Party,
    PaymentAmount,
    PaymentReferenceConstraint,
    ReceiptError,
)
from ap2.sdjwt import SDJWT, parse_chain, resolve_delegate_payload, sd_hash

CHECKOUT_JWT_TYPES: tuple[str | None, ...] = ("JWT", None)
MAX_CHAIN_LENGTH = 2


def _equal(a: str, b: str) -> bool:
    return a.isascii() and b.isascii() and hmac.compare_digest(a, b)


class MandateVerificationError(ValueError):
    """AP2 verification failure; `code` is the AP2 receipt error code."""

    def __init__(
        self, message: str, code: ReceiptError = "invalid_mandate", *, reason: str | None = None
    ) -> None:
        super().__init__(message)
        self.code: ReceiptError = code
        self.reason = reason or (
            "mandate_scope_mismatch"
            if code == "unresolved_constraint"
            else "mandate_invalid_signature"
        )


@dataclass(frozen=True, slots=True)
class _VerifiedChain[OpenT: BaseModel, ClosedT: BaseModel]:
    mode: AuthorizationMode
    closed: ClosedT
    open: OpenT | None
    reference: str
    open_reference: str | None = None


@dataclass(frozen=True, slots=True)
class VerifiedCheckoutMandate:
    """Verified AP2 Checkout Mandate coupled with the merchant-signed checkout."""

    mode: AuthorizationMode
    mandate: ClosedCheckoutMandate
    open_mandate: OpenCheckoutMandate | None
    checkout: Checkout
    merchant: Party
    total: PaymentAmount
    nonce: str
    reference: str
    open_reference: str | None = None
    raw_evidence: str = field(default="", repr=False)
    """The exact compact SD-JWT presentation, retained for disputes (PROTO-10)."""


@dataclass(frozen=True, slots=True)
class VerifiedPaymentMandate:
    """Verified AP2 Payment Mandate authorized for settlement."""

    mode: AuthorizationMode
    mandate: ClosedPaymentMandate
    open_mandate: OpenPaymentMandate | None
    reference: str
    reserved: bool
    raw_evidence: str = field(default="", repr=False)
    """The exact compact SD-JWT presentation, retained for disputes (PROTO-10)."""


@dataclass(frozen=True, slots=True)
class PaymentContext:
    """Facts only the credential provider knows, needed to resolve some payment constraints."""

    pisp: PISP | None = None
    last_payment: datetime | None = None
    prior_occurrences: int | None = None
    budget_spent: Mapping[str, int] = field(default_factory=dict)
    first_payment: datetime | None = None


def _now(now: datetime | None) -> int:
    if now is not None and now.utcoffset() is None:
        raise ValueError("Timezone required")
    return int((now or datetime.now(UTC)).timestamp())


class _Confirmation(BaseModel):
    jwk: dict[str, Any]


class _OpenClaims(BaseModel):
    """Issuer-signed open mandate JWT claims (RFC 7800 `cnf.jwk` names the agent key)."""

    iat: StrictInt
    exp: StrictInt
    cnf: _Confirmation


class _ClosedClaims(BaseModel):
    """Closing KB-SD-JWT claims."""

    iat: StrictInt
    aud: str
    nonce: str
    sd_hash: str | None = None
    exp: StrictInt | None = None


def _jwt_payload(
    token: str, jwk: Mapping[str, Any], *, what: str, typ: str | Collection[str | None]
) -> tuple[dict[str, Any], dict[str, Any]]:
    try:
        decoded = jws_verify(token, jwk, allowed_algs=ECDSA_ALGORITHMS, typ=typ)
        payload = json_strict(decoded.payload)
    except (JOSEError, ValueError) as exc:
        raise MandateVerificationError(f"{what}: {exc}", "invalid_credential") from exc
    if not isinstance(payload, dict):
        raise MandateVerificationError(
            f"{what}: JWT payload must be an object", "invalid_credential"
        )
    return decoded.header, payload


def _claims[C: BaseModel](model: type[C], payload: dict[str, Any], what: str) -> C:
    try:
        return model.model_validate(payload)
    except ValidationError as exc:
        err = exc.errors()[0]
        claim = ".".join(str(part) for part in err["loc"])
        raise MandateVerificationError(
            f"{what} claim {claim!r}: {err['msg']}", "invalid_credential"
        ) from exc


def _resolve[M: BaseModel](
    part: SDJWT, payload: dict[str, Any], model: type[M], what: str, *, open_mandate: bool
) -> M:
    try:
        resolved = resolve_delegate_payload(
            payload, part.disclosures, allow_undisclosed=not open_mandate
        )
        return model.model_validate(resolved)
    except JOSEError as exc:
        raise MandateVerificationError(f"{what}: {exc}", "invalid_credential") from exc
    except ValidationError as exc:
        unresolved = any(err["type"] == "union_tag_invalid" for err in exc.errors())
        raise MandateVerificationError(
            f"{what}: {exc.errors()[0]['msg']}",
            "unresolved_constraint" if unresolved else "invalid_mandate",
        ) from exc


def _verify_open_mandate[OpenT: BaseModel](
    part: SDJWT,
    user_jwk: Mapping[str, Any],
    open_model: type[OpenT],
    *,
    current: int,
    skew: int,
) -> tuple[OpenT, _OpenClaims, Mapping[str, Any]]:
    _, raw_open = _jwt_payload(part.jwt, user_jwk, what="Open mandate", typ=OPEN_MANDATE_TYP)
    open_claims = _claims(_OpenClaims, raw_open, "Open mandate")
    if "d" in open_claims.cnf.jwk:
        raise MandateVerificationError("Expected a public cnf.jwk", "invalid_credential")
    if open_claims.exp <= current:
        raise MandateVerificationError("Open mandate has expired", reason="mandate_expired")
    if open_claims.iat > current + skew or open_claims.exp <= open_claims.iat:
        raise MandateVerificationError("Open mandate iat/exp are invalid")
    opened = _resolve(part, raw_open, open_model, "Open mandate", open_mandate=True)
    return opened, open_claims, open_claims.cnf.jwk


def _verify_closed_payload(
    closed_part: SDJWT,
    open_part: SDJWT | None,
    closing_jwk: Mapping[str, Any],
    open_claims: _OpenClaims | None,
    *,
    audiences: frozenset[str],
    nonce: str,
    current: int,
    skew: int,
    max_age: timedelta,
) -> dict[str, Any]:
    _, raw_closed = _jwt_payload(
        closed_part.jwt, closing_jwk, what="Closed mandate", typ=CLOSED_MANDATE_TYP
    )
    claims = _claims(_ClosedClaims, raw_closed, "Closed mandate")
    if claims.aud not in audiences:
        raise MandateVerificationError("Closed mandate audience mismatch", "invalid_credential")
    if not nonce or not _equal(claims.nonce, nonce):
        raise MandateVerificationError("Closed mandate nonce mismatch", "invalid_credential")
    if claims.iat > current + skew or claims.iat < current - int(max_age.total_seconds()):
        raise MandateVerificationError("Closed mandate iat is not fresh", "invalid_credential")
    if claims.exp is not None and claims.exp <= current:
        raise MandateVerificationError("Closed mandate has expired", reason="mandate_expired")
    if claims.exp is not None and claims.exp <= claims.iat:
        raise MandateVerificationError("Closed mandate iat/exp are invalid")
    if open_claims is not None and open_part is not None:
        if not open_claims.iat <= claims.iat < open_claims.exp or (
            claims.exp is not None and claims.exp > open_claims.exp
        ):
            raise MandateVerificationError("Closed mandate is outside the open mandate's validity")
        if claims.sd_hash is None or not _equal(claims.sd_hash, sd_hash(open_part)):
            raise MandateVerificationError("Closed mandate sd_hash does not bind the open mandate")
    elif claims.sd_hash is not None:
        raise MandateVerificationError("Human-present mandate must not carry sd_hash")
    return raw_closed


def _assert_open_claims_unchanged(open_mandate: BaseModel, closed: BaseModel) -> None:
    open_values = open_mandate.model_dump(exclude={"vct", "constraints"}, exclude_none=True)
    closed_values = closed.model_dump(exclude_none=True)
    for name, value in open_values.items():
        if closed_values.get(name) != value:
            raise MandateVerificationError(f"Closed mandate changed open claim {name!r}")


def _verify_chain[OpenT: BaseModel, ClosedT: BaseModel](
    presentation: str,
    *,
    open_model: type[OpenT],
    closed_model: type[ClosedT],
    user_jwk: Mapping[str, Any],
    audience: str | Collection[str],
    nonce: str,
    now: datetime | None,
    max_age: timedelta,
    clock_skew: timedelta,
    mode: AuthorizationMode | None,
) -> _VerifiedChain[OpenT, ClosedT]:
    try:
        chain = parse_chain(presentation)
    except JOSEError as exc:
        raise MandateVerificationError(str(exc), "invalid_credential") from exc
    if not 1 <= len(chain) <= MAX_CHAIN_LENGTH:
        raise MandateVerificationError(
            "Mandate chain must have one or two SD-JWTs", "invalid_mandate"
        )
    if mode is not None and (len(chain) == 2) != (mode == "human_not_present"):
        raise MandateVerificationError(f"Expected a {mode} mandate", "invalid_mandate")
    audiences = frozenset({audience} if isinstance(audience, str) else audience)

    current, skew = _now(now), int(clock_skew.total_seconds())
    open_part: SDJWT | None = None
    open_mandate: OpenT | None = None
    open_claims: _OpenClaims | None = None
    closing_jwk: Mapping[str, Any] = user_jwk

    if len(chain) == 2:
        open_part = chain[0]
        open_mandate, open_claims, closing_jwk = _verify_open_mandate(
            open_part, user_jwk, open_model, current=current, skew=skew
        )

    raw_closed = _verify_closed_payload(
        chain[-1],
        open_part,
        closing_jwk,
        open_claims,
        audiences=audiences,
        nonce=nonce,
        current=current,
        skew=skew,
        max_age=max_age,
    )
    closed = _resolve(chain[-1], raw_closed, closed_model, "Closed mandate", open_mandate=False)
    if open_mandate is not None:
        _assert_open_claims_unchanged(open_mandate, closed)

    return _VerifiedChain(
        mode="human_not_present" if open_mandate is not None else "human_present",
        closed=closed,
        open=open_mandate,
        reference=mandate_reference(presentation),
        open_reference=sd_hash(open_part) if open_part is not None else None,
    )


def _parse_checkout(payload: dict[str, Any], merchant: Party) -> Checkout:
    """Parse the merchant-signed UCP checkout strictly: every line item and the total must parse."""
    lines = payload.get("line_items")
    if not isinstance(lines, list) or any(
        not isinstance(line, dict)
        or not isinstance(line.get("item"), dict)
        or not isinstance(line["item"].get("id"), str)
        or not line["item"]["id"].strip()
        or type(line.get("quantity")) is not int
        or line["quantity"] <= 0
        or ("price" in line["item"] and type(line["item"]["price"]) is not int)
        for line in lines
    ):
        raise MandateVerificationError("checkout_jwt line item is malformed")
    totals = payload.get("totals")
    if (
        not isinstance(totals, list)
        or any(not isinstance(t, dict) or type(t.get("amount")) is not int for t in totals)
        or sum(t.get("type") == "total" for t in totals) != 1
        or "total" in payload
    ):
        raise MandateVerificationError("Invalid checkout_jwt total")
    try:
        Money(amount_minor=0, currency=payload["currency"])
        if not isinstance(payload["id"], str) or not payload["id"] or not lines:
            raise ValueError
        checkout = parse_checkout(payload, merchant_host=merchant.website or merchant.id or "")
    except (ValueError, KeyError, TypeError) as exc:
        raise MandateVerificationError("checkout_jwt is not a valid UCP checkout") from exc
    if len(lines) != len(checkout.line_items):
        raise MandateVerificationError("checkout_jwt line item is malformed")
    return checkout


def _max_flow(adj: list[dict[int, int]], source: int, sink: int) -> int:
    """Edmonds-Karp max-flow over residual capacities."""
    flow = 0
    while True:
        parent = [-1] * len(adj)
        parent[source] = source
        queue: deque[int] = deque([source])
        while queue and parent[sink] == -1:
            u = queue.popleft()
            for v, cap in adj[u].items():
                if cap > 0 and parent[v] == -1:
                    parent[v] = u
                    queue.append(v)
        if parent[sink] == -1:
            return flow
        pushed = adj[parent[sink]][sink]
        v = parent[sink]
        while v != source:
            pushed = min(pushed, adj[parent[v]][v])
            v = parent[v]
        v = sink
        while v != source:
            u = parent[v]
            adj[u][v] -= pushed
            adj[v][u] = adj[v].get(u, 0) + pushed
            v = u
        flow += pushed


def _line_items_satisfied(constraint: LineItemsConstraint, checkout: Checkout) -> bool:
    """Max-flow: every purchased unit must map to a requirement accepting it, within quantity."""
    demanded = sum(line.quantity for line in checkout.line_items)
    if demanded != sum(req.quantity for req in constraint.items):
        return False
    n, m = len(checkout.line_items), len(constraint.items)
    source, sink = 0, n + m + 1
    adj: list[dict[int, int]] = [{} for _ in range(sink + 1)]
    for i, line in enumerate(checkout.line_items, start=1):
        adj[source][i] = line.quantity
        for j, req in enumerate(constraint.items, start=n + 1):
            if any(item.id == line.sku_id for item in req.acceptable_items):
                adj[i][j] = line.quantity
    for j, req in enumerate(constraint.items, start=n + 1):
        adj[j][sink] = req.quantity
    return _max_flow(adj, source, sink) == demanded


def _verify_checkout_constraints(constraints: Any, checkout: Checkout, merchant: Party) -> None:
    for constraint in constraints:
        match constraint:
            case AllowedMerchantsConstraint(allowed=allowed):
                if not any(p.matches(merchant) for p in allowed):
                    raise MandateVerificationError(
                        "Merchant is not allowed by the open mandate", "unresolved_constraint"
                    )
            case LineItemsConstraint():
                if not _line_items_satisfied(constraint, checkout):
                    raise MandateVerificationError(
                        "Checkout line items violate the open mandate", "unresolved_constraint"
                    )
            case _:
                raise _fail("Unsupported checkout constraint")


def verify_checkout_mandate(
    presentation: str,
    *,
    user_jwk: Mapping[str, Any],
    merchant_jwk: Mapping[str, Any],
    merchant: Party,
    nonce: str,
    audience: str | Collection[str] = "merchant",
    expected_checkout_jwt: str | None = None,
    now: datetime | None = None,
    max_age: timedelta = timedelta(minutes=5),
    clock_skew: timedelta = timedelta(seconds=60),
    mode: AuthorizationMode | None = None,
) -> VerifiedCheckoutMandate:
    """Merchant-side verification of an AP2 Checkout Mandate presentation.

    `audience` lists the accepted `aud` values: AP2 examples use `"merchant"`; pass the merchant
    origin too (or instead) to bind mandates to this merchant (SEC-19).
    """
    verified = _verify_chain(
        presentation,
        open_model=OpenCheckoutMandate,
        closed_model=ClosedCheckoutMandate,
        user_jwk=user_jwk,
        audience=audience,
        nonce=nonce,
        now=now,
        max_age=max_age,
        clock_skew=clock_skew,
        mode=mode,
    )
    mandate = verified.closed
    if not mandate.checkout_jwt.isascii() or not _equal(
        mandate.checkout_hash, checkout_hash(mandate.checkout_jwt)
    ):
        raise MandateVerificationError("checkout_hash does not match checkout_jwt")
    if expected_checkout_jwt is not None and mandate.checkout_jwt != expected_checkout_jwt:
        raise MandateVerificationError(
            "checkout_jwt is not the merchant's current checkout", reason="mandate_scope_mismatch"
        )
    _, raw_checkout = _jwt_payload(
        mandate.checkout_jwt, merchant_jwk, what="checkout_jwt", typ=CHECKOUT_JWT_TYPES
    )
    checkout = _parse_checkout(raw_checkout, merchant)
    if checkout.status != "ready_for_complete" or checkout_expired(
        raw_checkout, now or datetime.now(UTC)
    ):
        raise MandateVerificationError(
            "Checkout is not ready or has expired", reason="mandate_scope_mismatch"
        )
    if verified.open is not None:
        _verify_checkout_constraints(verified.open.constraints, checkout, merchant)
    if checkout.total is None:
        raise MandateVerificationError("checkout_jwt lacks a total")
    return VerifiedCheckoutMandate(
        mode=verified.mode,
        mandate=mandate,
        open_mandate=verified.open,
        checkout=checkout,
        merchant=merchant,
        nonce=nonce,
        total=PaymentAmount(amount=checkout.total.amount_minor, currency=checkout.total.currency),
        reference=verified.reference,
        open_reference=verified.open_reference,
        raw_evidence=presentation,
    )


def _fail(message: str) -> MandateVerificationError:
    return MandateVerificationError(message, "unresolved_constraint")


_RECURRENCE_MONTHS: frozendict[str, int] = frozendict(
    {"MONTHLY": 1, "QUARTERLY": 3, "ANNUALLY": 12, "YEARLY": 12}
)
_RECURRENCE_DAYS: frozendict[str, int] = frozendict({"DAILY": 1, "WEEKLY": 7, "BIWEEKLY": 14})
RECURRENCE_FREQUENCIES: frozenset[str] = frozenset(
    {"ON_DEMAND", *_RECURRENCE_MONTHS, *_RECURRENCE_DAYS}
)


def _add_months(anchor: datetime, months: int) -> datetime:
    """Calendar month arithmetic clamped to month end (Jan 31 + 1m = Feb 28/29)."""
    index = anchor.month - 1 + months
    year, month = anchor.year + index // 12, index % 12 + 1
    return anchor.replace(
        year=year, month=month, day=min(anchor.day, calendar.monthrange(year, month)[1])
    )


def next_recurrence_due(anchor: datetime, frequency: str, steps: int = 1) -> datetime | None:
    """Due time `steps` periods after `anchor`, computed from the anchor (never chained).

    Anchoring on the first payment keeps month-end schedules stable: Jan 31 + 1m = Feb 28,
    + 2m = Mar 31. Wall-clock arithmetic happens in the anchor's own zone (`ZoneInfo` handles
    DST), and the result is returned in UTC. `ON_DEMAND` has no due date.
    """
    if anchor.utcoffset() is None:
        raise _fail("Missing recurrence timestamp")
    if frequency == "ON_DEMAND":
        return None
    if frequency in _RECURRENCE_DAYS:
        local = anchor + timedelta(days=_RECURRENCE_DAYS[frequency] * steps)
    elif frequency in _RECURRENCE_MONTHS:
        local = _add_months(anchor, _RECURRENCE_MONTHS[frequency] * steps)
    else:
        raise _fail("Unknown recurrence history or frequency")
    # Re-resolve the wall-clock time in the anchor zone (fold=0: earlier of an ambiguous pair).
    return local.replace(fold=0).astimezone(UTC)


def _check_payment_constraint(
    constraint: Any,
    mandate: ClosedPaymentMandate,
    ctx: PaymentContext,
    at: datetime,
    checkout: VerifiedCheckoutMandate | None,
    clock_skew: timedelta,
) -> None:
    amount = mandate.payment_amount
    match constraint:
        case AmountRangeConstraint():
            if constraint.currency.upper() != amount.currency.upper():
                raise _fail("Payment currency violates payment.amount_range")
            if (constraint.min is not None and amount.amount < constraint.min) or (
                constraint.max is not None and amount.amount > constraint.max
            ):
                raise _fail("Payment amount violates payment.amount_range")
        case BudgetConstraint():
            spent = ctx.budget_spent.get(constraint.currency.upper(), 0)
            if (
                constraint.currency.upper() != amount.currency.upper()
                or spent < 0
                or spent + amount.amount > constraint.max
            ):
                raise _fail("Payment exceeds payment.budget")
        case AllowedPayeesConstraint(allowed=allowed):
            if not any(p.matches(mandate.payee) for p in allowed):
                raise _fail("Payee violates payment.allowed_payees")
        case AllowedPaymentInstrumentsConstraint(allowed=allowed):
            if (mandate.payment_instrument.id, mandate.payment_instrument.type) not in {
                (i.id, i.type) for i in allowed
            }:
                raise _fail("Instrument violates payment.allowed_payment_instruments")
        case AllowedPISPsConstraint(allowed=allowed):
            effective = ctx.pisp or mandate.pisp
            if (
                effective is None
                or (ctx.pisp and mandate.pisp and not ctx.pisp.matches(mandate.pisp))
                or not any(p.matches(effective) for p in allowed)
            ):
                raise _fail("PISP violates payment.allowed_pisps")
        case ExecutionDateConstraint():
            target = mandate.execution_date or at
            if (constraint.not_before and target < constraint.not_before) or (
                constraint.not_after and target > constraint.not_after
            ):
                raise _fail("Payment is outside payment.execution_date")
        case AgentRecurrenceConstraint():
            count = ctx.prior_occurrences
            if count is None or count < 0:
                raise _fail("Unknown recurrence history or frequency")
            if constraint.frequency not in RECURRENCE_FREQUENCIES:
                raise _fail("Unknown recurrence history or frequency")
            if count:
                anchor = ctx.first_payment or ctx.last_payment
                if anchor is None or anchor.utcoffset() is None:
                    raise _fail("Missing recurrence timestamp")
                steps = count if ctx.first_payment is not None else 1
                due = next_recurrence_due(anchor, constraint.frequency, steps)
                if due is not None and at + clock_skew < due:
                    raise _fail("Payment violates recurrence frequency")
            if constraint.max_occurrences is not None and count >= constraint.max_occurrences:
                raise _fail("payment.agent_recurrence max_occurrences reached")
        case PaymentReferenceConstraint():
            # AP2: the approved checkout's delegate chain must contain the open Checkout Mandate
            # whose hash this names (PROTO-10). Unverifiable without that checkout: fail closed.
            reference = checkout.open_reference if checkout is not None else None
            if reference is None or not _equal(constraint.conditional_transaction_id, reference):
                raise _fail("Payment does not reference the open checkout mandate")
        case _:
            raise _fail("Unsupported payment constraint")


def _verify_checkout_binding(
    mandate: ClosedPaymentMandate, checkout: VerifiedCheckoutMandate
) -> None:
    if not _equal(mandate.transaction_id, checkout.mandate.checkout_hash):
        raise MandateVerificationError("Payment transaction_id is not bound to the checkout")
    if mandate.payment_amount != checkout.total:
        raise MandateVerificationError("Payment amount does not equal the checkout total")
    if not mandate.payee.matches(checkout.merchant):
        raise MandateVerificationError("Payment payee is not the checkout merchant")


def verify_payment_mandate(
    presentation: str,
    *,
    user_jwk: Mapping[str, Any],
    nonce: str,
    checkout: VerifiedCheckoutMandate | None = None,
    context: PaymentContext | None = None,
    ledger: PaymentLedger | None = None,
    expected_instrument: tuple[str | None, str | None] | None = None,
    validation_only: bool = False,
    audience: str | Collection[str] = "credential-provider",
    now: datetime | None = None,
    max_age: timedelta = timedelta(minutes=5),
    clock_skew: timedelta = timedelta(seconds=60),
    mode: AuthorizationMode | None = None,
) -> VerifiedPaymentMandate:
    """Credential-provider-side verification of an AP2 Payment Mandate presentation.

    Settlement requires a verified checkout and an atomic ledger. validation_only
    performs offline checks without reserving funds and returns reserved=False.
    """
    verified = _verify_chain(
        presentation,
        open_model=OpenPaymentMandate,
        closed_model=ClosedPaymentMandate,
        user_jwk=user_jwk,
        audience=audience,
        nonce=nonce,
        now=now,
        max_age=max_age,
        clock_skew=clock_skew,
        mode=mode,
    )
    mandate = verified.closed
    at = now or datetime.now(UTC)

    def validate(ctx: PaymentContext) -> None:
        if verified.open is not None:
            for constraint in verified.open.constraints:
                _check_payment_constraint(constraint, mandate, ctx, at, checkout, clock_skew)

    if expected_instrument is not None and expected_instrument != (
        mandate.payment_instrument.id,
        mandate.payment_instrument.type,
    ):
        raise _fail("Payment instrument mismatch")
    if checkout is None and not validation_only:
        raise MandateVerificationError("Verified checkout required")
    if checkout is not None:
        _verify_checkout_binding(mandate, checkout)

    if validation_only:
        validate(context or PaymentContext())
    else:
        if ledger is None:
            raise MandateVerificationError("Payment ledger required")
        # Scope spend to the signed input. Alternate encodings of the ECDSA
        # signature must not mint a separate budget for the same delegation.
        scope = (
            sha256_b64url(parse_chain(presentation)[0].jwt.rsplit(".", 1)[0])
            if verified.open
            else mandate.transaction_id
        )
        ledger.reserve(scope, mandate, nonce, at, context.pisp if context else None, validate)
    return VerifiedPaymentMandate(
        reserved=not validation_only,
        mode=verified.mode,
        mandate=mandate,
        open_mandate=verified.open,
        reference=verified.reference,
        raw_evidence=presentation,
    )


def verify_receipt(
    token: str,
    *,
    issuer: str,
    now: datetime | None = None,
    max_age: timedelta = timedelta(minutes=5),
    verifier_jwk: Mapping[str, Any],
    presentation: str | None = None,
) -> MandateReceipt:
    """Verify a receipt JWT and (optionally) that it references `presentation`."""
    _, payload = _jwt_payload(token, verifier_jwk, what="Receipt", typ=RECEIPT_TYP)
    try:
        receipt = MandateReceipt.model_validate(payload)
    except ValidationError as exc:
        raise MandateVerificationError(f"Receipt: {exc.errors()[0]['msg']}") from exc
    current = _now(now)
    if (
        receipt.iss != issuer
        or (receipt.exp is not None and receipt.exp <= max(current, receipt.iat))
        or not current - max_age.total_seconds() <= receipt.iat <= current + 60
    ):
        raise MandateVerificationError("Receipt issuer or timestamp invalid")
    if presentation is not None and receipt.reference != mandate_reference(presentation):
        raise MandateVerificationError("Receipt reference does not match the mandate")
    return receipt


class PaymentLedger(Protocol):
    def reserve(
        self,
        scope: str,
        mandate: ClosedPaymentMandate,
        nonce: str,
        at: datetime,
        pisp: PISP | None,
        validate: Callable[[PaymentContext], None],
    ) -> None:
        """Atomically reject replays, validate current history and reserve spend."""


class InMemoryPaymentLedger:
    """Single-process reference ledger. A failed validation consumes nothing."""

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
