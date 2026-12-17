import inspect
import json
from collections.abc import AsyncGenerator, Callable
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from ucp.jose import JOSEError, b64url_decode, b64url_encode, json_compact, jws_sign

from ap2 import (
    PISP,
    RECEIPT_TYP,
    SDJWT,
    AcceptableItem,
    AgentRecurrenceConstraint,
    AllowedMerchantsConstraint,
    AllowedPayeesConstraint,
    AllowedPaymentInstrumentsConstraint,
    AllowedPISPsConstraint,
    AmountRangeConstraint,
    BudgetConstraint,
    ExecutionDateConstraint,
    LineItemRequirement,
    LineItemsConstraint,
    LocalSigner,
    MandateVerificationError,
    OpenCheckoutMandate,
    OpenPaymentMandate,
    Party,
    PaymentAmount,
    PaymentContext,
    PaymentInstrument,
    PaymentReferenceConstraint,
    VerifiedCheckoutMandate,
    checkout_hash,
    close_mandate,
    closed_checkout_mandate,
    closed_payment_mandate,
    issue_open_mandate,
    issue_receipt,
    parse_chain,
    serialize_chain,
    verify_checkout_mandate,
    verify_payment_mandate,
    verify_receipt,
)
from ap2.sdjwt import (
    decode_disclosure,
    delegate_payload_claim,
    disclosure_digest,
    make_disclosure,
    resolve_delegate_payload,
)
from ap2.testing import FakePaymentLedger
from ap2.ucp import sign_merchant_authorization, verify_merchant_authorization

NOW = datetime(2026, 12, 12, 12, 0, tzinfo=UTC)
USER = LocalSigner.generate(kid="user-1")
AGENT = LocalSigner.generate(kid="agent-1")
MERCHANT = LocalSigner.generate(kid="merchant-1")
SHOP = Party(id="m-1", name="Shop", website="https://shop.example")
CARD = PaymentInstrument(id="card-1", type="card", description="Visa ··· 4242")


async def _checkout_jwt(
    *, items: list[tuple[str, int, int]] | None = None, total: int | None = None
) -> str:
    lines = items or [("sku-10", 1, 8000)]
    checkout = {
        "id": "chk-1",
        "ucp": {"version": "2026-08-25", "payment_handlers": {}},
        "links": [],
        "status": "ready_for_complete",
        "currency": "USD",
        "line_items": [
            {
                "id": f"li-{i}",
                "totals": [{"type": "total", "amount": qty * price}],
                "item": {"id": sku, "title": sku, "price": price},
                "quantity": qty,
            }
            for i, (sku, qty, price) in enumerate(lines)
        ],
        "totals": [
            {
                "type": "total",
                "amount": total if total is not None else sum(q * p for _, q, p in lines),
            }
        ],
    }
    signed = {
        **checkout,
        "ap2": {
            "merchant_authorization": await sign_merchant_authorization(checkout, signer=MERCHANT)
        },
    }
    return verify_merchant_authorization(signed, signing_keys=[MERCHANT.public_jwk()])


async def _open_checkout(*constraints, expires: timedelta = timedelta(hours=1)) -> SDJWT:
    return await issue_open_mandate(
        OpenCheckoutMandate(
            constraints=constraints or (AllowedMerchantsConstraint(allowed=(SHOP,)),)
        ),
        signer=USER,
        agent_jwk=AGENT.public_jwk(),
        expires_at=NOW + expires,
        issued_at=NOW - timedelta(minutes=1),
    )


def _verify_checkout(presentation: str, **kw: Any) -> VerifiedCheckoutMandate:
    args: dict[str, Any] = {
        "user_jwk": USER.public_jwk(),
        "merchant_jwk": MERCHANT.public_jwk(),
        "merchant": Party(website="https://www.shop.example"),
        "nonce": "n-1",
        "now": NOW,
    }
    args.update(kw)
    return verify_checkout_mandate(presentation, **args)


async def _fails(code: str, match: str, fn: Callable[[], object] | AsyncGenerator[object]) -> None:
    """Expect `fn` to raise; `fn` is a callable or a lazy `(expr for _ in [0])` with awaits."""
    with pytest.raises(MandateVerificationError, match=match) as exc_info:
        if isinstance(fn, AsyncGenerator):
            async for _ in fn:
                pass
        else:
            result = fn()
            if inspect.isawaitable(result):
                await result
    assert exc_info.value.code == code


async def test_human_present_checkout_and_payment_flow() -> None:
    """Payment-to-checkout bindings."""
    cjwt = await _checkout_jwt()
    checkout_mandate = closed_checkout_mandate(cjwt)
    assert checkout_mandate.checkout_hash == checkout_hash(cjwt)
    presentation = await close_mandate(checkout_mandate, signer=USER, nonce="n-1", issued_at=NOW)
    assert len(parse_chain(presentation)) == 1

    verified = _verify_checkout(presentation, expected_checkout_jwt=cjwt)
    assert verified.mode == "human_present"
    assert verified.total == PaymentAmount(amount=8000, currency="USD")
    assert verified.checkout.id == "chk-1"

    payment = closed_payment_mandate(
        checkout_mandate,
        payee=SHOP,
        amount=PaymentAmount(amount=8000, currency="USD"),
        instrument=CARD,
    )
    pay_presentation = await close_mandate(payment, signer=USER, nonce="p-1", issued_at=NOW)
    verified_payment = verify_payment_mandate(
        pay_presentation,
        user_jwk=USER.public_jwk(),
        nonce="p-1",
        ledger=FakePaymentLedger(),
        checkout=verified,
        now=NOW,
    )
    assert verified_payment.mode == "human_present"
    assert verified_payment.mandate.transaction_id == checkout_mandate.checkout_hash

    receipt = await issue_receipt(
        presentation, issuer="https://shop.example", signer=MERCHANT, issued_at=NOW, order_id="o-1"
    )
    parsed = verify_receipt(
        receipt,
        now=NOW,
        issuer="https://shop.example",
        verifier_jwk=MERCHANT.public_jwk(),
        presentation=presentation,
    )
    assert parsed.result == "success"
    assert parsed.model_extra == {"order_id": "o-1"}
    error_receipt = await issue_receipt(
        presentation, issuer="https://shop.example", signer=MERCHANT, error="unresolved_constraint"
    )
    assert (
        verify_receipt(
            error_receipt, issuer="https://shop.example", verifier_jwk=MERCHANT.public_jwk()
        ).result
        == "error"
    )
    await _fails(
        "invalid_mandate",
        "reference",
        lambda: verify_receipt(
            receipt,
            now=NOW,
            issuer="https://shop.example",
            verifier_jwk=MERCHANT.public_jwk(),
            presentation=pay_presentation,
        ),
    )
    bad_receipt = await jws_sign(
        json_compact({"iss": "x"}), signer=MERCHANT, header={"typ": RECEIPT_TYP}
    )
    wrong_typ = await jws_sign(json_compact({"iss": "x"}), signer=MERCHANT, header={"typ": "JWT"})
    await _fails(
        "invalid_credential",
        "Unexpected JWS typ",
        lambda: verify_receipt(
            wrong_typ, issuer="https://shop.example", verifier_jwk=MERCHANT.public_jwk()
        ),
    )
    await _fails(
        "invalid_mandate",
        "Receipt",
        lambda: verify_receipt(
            bad_receipt, issuer="https://shop.example", verifier_jwk=MERCHANT.public_jwk()
        ),
    )

    other_hash = closed_payment_mandate(
        closed_checkout_mandate(await _checkout_jwt(total=1)), payee=SHOP,
        amount=PaymentAmount(amount=8000, currency="USD"), instrument=CARD,
    )  # fmt: skip
    wrong_amount = payment.model_copy(
        update={"payment_amount": PaymentAmount(amount=7999, currency="USD")}
    )
    wrong_payee = payment.model_copy(update={"payee": Party(website="https://evil.example")})
    for mandate, match in (
        (other_hash, "transaction_id"),
        (wrong_amount, "amount"),
        (wrong_payee, "payee"),
    ):
        pres = await close_mandate(mandate, signer=USER, nonce="p-1", issued_at=NOW)
        await _fails("invalid_mandate", match, lambda pres=pres: verify_payment_mandate(
            pres, user_jwk=USER.public_jwk(), nonce="p-1",ledger=FakePaymentLedger(), checkout=verified, now=NOW))  # fmt: skip


async def test_human_not_present_delegated_checkout() -> None:
    """Checks, in order:

    - The private 'd' member must never be embedded in cnf.
    - Same flow when the open mandate is handed over as a serialized string.
    - Constraint violations.
    """
    cjwt = await _checkout_jwt(items=[("sku-red", 1, 3000), ("sku-blue", 2, 2500)])
    open_mandate = await _open_checkout(
        AllowedMerchantsConstraint(allowed=(Party(name="Other", id="other"), SHOP)),
        LineItemsConstraint(
            items=(
                LineItemRequirement(
                    id="shirt",
                    acceptable_items=(AcceptableItem(id="sku-red"), AcceptableItem(id="sku-blue")),
                    quantity=2,
                ),
                LineItemRequirement(
                    id="extra", acceptable_items=(AcceptableItem(id="sku-blue"),), quantity=1
                ),
            )
        ),
    )
    cnf_jwk = json.loads(b64url_decode(open_mandate.jwt.split(".")[1]))["cnf"]["jwk"]
    assert cnf_jwk == AGENT.public_jwk()

    presentation = await close_mandate(
        closed_checkout_mandate(cjwt),
        signer=AGENT,
        nonce="n-1",
        open_mandate=open_mandate,
        issued_at=NOW,
    )
    assert presentation.count("~~") == 1
    assert len(parse_chain(presentation)) == 2
    assert serialize_chain(parse_chain(presentation)) == presentation

    verified = _verify_checkout(presentation)
    assert verified.mode == "human_not_present"
    assert verified.open_mandate is not None

    as_string = await close_mandate(
        closed_checkout_mandate(cjwt),
        signer=AGENT,
        nonce="n-1",
        open_mandate=open_mandate.serialize(),
        issued_at=NOW,
    )
    assert _verify_checkout(as_string).mode == "human_not_present"

    await _fails(
        "unresolved_constraint",
        "Merchant",
        lambda: _verify_checkout(presentation, merchant=Party(id="m-2", name="Shop")),
    )
    too_many = await close_mandate(
        closed_checkout_mandate(await _checkout_jwt(items=[("sku-blue", 4, 2500)])), signer=AGENT, nonce="n-1",
        open_mandate=open_mandate, issued_at=NOW,
    )  # fmt: skip
    await _fails("unresolved_constraint", "line items", lambda: _verify_checkout(too_many))
    wrong_item = await close_mandate(
        closed_checkout_mandate(await _checkout_jwt(items=[("sku-green", 1, 100)])), signer=AGENT, nonce="n-1",
        open_mandate=open_mandate, issued_at=NOW,
    )  # fmt: skip
    await _fails("unresolved_constraint", "line items", lambda: _verify_checkout(wrong_item))


async def test_chain_security_checks() -> None:
    """Checks, in order:

    - Wrong keys: agent not named in cnf, user key forged, merchant checkout forged.
    - Human-present mandate signed by someone other than the user.
    - Replay / audience / freshness.
    - Closing outside the open mandate's validity window.
    - Open mandate bound to a different open mandate (sd_hash mismatch) via splicing.
    - Human-present mandate must not carry sd_hash.
    - Checkout_hash / expected checkout mismatches.
    - Structural problems.
    """
    cjwt = await _checkout_jwt()
    mandate = closed_checkout_mandate(cjwt)
    open_mandate = await _open_checkout()
    good = await close_mandate(
        mandate, signer=AGENT, nonce="n-1", open_mandate=open_mandate, issued_at=NOW
    )

    rogue = LocalSigner.generate(kid="rogue")
    await _fails("invalid_credential", "Closed mandate", (_verify_checkout(
        await close_mandate(mandate, signer=rogue, nonce="n-1", open_mandate=open_mandate, issued_at=NOW)) for _ in [0]))  # fmt: skip
    await _fails(
        "invalid_credential",
        "Open mandate",
        lambda: _verify_checkout(good, user_jwk=rogue.public_jwk()),
    )
    await _fails(
        "invalid_credential",
        "checkout_jwt",
        lambda: _verify_checkout(good, merchant_jwk=rogue.public_jwk()),
    )
    await _fails(
        "invalid_credential",
        "Closed mandate",
        (
            _verify_checkout(await close_mandate(mandate, signer=AGENT, nonce="n-1", issued_at=NOW))
            for _ in [0]
        ),
    )

    await _fails("invalid_credential", "nonce", lambda: _verify_checkout(good, nonce="n-2"))
    await _fails(
        "invalid_credential",
        "audience",
        lambda: _verify_checkout(good, audience="credential-provider"),
    )
    await _fails(
        "invalid_credential",
        "fresh",
        lambda: _verify_checkout(good, now=NOW + timedelta(minutes=10)),
    )
    await _fails(
        "invalid_mandate", "iat", lambda: _verify_checkout(good, now=NOW - timedelta(minutes=10))
    )
    human_present = await close_mandate(mandate, signer=USER, nonce="n-1", issued_at=NOW)
    await _fails(
        "invalid_credential",
        "fresh",
        lambda: _verify_checkout(human_present, now=NOW - timedelta(minutes=10)),
    )
    await _fails(
        "invalid_mandate",
        "expired",
        lambda: _verify_checkout(good, now=NOW + timedelta(hours=2), max_age=timedelta(days=1)),
    )

    early = await close_mandate(
        mandate,
        signer=AGENT,
        nonce="n-1",
        open_mandate=open_mandate,
        issued_at=NOW - timedelta(minutes=2),
    )
    await _fails("invalid_mandate", "validity", lambda: _verify_checkout(early))

    other_open = await _open_checkout()
    spliced = other_open.serialize() + "~" + parse_chain(good)[1].serialize()
    await _fails("invalid_mandate", "sd_hash", lambda: _verify_checkout(spliced))
    await _fails(
        "invalid_mandate",
        "sd_hash",
        lambda: _verify_checkout(parse_chain(good)[1].serialize(), user_jwk=AGENT.public_jwk()),
    )

    bad_hash = mandate.model_copy(update={"checkout_hash": checkout_hash("other")})
    await _fails(
        "invalid_mandate",
        "checkout_hash",
        (
            _verify_checkout(await close_mandate(bad_hash, signer=USER, nonce="n-1", issued_at=NOW))
            for _ in [0]
        ),
    )
    await _fails(
        "invalid_mandate",
        "current checkout",
        (_verify_checkout(good, expected_checkout_jwt=await _checkout_jwt(total=1)) for _ in [0]),
    )

    await _fails("invalid_credential", "end with", lambda: _verify_checkout("abc"))
    await _fails(
        "invalid_mandate",
        "one or two",
        lambda: _verify_checkout(f"{open_mandate.serialize()}~{good}"),
    )
    await _fails("invalid_credential", "Malformed", lambda: _verify_checkout("~~"))
    payment_pres = await close_mandate(
        closed_payment_mandate(mandate, payee=SHOP, amount=PaymentAmount(amount=8000, currency="USD"), instrument=CARD),
        signer=USER, nonce="n-1", audience="merchant", issued_at=NOW,
    )  # fmt: skip
    await _fails("invalid_mandate", "Closed mandate", lambda: _verify_checkout(payment_pres))


async def _raw_closed(
    payload_extra: dict,
    *,
    header: dict | None = None,
    key: LocalSigner = USER,
    element: dict | None = None,
) -> str:
    element = element or closed_checkout_mandate(await _checkout_jwt()).model_dump()
    delegate, disclosure = delegate_payload_claim(element)
    payload = {
        "iat": int(NOW.timestamp()),
        "aud": "merchant",
        "nonce": "n-1",
        "_sd_alg": "sha-256",
        "delegate_payload": delegate,
    }
    payload.update(payload_extra)
    payload = {k: v for k, v in payload.items() if v is not None}
    jwt = await jws_sign(
        json_compact(payload),
        signer=key,
        header=header if header is not None else {"typ": "kb+sd-jwt"},
    )
    return SDJWT(jwt=jwt, disclosures=(disclosure,)).serialize()


async def _raw_open(payload_extra: dict, *, element: dict | None = None) -> SDJWT:
    element = element or {
        "vct": "mandate.checkout.open.1",
        "constraints": [
            {"type": "checkout.allowed_merchants", "allowed": [{"website": "https://shop.example"}]}
        ],
    }
    delegate, disclosure = delegate_payload_claim(element)
    payload = {
        "iat": int(NOW.timestamp()) - 60, "exp": int(NOW.timestamp()) + 3600,
        "cnf": {"jwk": AGENT.public_jwk()}, "_sd_alg": "sha-256", "delegate_payload": delegate,
    }  # fmt: skip
    payload.update(payload_extra)
    payload = {k: v for k, v in payload.items() if v is not None}
    return SDJWT(
        jwt=await jws_sign(json_compact(payload), signer=USER, header={"typ": "dc+sd-jwt"}),
        disclosures=(disclosure,),
    )


async def test_hand_crafted_malformed_mandates() -> None:
    """Merchant checkout payload problems."""
    assert _verify_checkout(await _raw_closed({})).mode == "human_present"
    await _fails(
        "invalid_credential",
        "typ",
        (_verify_checkout(await _raw_closed({}, header={})) for _ in [0]),
    )
    await _fails(
        "invalid_credential",
        "claim 'iat'",
        (_verify_checkout(await _raw_closed({"iat": None})) for _ in [0]),
    )
    await _fails(
        "invalid_mandate",
        "expired",
        (_verify_checkout(await _raw_closed({"exp": int(NOW.timestamp())})) for _ in [0]),
    )
    await _fails(
        "invalid_credential",
        "nonce",
        (_verify_checkout(await _raw_closed({"nonce": None})) for _ in [0]),
    )
    await _fails(
        "invalid_credential",
        "_sd_alg",
        (_verify_checkout(await _raw_closed({"_sd_alg": "sha-512"})) for _ in [0]),
    )
    bad_vct = {"vct": "mandate.checkout.2", "checkout_jwt": "a", "checkout_hash": "b"}
    await _fails(
        "invalid_mandate",
        "mandate.checkout.1",
        (_verify_checkout(await _raw_closed({}, element=bad_vct)) for _ in [0]),
    )
    non_object = await jws_sign(b"[1]", signer=USER, header={"typ": "kb+sd-jwt"})
    await _fails("invalid_credential", "object", lambda: _verify_checkout(non_object + "~"))
    eddsa = LocalSigner.generate("Ed25519", kid="ed")
    eddsa_jwt = await jws_sign(b"{}", signer=eddsa, header={"typ": "kb+sd-jwt"})
    await _fails(
        "invalid_credential",
        "not allowed",
        lambda: _verify_checkout(eddsa_jwt + "~", user_jwk=eddsa.public_jwk()),
    )

    async def chain(open_part: SDJWT) -> str:
        return await close_mandate(
            closed_checkout_mandate(await _checkout_jwt()),
            signer=AGENT,
            nonce="n-1",
            open_mandate=open_part,
            issued_at=NOW,
        )

    assert _verify_checkout(await chain(await _raw_open({}))).mode == "human_not_present"
    await _fails(
        "invalid_credential",
        "claim 'exp'",
        (_verify_checkout(await chain(await _raw_open({"exp": None}))) for _ in [0]),
    )
    await _fails(
        "invalid_mandate",
        "expired",
        (
            _verify_checkout(await chain(await _raw_open({"exp": int(NOW.timestamp())})))
            for _ in [0]
        ),
    )
    await _fails(
        "invalid_mandate",
        "iat/exp",
        (
            _verify_checkout(await chain(await _raw_open({"iat": int(NOW.timestamp()) + 600})))
            for _ in [0]
        ),
    )
    await _fails(
        "invalid_credential",
        "cnf.jwk",
        (_verify_checkout(await chain(await _raw_open({"cnf": {"kid": "x"}}))) for _ in [0]),
    )
    unknown = {
        "vct": "mandate.checkout.open.1",
        "constraints": [{"type": "checkout.something_new"}],
    }
    await _fails(
        "unresolved_constraint",
        "Open mandate",
        (_verify_checkout(await chain(await _raw_open({}, element=unknown))) for _ in [0]),
    )

    async def merchant_checkout(payload: dict) -> str:
        cjwt = await jws_sign(json_compact(payload), signer=MERCHANT)
        return await close_mandate(
            closed_checkout_mandate(cjwt),
            signer=AGENT,
            nonce="n-1",
            open_mandate=await _open_checkout(),
            issued_at=NOW,
        )

    await _fails(
        "invalid_mandate",
        "line item",
        (_verify_checkout(await merchant_checkout({"line_items": ["x"]})) for _ in [0]),
    )
    await _fails(
        "invalid_mandate",
        "total",
        (
            _verify_checkout(
                await merchant_checkout({"currency": "USD", "line_items": [], "totals": {}})
            )
            for _ in [0]
        ),
    )


async def test_sdjwt_primitives() -> None:
    disclosure = make_disclosure("v", name="claim", salt="s")
    assert decode_disclosure(disclosure) == ["s", "claim", "v"]
    with pytest.raises(JOSEError, match="Malformed"):
        decode_disclosure(b64url_encode(b"nope"))
    with pytest.raises(JOSEError, match="salt"):
        decode_disclosure(b64url_encode(b"[1]"))

    delegate, element = delegate_payload_claim({"a": 1})
    payload = {"delegate_payload": delegate}
    assert resolve_delegate_payload(payload, [element]) == {"a": 1}
    with pytest.raises(JOSEError, match="Duplicate"):
        resolve_delegate_payload(payload, [element, element])
    with pytest.raises(JOSEError, match="exactly one"):
        resolve_delegate_payload({"delegate_payload": delegate * 2}, [element])
    with pytest.raises(JOSEError, match="not disclosed"):
        resolve_delegate_payload(payload, [])
    with pytest.raises(JOSEError, match="unreferenced"):
        resolve_delegate_payload(payload, [element, make_disclosure(1)])
    with pytest.raises(JOSEError, match="array element"):
        resolve_delegate_payload(
            {"delegate_payload": [{"...": disclosure_digest(disclosure)}]}, [disclosure]
        )
    with pytest.raises(ValueError, match="ECDSA"):
        await close_mandate(
            closed_checkout_mandate("a.b.c"),
            signer=LocalSigner.generate("Ed25519", kid="e"),
            nonce="n",
        )


async def _payment_flow(
    *constraints, payee: Party = SHOP, amount: int = 8000, currency: str = "USD", instrument: PaymentInstrument = CARD,
    open_extra: dict | None = None, context: PaymentContext | None = None, transaction_id: str | None = None,
    now: datetime = NOW,
):  # fmt: skip
    checkout_mandate = closed_checkout_mandate(await _checkout_jwt())
    open_payment = await issue_open_mandate(
        OpenPaymentMandate(constraints=constraints, **(open_extra or {})),
        signer=USER, agent_jwk=AGENT.public_jwk(), expires_at=now + timedelta(hours=1), issued_at=now - timedelta(minutes=1),
    )  # fmt: skip
    payment = closed_payment_mandate(
        checkout_mandate,
        payee=payee,
        amount=PaymentAmount(amount=amount, currency=currency),
        instrument=instrument,
    )
    if transaction_id is not None:
        payment = payment.model_copy(update={"transaction_id": transaction_id})
    presentation = await close_mandate(
        payment, signer=AGENT, nonce="p-1", open_mandate=open_payment, issued_at=now
    )
    return verify_payment_mandate(
        presentation,
        user_jwk=USER.public_jwk(),
        nonce="p-1",
        context=context,
        validation_only=True,
        now=now,
    )


async def test_payment_constraints() -> None:
    """Checks, in order:

    - PROTO-10: payment.reference names the open checkout mandate; a payment's own transaction_id
      is not it, and without a verified checkout it cannot be resolved.
    - Closed mandate must not change values fixed by the open mandate.
    """
    all_ok = await _payment_flow(
        AmountRangeConstraint(min=100, max=10000, currency="usd"),
        BudgetConstraint(max=20000, currency="USD"),
        AllowedPayeesConstraint(allowed=(Party(website="shop.example"),)),
        AllowedPaymentInstrumentsConstraint(allowed=(CARD,)),
        AllowedPISPsConstraint(allowed=(PISP(domain_name="pisp.example"),)),
        ExecutionDateConstraint(
            not_before=datetime(2026, 12, 1, tzinfo=UTC), not_after=NOW + timedelta(days=1)
        ),
        AgentRecurrenceConstraint(frequency="MONTHLY", max_occurrences=12),
        AgentRecurrenceConstraint(frequency="MONTHLY"),
        context=PaymentContext(
            pisp=PISP(domain_name="pisp.example"),
            prior_occurrences=3,
            last_payment=NOW - timedelta(days=32),
            budget_spent={"USD": 5000},
        ),
        open_extra={"payee": SHOP},
    )
    assert all_ok.mode == "human_not_present"
    assert all_ok.open_mandate is not None

    await _fails(
        "unresolved_constraint",
        "open checkout mandate",
        (
            await _payment_flow(
                PaymentReferenceConstraint(conditional_transaction_id="t-1"), transaction_id="t-1"
            )
            for _ in [0]
        ),
    )

    cases: list[tuple[tuple[Any, ...], dict[str, Any], str]] = [
        ((AmountRangeConstraint(max=100, currency="EUR"),), {}, "currency"),
        ((AmountRangeConstraint(max=100, currency="USD"),), {}, "amount_range"),
        ((AmountRangeConstraint(min=9000, currency="USD"),), {}, "amount_range"),
        (
            (BudgetConstraint(max=10000, currency="USD"),),
            {"context": PaymentContext(budget_spent={"USD": 2001})},
            "budget",
        ),
        ((BudgetConstraint(max=10000, currency="EUR"),), {}, "budget"),
        ((AllowedPayeesConstraint(allowed=(Party(id="m-9"),)),), {}, "payees"),
        (
            (
                AllowedPaymentInstrumentsConstraint(
                    allowed=(PaymentInstrument(id="card-9", type="card"),)
                ),
            ),
            {},
            "instruments",
        ),
        ((AllowedPISPsConstraint(allowed=(PISP(domain_name="pisp.example"),)),), {}, "pisps"),
        ((ExecutionDateConstraint(not_before=NOW + timedelta(days=1)),), {}, "execution_date"),
        ((ExecutionDateConstraint(not_after=NOW - timedelta(days=1)),), {}, "execution_date"),
        ((AgentRecurrenceConstraint(frequency="WEEKLY", max_occurrences=2),), {}, "recurrence"),
        (
            (AgentRecurrenceConstraint(frequency="WEEKLY", max_occurrences=2),),
            {"context": PaymentContext(prior_occurrences=2)},
            "recurrence",
        ),
        ((PaymentReferenceConstraint(conditional_transaction_id="t-1"),), {}, "reference"),
    ]
    for constraints, kwargs, match in cases:
        await _fails(
            "unresolved_constraint",
            match,
            (await _payment_flow(*constraints, **kwargs) for _ in [0]),
        )

    await _fails("invalid_mandate", "payee", (await _payment_flow(
        AmountRangeConstraint(max=10000, currency="USD"), open_extra={"payee": Party(id="m-9")}) for _ in [0]))  # fmt: skip


async def test_atomic_payment_history_and_replay():
    ledger = FakePaymentLedger()
    opened = await issue_open_mandate(
        OpenPaymentMandate(
            constraints=(
                BudgetConstraint(max=16000, currency="USD"),
                AgentRecurrenceConstraint(frequency="WEEKLY", max_occurrences=2),
            )
        ),
        signer=USER,
        agent_jwk=AGENT.public_jwk(),
        issued_at=NOW,
        expires_at=NOW + timedelta(days=60),
    )

    async def payment(nonce, days):
        at = NOW + timedelta(days=days)
        mandate = closed_checkout_mandate(await _checkout_jwt())
        checkout = _verify_checkout(
            await close_mandate(mandate, signer=USER, nonce="n-1", issued_at=at), now=at
        )
        closed = closed_payment_mandate(mandate, payee=SHOP, amount=checkout.total, instrument=CARD)
        token = await close_mandate(
            closed, signer=AGENT, open_mandate=opened, nonce=nonce, issued_at=at
        )
        return dict(
            presentation=token, user_jwk=USER.public_jwk(), nonce=nonce, checkout=checkout, now=at
        )

    first: dict[str, Any] = await payment("one", 0)
    with pytest.raises(MandateVerificationError, match="ledger"):
        verify_payment_mandate(**first)
    with pytest.raises(MandateVerificationError, match="checkout required"):
        unbound: dict[str, Any] = {**first, "checkout": None}
        verify_payment_mandate(**unbound, ledger=ledger)
    with pytest.raises(MandateVerificationError, match="instrument"):
        verify_payment_mandate(**first, ledger=ledger, expected_instrument=("other", "card"))
    assert verify_payment_mandate(**first, ledger=ledger).reserved
    with pytest.raises(MandateVerificationError, match="replay"):
        verify_payment_mandate(**first, ledger=ledger)
    with pytest.raises(MandateVerificationError, match="frequency"):
        verify_payment_mandate(**await payment("two", 6), ledger=ledger)
    assert verify_payment_mandate(**await payment("two", 7), ledger=ledger).reserved
    with pytest.raises(MandateVerificationError, match="budget"):
        verify_payment_mandate(**await payment("three", 14), ledger=ledger)


async def test_strict_ap2_inputs_and_quantities():
    with pytest.raises(ValueError, match="Inverted"):
        AmountRangeConstraint(min=2, max=1, currency="USD")
    with pytest.raises(ValueError, match="Inverted"):
        ExecutionDateConstraint(not_before=NOW, not_after=NOW - timedelta(days=1))
    with pytest.raises(ValueError, match="Fixed"):
        OpenPaymentMandate(
            constraints=(BudgetConstraint(currency="USD", max=99),),
            payment_amount=PaymentAmount(currency="USD", amount=100),
        )
    with pytest.raises(ValueError):
        PaymentAmount(currency="ZZZ", amount=100)
    with pytest.raises(ValueError, match="public ECDSA"):
        await issue_open_mandate(
            OpenPaymentMandate(constraints=(BudgetConstraint(currency="USD", max=99),)),
            signer=USER,
            agent_jwk={**AGENT.public_jwk(), "d": "private"},
            expires_at=NOW,
        )
    with pytest.raises(ValueError, match="Timezone"):
        await close_mandate(
            closed_checkout_mandate(await _checkout_jwt()),
            signer=USER,
            nonce="n",
            issued_at=NOW.replace(tzinfo=None),
        )
    with pytest.raises(ValueError, match="Timezone"):
        _verify_checkout(await _raw_closed({}), now=NOW.replace(tzinfo=None))
    with pytest.raises(MandateVerificationError, match="nonce"):
        _verify_checkout(await _raw_closed({"nonce": "არასწორი"}))
    with pytest.raises(MandateVerificationError):
        _verify_checkout("a~ღ~")
    with pytest.raises(ValueError, match="id or a website"):
        Party(name="Shop")
    assert not Party(website="https://bad:port").matches(SHOP)
    opened = await _open_checkout(
        LineItemsConstraint(
            items=(
                LineItemRequirement(
                    id="li", acceptable_items=(AcceptableItem(id="sku-10"),), quantity=2
                ),
            )
        )
    )
    underfilled = await close_mandate(
        closed_checkout_mandate(await _checkout_jwt()),
        signer=AGENT,
        open_mandate=opened,
        nonce="n-1",
        issued_at=NOW,
    )
    with pytest.raises(MandateVerificationError, match="line items"):
        _verify_checkout(underfilled)
    invalid_header = SDJWT(jwt=await jws_sign(b"{}", signer=USER, header={"typ": "JWT"}))
    with pytest.raises(MandateVerificationError, match="Open mandate: Unexpected JWS typ"):
        _verify_checkout(serialize_chain((invalid_header, parse_chain(await _raw_closed({}))[0])))
    token = await issue_receipt(
        await _raw_closed({}), issuer="shop", signer=MERCHANT, issued_at=NOW
    )
    with pytest.raises(MandateVerificationError, match="issuer"):
        verify_receipt(token, issuer="other", verifier_jwk=MERCHANT.public_jwk(), now=NOW)
    with pytest.raises(MandateVerificationError, match="Receipt"):
        verify_receipt(
            await jws_sign(b"{}", signer=MERCHANT, header={"typ": "JWT"}),
            issuer="shop",
            verifier_jwk=MERCHANT.public_jwk(),
        )


async def test_line_items_matching_backtracking_and_capacity() -> None:
    """Checks, in order:

    - Requires augmenting path via reverse edge: greedy assignment of sku-a -> req-1 blocks sku-b.
    - Equal total quantities (2 == 2), but sku-b cannot satisfy req-2.
    """
    open_mandate = await _open_checkout(
        LineItemsConstraint(
            items=(
                LineItemRequirement(
                    id="req-1",
                    acceptable_items=(AcceptableItem(id="sku-a"), AcceptableItem(id="sku-b")),
                    quantity=1,
                ),
                LineItemRequirement(
                    id="req-2",
                    acceptable_items=(AcceptableItem(id="sku-a"),),
                    quantity=1,
                ),
            )
        )
    )
    valid = await close_mandate(
        closed_checkout_mandate(
            await _checkout_jwt(items=[("sku-a", 1, 1000), ("sku-b", 1, 1000)])
        ),
        signer=AGENT,
        nonce="n-1",
        open_mandate=open_mandate,
        issued_at=NOW,
    )
    assert _verify_checkout(valid).mode == "human_not_present"

    unmatchable = await close_mandate(
        closed_checkout_mandate(await _checkout_jwt(items=[("sku-b", 2, 1000)])),
        signer=AGENT,
        nonce="n-1",
        open_mandate=open_mandate,
        issued_at=NOW,
    )
    await _fails("unresolved_constraint", "line items", lambda: _verify_checkout(unmatchable))


async def test_payment_recurrence_calendar_edges() -> None:
    """Checks, in order:

    - DAILY: +1 day allowed, +23h rejected.
    - MONTHLY: Jan 31 -> Feb 28 (non-leap) and Dec 15 -> Jan 15 (year rollover).
    - YEARLY: Feb 29 (leap year) -> Feb 28 next year.
    """
    day_start = datetime(2026, 5, 1, 12, 0, tzinfo=UTC)
    assert (
        await _payment_flow(
            AgentRecurrenceConstraint(frequency="DAILY"),
            context=PaymentContext(prior_occurrences=1, last_payment=day_start),
            now=day_start + timedelta(days=1),
        )
    ).mode == "human_not_present"
    await _fails(
        "unresolved_constraint",
        "frequency",
        (
            await _payment_flow(
                AgentRecurrenceConstraint(frequency="DAILY"),
                context=PaymentContext(prior_occurrences=1, last_payment=day_start),
                now=day_start + timedelta(hours=23),
            )
            for _ in [0]
        ),
    )

    jan31 = datetime(2026, 1, 31, 12, 0, tzinfo=UTC)
    assert (
        await _payment_flow(
            AgentRecurrenceConstraint(frequency="MONTHLY"),
            context=PaymentContext(prior_occurrences=1, last_payment=jan31),
            now=datetime(2026, 2, 28, 12, 0, tzinfo=UTC),
        )
    ).mode == "human_not_present"
    await _fails(
        "unresolved_constraint",
        "frequency",
        (
            await _payment_flow(
                AgentRecurrenceConstraint(frequency="MONTHLY"),
                context=PaymentContext(prior_occurrences=1, last_payment=jan31),
                now=datetime(2026, 2, 27, 12, 0, tzinfo=UTC),
            )
            for _ in [0]
        ),
    )
    dec15 = datetime(2026, 12, 15, 12, 0, tzinfo=UTC)
    assert (
        await _payment_flow(
            AgentRecurrenceConstraint(frequency="MONTHLY"),
            context=PaymentContext(prior_occurrences=1, last_payment=dec15),
            now=datetime(2027, 1, 15, 12, 0, tzinfo=UTC),
        )
    ).mode == "human_not_present"

    leap_day = datetime(2024, 2, 29, 12, 0, tzinfo=UTC)
    assert (
        await _payment_flow(
            AgentRecurrenceConstraint(frequency="YEARLY"),
            context=PaymentContext(prior_occurrences=1, last_payment=leap_day),
            now=datetime(2025, 2, 28, 12, 0, tzinfo=UTC),
        )
    ).mode == "human_not_present"
    await _fails(
        "unresolved_constraint",
        "frequency",
        (
            await _payment_flow(
                AgentRecurrenceConstraint(frequency="YEARLY"),
                context=PaymentContext(prior_occurrences=1, last_payment=leap_day),
                now=datetime(2025, 2, 27, 12, 0, tzinfo=UTC),
            )
            for _ in [0]
        ),
    )


@pytest.mark.parametrize("value", [True, 1.0, "1"])
def test_ap2_limits_require_integers(value):
    for model, data in [
        (AmountRangeConstraint, {"min": value, "currency": "USD"}),
        (AmountRangeConstraint, {"max": value, "currency": "USD"}),
        (BudgetConstraint, {"max": value, "currency": "USD"}),
        (AgentRecurrenceConstraint, {"frequency": "DAILY", "max_occurrences": value}),
        (LineItemRequirement, {"id": "l", "acceptable_items": [{"id": "s"}], "quantity": value}),
    ]:
        with pytest.raises(ValueError):
            model.model_validate(data)


async def test_signed_expiration_is_enforced_inside_freshness_window():
    token = await issue_receipt(
        await _raw_closed({}),
        issuer="shop",
        signer=MERCHANT,
        issued_at=NOW,
        expires_at=NOW + timedelta(seconds=10),
    )
    key = MERCHANT.public_jwk()
    assert verify_receipt(token, issuer="shop", verifier_jwk=key, now=NOW).result == "success"
    with pytest.raises(MandateVerificationError, match="timestamp"):
        verify_receipt(token, issuer="shop", verifier_jwk=key, now=NOW + timedelta(seconds=10))

    future = int(NOW.timestamp()) + 30
    with pytest.raises(MandateVerificationError, match="iat/exp"):
        _verify_checkout(await _raw_closed({"iat": future, "exp": future}))


async def test_delegation_requires_a_public_key():
    opened = await _raw_open({"cnf": {"jwk": {**AGENT.public_jwk(), "d": "private"}}})
    presentation = await close_mandate(
        closed_checkout_mandate(await _checkout_jwt()),
        signer=AGENT,
        open_mandate=opened,
        nonce="n-1",
        issued_at=NOW,
    )
    with pytest.raises(MandateVerificationError, match="public"):
        _verify_checkout(presentation)


@pytest.mark.parametrize("change", [{"expires_at": NOW.isoformat()}, {"status": "canceled"}])
async def test_signed_checkout_must_still_be_payable(change):
    snapshot = json.loads(b64url_decode((await _checkout_jwt()).split(".")[1]))
    jwt = await jws_sign(json_compact(snapshot | change), signer=MERCHANT)
    presentation = await close_mandate(
        closed_checkout_mandate(jwt), signer=USER, nonce="n-1", issued_at=NOW
    )
    with pytest.raises(MandateVerificationError, match="not ready or has expired"):
        _verify_checkout(presentation)
