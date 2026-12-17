"""Phase 2: AP2 5-role facade, PROTO-10 cross-mandate binding, SD-JWT hardening (SEC-15),
explicit `typ` / mode / audience pinning (SEC-19, SEC-22), and merchant Checkout Receipts."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from ucp.core import RequestContext, UCPError
from ucp.jose import (
    JOSEError,
    LocalSigner,
    b64url_decode,
    jcs,
    json_compact,
    json_strict,
    jws_sign,
    published_jwks,
)
from ucp.testing import fake_payment

from ap2 import (
    SDJWT,
    AllowedMerchantsConstraint,
    AmountRangeConstraint,
    BudgetConstraint,
    ClosedPaymentMandate,
    MandateVerificationError,
    OpenPaymentMandate,
    Party,
    PaymentAmount,
    PaymentInstrument,
    PaymentReferenceConstraint,
    close_checkout_mandate,
    close_mandate,
    close_payment_mandate,
    closed_checkout_mandate,
    closed_payment_mandate,
    issue_open_mandate,
    issue_open_mandates,
    mandate_reference,
    minimize_presentation,
    parse_chain,
    serialize_chain,
    verify_checkout_mandate,
    verify_payment_mandate,
    verify_payment_receipt,
)
from ap2.issuer import issue_payment_receipt
from ap2.sdjwt import (
    MAX_DISCLOSURES,
    MAX_PRESENTATION_BYTES,
    delegate_payload_claim,
    disclosure_digest,
    make_disclosure,
    resolve_delegate_payload,
)
from ap2.testing import DEMO_MERCHANT, FakePaymentLedger, create_fake_ap2_shop
from ap2.ucp import (
    AP2ClientExtension,
    AP2Extension,
    CheckoutMandateRejected,
    build_ap2_mandates,
    mandate_fields,
    verify_checkout_receipt,
    verify_merchant_authorization,
)

NOW = datetime(2026, 12, 12, 12, 0, tzinfo=UTC)
USER = LocalSigner.generate(kid="user")
AGENT = LocalSigner.generate(kid="agent")
MERCHANT = LocalSigner.generate(kid="merchant")
SHOP = Party(id="m-1", website="https://shop.example")
CARD = PaymentInstrument(id="card-1", type="card")
CHECKOUT = {
    "id": "chk-1",
    "ucp": {"version": "2026-08-25", "payment_handlers": {}},
    "links": [],
    "status": "ready_for_complete",
    "currency": "USD",
    "line_items": [
        {
            "id": "li-1",
            "item": {"id": "sku-1", "title": "Sku", "price": 500},
            "quantity": 1,
            "totals": [{"type": "total", "amount": 500}],
        }
    ],
    "totals": [{"type": "total", "amount": 500}],
}


async def _checkout_jwt(typ: str | None = "JWT") -> str:
    return await jws_sign(jcs(CHECKOUT), signer=MERCHANT, header={"typ": typ} if typ else None)


def _verify(presentation: str, **kw: Any):
    args: dict[str, Any] = {
        "user_jwk": USER.public_jwk(),
        "merchant_jwk": MERCHANT.public_jwk(),
        "merchant": SHOP,
        "nonce": "n-1",
        "now": NOW,
    }
    return verify_checkout_mandate(presentation, **(args | kw))


async def test_five_role_delegated_flow_binds_payment_to_open_checkout() -> None:
    """Checks, in order:

    - Trusted Surface: one call issues both open mandates, the payment bound to the checkout.
    - Shopping Agent closes both; Merchant verifies the checkout mandate.
    - Credential Provider verifies and reserves; issues a Payment Receipt.
    - Merchant Payment Processor checks that receipt.
    - The same payment delegation cannot settle a checkout closed under another delegation.
    """
    bundle = await issue_open_mandates(
        user_signer=USER,
        agent_jwk=AGENT.public_jwk(),
        checkout_constraints=[AllowedMerchantsConstraint(allowed=(SHOP,))],
        payment_constraints=[AmountRangeConstraint(max=1000, currency="USD")],
        issued_at=NOW - timedelta(minutes=1),
    )
    assert bundle.checkout and bundle.payment and bundle.checkout_reference
    open_payment = parse_chain(bundle.payment.serialize())[0]
    assert open_payment == bundle.payment

    jwt = await _checkout_jwt()
    chk = await close_checkout_mandate(
        jwt, signer=AGENT, nonce="n-1", open_mandate=bundle.checkout, issued_at=NOW
    )
    verified = _verify(chk, mode="human_not_present")
    assert verified.raw_evidence == chk and verified.open_reference == bundle.checkout_reference

    pay = await close_payment_mandate(
        verified.mandate,
        signer=AGENT,
        nonce="p-1",
        payee=SHOP,
        amount=PaymentAmount(amount=500, currency="USD"),
        instrument=CARD,
        open_mandate=bundle.payment,
        issued_at=NOW,
    )
    paid = verify_payment_mandate(
        pay,
        user_jwk=USER.public_jwk(),
        nonce="p-1",
        checkout=verified,
        ledger=FakePaymentLedger(),
        now=NOW,
        mode="human_not_present",
    )
    assert paid.reserved and paid.raw_evidence == pay
    receipt = await issue_payment_receipt(
        pay, issuer="https://cp.example", signer=MERCHANT, payment_id="pay-1", issued_at=NOW
    )
    checked = verify_payment_receipt(
        receipt,
        credential_provider="https://cp.example",
        verifier_jwk=MERCHANT.public_jwk(),
        presentation=pay,
        now=NOW,
    )
    assert checked.result == "success" and checked.model_extra == {"payment_id": "pay-1"}

    other = await issue_open_mandates(
        user_signer=USER,
        agent_jwk=AGENT.public_jwk(),
        checkout_constraints=[AllowedMerchantsConstraint(allowed=(SHOP,))],
        issued_at=NOW - timedelta(minutes=1),
    )
    assert other.payment is None
    foreign = _verify(
        await close_checkout_mandate(
            jwt, signer=AGENT, nonce="n-1", open_mandate=other.checkout, issued_at=NOW
        )
    )
    with pytest.raises(MandateVerificationError, match="open checkout mandate"):
        verify_payment_mandate(
            await close_payment_mandate(
                foreign.mandate,
                signer=AGENT,
                nonce="p-2",
                payee=SHOP,
                amount=PaymentAmount(amount=500, currency="USD"),
                instrument=CARD,
                open_mandate=bundle.payment,
                issued_at=NOW,
            ),
            user_jwk=USER.public_jwk(),
            nonce="p-2",
            checkout=foreign,
            ledger=FakePaymentLedger(),
            now=NOW,
        )


async def test_issue_open_mandates_options() -> None:
    """The pre-fixed payee."""
    unbound = await issue_open_mandates(
        user_signer=USER,
        agent_jwk=AGENT.public_jwk(),
        checkout_constraints=[AllowedMerchantsConstraint(allowed=(SHOP,))],
        payment_constraints=[AmountRangeConstraint(max=1000, currency="USD")],
        bind_payment_to_checkout=False,
        payee=SHOP,
    )
    assert unbound.payment is not None
    payload = json_strict(b64url_decode(parse_chain(unbound.payment.serialize())[0].disclosures[0]))
    assert unbound.payment and "payment.reference" not in str(payload)
    assert "m-1" in str(payload)
    with pytest.raises(ValueError, match="ttl"):
        await issue_open_mandates(user_signer=USER, agent_jwk=AGENT.public_jwk(), ttl=timedelta(0))
    with pytest.raises(ValueError, match="Fixed payment"):
        await issue_open_mandates(user_signer=USER, agent_jwk=AGENT.public_jwk(), payee=SHOP)
    assert (await issue_open_mandates(user_signer=USER, agent_jwk=AGENT.public_jwk())) == type(
        unbound
    )(None, None)
    assert type(unbound)(None, None).checkout_reference is None


async def test_declared_mode_audiences_and_checkout_jwt_typ() -> None:
    """Checkout_jwt may carry typ JWT or none, never another token kind's typ."""
    jwt = await _checkout_jwt()
    present = await close_checkout_mandate(jwt, signer=USER, nonce="n-1", issued_at=NOW)
    assert _verify(present, mode="human_present").mode == "human_present"
    with pytest.raises(MandateVerificationError, match="Expected a human_not_present"):
        _verify(present, mode="human_not_present")

    origin_bound = await close_checkout_mandate(
        jwt, signer=USER, nonce="n-1", audience="https://shop.example", issued_at=NOW
    )
    with pytest.raises(MandateVerificationError, match="audience"):
        _verify(origin_bound)
    assert _verify(origin_bound, audience={"merchant", "https://shop.example"})

    assert _verify(
        await close_checkout_mandate(
            await _checkout_jwt(None), signer=USER, nonce="n-1", issued_at=NOW
        )
    )
    for typ in ("ap2-receipt+jwt", "kb+sd-jwt"):
        confused = await close_checkout_mandate(
            await _checkout_jwt(typ), signer=USER, nonce="n-1", issued_at=NOW
        )
        with pytest.raises(MandateVerificationError, match="Unexpected JWS typ"):
            _verify(confused)


async def test_offline_budget_defaults_to_zero_spend() -> None:
    open_pay = await issue_open_mandate(
        OpenPaymentMandate(constraints=(BudgetConstraint(max=600, currency="USD"),)),
        signer=USER,
        agent_jwk=AGENT.public_jwk(),
        expires_at=NOW + timedelta(hours=1),
        issued_at=NOW,
    )
    payment = closed_payment_mandate(
        closed_checkout_mandate(await _checkout_jwt()),
        payee=SHOP,
        amount=PaymentAmount(amount=500, currency="USD"),
        instrument=CARD,
    )
    pres = await close_mandate(
        payment, signer=AGENT, nonce="p-1", open_mandate=open_pay, issued_at=NOW
    )
    ok = verify_payment_mandate(
        pres, user_jwk=USER.public_jwk(), nonce="p-1", validation_only=True, now=NOW
    )
    assert not ok.reserved


def _sd_payload(mandate: dict[str, Any], *extra: str) -> tuple[dict[str, Any], list[str]]:
    claim, disclosure = delegate_payload_claim(mandate)
    return {"_sd_alg": "sha-256", "delegate_payload": claim}, [disclosure, *extra]


def test_sd_jwt_caps_shadowing_and_withheld_claims() -> None:
    """Checks, in order:

    - A disclosure may never introduce a registered claim such as `iss` or `cnf`.
    - Open mandates fail closed on any withheld digest; closed mandates may be minimized.
    """
    with pytest.raises(JOSEError, match="too large"):
        parse_chain("a" * MAX_PRESENTATION_BYTES + "~")
    many = "~".join(["a.b.c", *["d"] * (MAX_DISCLOSURES + 1)]) + "~"
    with pytest.raises(JOSEError, match="too many"):
        parse_chain(many)
    with pytest.raises(JOSEError, match="too many"):
        resolve_delegate_payload({}, ["d"] * (MAX_DISCLOSURES + 1))

    for name in ("iss", "cnf", "vct"):
        shadow = make_disclosure("x", name=name)
        payload, disclosures = _sd_payload({"_sd": [disclosure_digest(shadow)]}, shadow)
        with pytest.raises(JOSEError, match="reserved"):
            resolve_delegate_payload(payload, disclosures)

    hidden = {"constraints": [{"...": disclosure_digest(make_disclosure({"type": "x"}))}]}
    payload, disclosures = _sd_payload(hidden)
    with pytest.raises(JOSEError, match="withholds"):
        resolve_delegate_payload(payload, disclosures)
    assert resolve_delegate_payload(payload, disclosures, allow_undisclosed=True) == {
        "constraints": []
    }
    hidden_claim = {"_sd": [disclosure_digest(make_disclosure(1, name="payee"))]}
    payload, disclosures = _sd_payload(hidden_claim)
    with pytest.raises(JOSEError, match="withholds"):
        resolve_delegate_payload(payload, disclosures)


async def test_minimize_presentation_drops_named_claims_and_their_children() -> None:
    nested = make_disclosure("secret", name="score")
    risk = make_disclosure({"_sd": [disclosure_digest(nested)]}, name="risk_data")
    mandate = closed_payment_mandate(
        closed_checkout_mandate(await _checkout_jwt()),
        payee=SHOP,
        amount=PaymentAmount(amount=500, currency="USD"),
        instrument=CARD,
    ).model_dump(mode="json", exclude_none=True)
    claim, delegate = delegate_payload_claim({**mandate, "_sd": [disclosure_digest(risk)]})
    body = json_compact(
        {"iat": int(NOW.timestamp()), "aud": "credential-provider", "nonce": "p-1",
         "_sd_alg": "sha-256", "delegate_payload": claim}
    )  # fmt: skip
    jwt = await jws_sign(body, signer=USER, header={"typ": "kb+sd-jwt"})
    full = SDJWT(jwt=jwt, disclosures=(delegate, risk, nested))

    minimized = minimize_presentation(full.serialize(), withhold={"risk_data"})
    assert minimized.disclosures == (delegate,)
    verified = verify_payment_mandate(
        minimized.serialize(),
        user_jwk=USER.public_jwk(),
        nonce="p-1",
        validation_only=True,
        now=NOW,
    )
    assert isinstance(verified.mandate, ClosedPaymentMandate) and verified.mandate.risk_data is None
    full_check = verify_payment_mandate(
        full.serialize(), user_jwk=USER.public_jwk(), nonce="p-1", validation_only=True, now=NOW
    )
    assert full_check.mandate.risk_data == {"score": "secret"}
    assert minimize_presentation(full, withhold=()) == full
    with pytest.raises(ValueError, match="reserved"):
        minimize_presentation(full, withhold={"iss"})
    with pytest.raises(JOSEError, match="Malformed"):
        minimize_presentation(SDJWT(jwt="nodots"), withhold={"x"})
    assert serialize_chain([minimized]) == minimized.serialize()


class Buyer:
    def __init__(self) -> None:
        self.key = LocalSigner.generate(kid="buyer")

    async def resolve(self, checkout_id: str, ctx: RequestContext) -> dict[str, Any]:
        del checkout_id, ctx
        return self.key.public_jwk()


CREATE = {"checkout": {"line_items": [{"item": {"id": "sku-sneakers-42"}, "quantity": 1}]}}
CTX = RequestContext("https://agent.example")


async def test_merchant_returns_checkout_receipts_on_accept_and_reject() -> None:
    """Checks, in order:

    - Rejection: a mandate for another nonce is answered with an error receipt.
    - Garbage that is not a presentation gets no receipt (nothing to reference).
    - Acceptance: the completed checkout carries a success receipt bound to the order.
    - The agent extension accepts the receipt-bearing completion.
    """
    buyer = Buyer()
    shop = create_fake_ap2_shop(user_keys=buyer)
    assert shop.keys
    keys = published_jwks(shop.keys)
    created = await shop.handle_operation("create_checkout", CREATE, CTX)
    signed = verify_merchant_authorization(created, signing_keys=keys)

    stale = await close_mandate(closed_checkout_mandate(signed), signer=buyer.key, nonce="wrong")
    with pytest.raises(CheckoutMandateRejected) as rejected:
        await shop.handle_operation(
            "complete_checkout",
            {
                "id": created["id"],
                "checkout": {**mandate_fields(stale), "payment": fake_payment()},
            },
            CTX,
        )
    error_receipt = verify_checkout_receipt(
        rejected.value.details["ap2"]["checkout_receipt"], signing_keys=keys
    )
    assert error_receipt.result == "error" and error_receipt.error == "invalid_credential"
    assert error_receipt.iss == "https://shop.example"

    with pytest.raises(CheckoutMandateRejected) as garbage:
        await shop.handle_operation(
            "complete_checkout",
            {
                "id": created["id"],
                "checkout": {**mandate_fields("x"), "payment": fake_payment()},
            },
            CTX,
        )
    assert garbage.value.details == {}

    checkout_mandate, payment = await build_ap2_mandates(
        created,
        signing_keys=keys,
        signer=buyer.key,
        payee=DEMO_MERCHANT,
        instrument=PaymentInstrument(id="card-1", type="card"),
        handler_id="ap2",
    )
    done = await shop.handle_operation(
        "complete_checkout",
        {"id": created["id"], "checkout": {**mandate_fields(checkout_mandate), "payment": payment}},
        CTX,
    )
    assert done["status"] == "completed"
    receipt = verify_checkout_receipt(done["ap2"]["checkout_receipt"], signing_keys=keys)
    assert receipt.result == "success"
    assert receipt.model_extra == {"order_id": done["order"]["id"]}
    assert receipt.reference == mandate_reference(checkout_mandate)
    AP2ClientExtension().verify_response("complete_checkout", done, keys)


async def test_payment_failures_carry_no_checkout_receipt() -> None:
    buyer = Buyer()
    shop = create_fake_ap2_shop(user_keys=buyer)
    assert shop.keys
    created = await shop.handle_operation("create_checkout", CREATE, CTX)
    signed = verify_merchant_authorization(created, signing_keys=published_jwks(shop.keys))
    good = await close_mandate(
        closed_checkout_mandate(signed), signer=buyer.key, nonce=created["ap2"]["nonce"]
    )
    with pytest.raises(UCPError) as declined:
        await shop.handle_operation(
            "complete_checkout",
            {
                "id": created["id"],
                "checkout": {
                    **mandate_fields(good),
                    "payment": {
                        "instruments": [
                            {
                                "id": "i",
                                "handler_id": "h",
                                "type": "card",
                                "credential": {"type": "PAYMENT_GATEWAY", "token": "t"},
                            }
                        ]
                    },
                },
            },
            CTX,
        )
    assert not isinstance(declined.value, CheckoutMandateRejected)
    assert declined.value.http_status == 402 and declined.value.details == {}


def test_extension_identity_and_ecdsa_requirement() -> None:
    ext = AP2Extension(merchant=DEMO_MERCHANT, user_keys=Buyer())
    assert ext.audiences == frozenset({"merchant", "https://shop.example"})
    assert ext.receipt_issuer == "https://shop.example"
    bare = AP2Extension(merchant=Party(id="m-9"), user_keys=Buyer())
    assert bare.audiences == frozenset({"merchant"}) and bare.receipt_issuer == "m-9"
    with pytest.raises(ValueError, match="ECDSA"):
        ext.validate(LocalSigner.generate("Ed25519", kid="ed"))
    with pytest.raises(ValueError, match="ECDSA"):
        create_fake_ap2_shop(user_keys=Buyer()).__class__(
            keys=LocalSigner.generate("Ed25519", kid="ed"), extensions=[ext]
        )


async def test_agent_rejects_tampered_checkout_receipts() -> None:
    other = LocalSigner.generate(kid="merchant")
    token = await jws_sign(b"{}", signer=other, header={"typ": "ap2-receipt+jwt"})
    with pytest.raises(UCPError, match="checkout_receipt"):
        verify_checkout_receipt(token, signing_keys=[MERCHANT.public_jwk()])
    with pytest.raises(UCPError) as missing:
        verify_checkout_receipt(token, signing_keys=[])
    assert missing.value.reason == "key_not_found"
    assert PaymentReferenceConstraint(conditional_transaction_id="x").type == "payment.reference"
