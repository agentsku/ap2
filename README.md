# ap2

[![CI](https://github.com/agentsku/ap2/actions/workflows/ci.yml/badge.svg)](https://github.com/agentsku/ap2/actions/workflows/ci.yml)
[![Python 3.15+](https://img.shields.io/badge/python-3.15%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![AP2 v0.2](https://img.shields.io/badge/AP2-v0.2-black.svg)](https://github.com/google-agentic-commerce/AP2)
[![UCP 2026-08-25](https://img.shields.io/badge/UCP-2026--08--25-black.svg)](https://github.com/Universal-Commerce-Protocol/ucp)

**Agent Payments Protocol (`AP2 v0.2`) for Python — and the UCP `dev.ucp.common.payment.ap2_mandate` extension.**

SD-JWT open/closed Checkout & Payment Mandates, constraint verification, receipts, and an
`AP2Extension` that plugs into a [`ucp`](https://github.com/agentsku/ucp) merchant server and agent client.
`ap2` builds on `ucp` (JOSE, Money, protocol models); `ucp` never depends on `ap2`.

---

## Installation

Requires **Python 3.15+**.

```bash
uv add "agentsku-ap2[http]"   # imported as `ap2`; pulls in agentsku-ucp
```

Run the in-process demo (UCP shop with AP2 + AP2-capable agent):

```bash
uv run python examples/ap2_checkout/main.py
```

---

## Quick Start

### Merchant: register `AP2Extension`

```python
from ucp.server import MerchantServer
from ap2 import Party
from ap2.ucp import AP2Extension

server = MerchantServer(
    checkout=checkout_port,
    payment=ap2_payment_port,  # implements ap2.ucp.AP2PaymentPort.authorize_ap2
    signer=merchant_signer,  # ECDSA: signs ap2.merchant_authorization
    extensions=[
        AP2Extension(
            merchant=Party(id="shop-1", website="https://shop.example"),
            user_keys=buyer_key_resolver,
            policy="required",  # or "optional": lock only callers that negotiate AP2
        )
    ],
)
```

Every locked checkout carries a signed `ap2.merchant_authorization` and a fresh `nonce`; completion
is impossible without a verified Checkout Mandate, and the lock survives restarts. Every verdict on
a mandate is answered with a signed Checkout Receipt (`typ: ap2-receipt+jwt`): under
`ap2.checkout_receipt` in the completed checkout, or in the error body's `ap2` block on rejection.

### Agent: register `AP2ClientExtension` and pay in one call

```python
from ucp.client import UCPClient
from ap2 import (
    AllowedMerchantsConstraint,
    AmountRangeConstraint,
    PaymentInstrument,
    issue_open_mandates,
)
from ap2.ucp import AP2ClientExtension

# Trusted Surface (the user's device) delegates to the agent's mandate key.
open_mandates = await issue_open_mandates(
    user_signer=user_passkey,
    agent_jwk=agent_mandate_key.public_jwk(),
    checkout_constraints=[AllowedMerchantsConstraint(allowed=(merchant_party,))],
    payment_constraints=[AmountRangeConstraint(max=50_00, currency="USD")],
)

async with UCPClient(
    agent_profile_url="https://agent.example/.well-known/ucp",
    signer=agent_request_key,  # RFC 9421 request signing
    extensions=[AP2ClientExtension(signer=agent_mandate_key)],  # verifies + signs mandates
) as client:
    shop = await client.connect("https://shop.example")
    checkout = (
        await shop.create_checkout(line_items=[{"item": {"id": "sku"}, "quantity": 1}])
    ).data
    done = await shop.pay(
        checkout,
        payee=merchant_party,
        instrument=PaymentInstrument(id="card-1", type="card"),
        handler_id="ap2",
        open_mandates=open_mandates,  # omit, and pass signer=..., when the human is present
    )
```

`pay()` enforces sequential presentation (SEC-24): an open mandate is never presented for a
second checkout offer while a presentation is unresolved. Completion or any 4xx outcome (a
rejection receipt, a decline) releases it; ambiguous failures (5xx, timeouts) keep it until
`AP2ClientExtension.release()`. `complete_ap2_checkout()` remains as the lower-level helper.

---

## Modules

| Module | Key Exports | Purpose |
|---|---|---|
| `ap2` | `issue_open_mandate`, `close_mandate`, `closed_checkout_mandate`, `closed_payment_mandate`, `verify_checkout_mandate`, `verify_payment_mandate`, `issue_receipt`, `verify_receipt`, `minimize_presentation`, constraints | AP2 `v0.2` SD-JWT mandates, constraint checks, receipts, ledger |
| `ap2.roles` | `issue_open_mandates` (Trusted Surface), `close_checkout_mandate` / `close_payment_mandate` (Shopping Agent), `verify_checkout_mandate` + `issue_checkout_receipt` (Merchant), `verify_payment_mandate` + `issue_payment_receipt` (Credential Provider), `verify_payment_receipt` (Payment Processor) | The same engine grouped by the five AP2 roles |
| `ap2.ucp` | `AP2Extension`, `AP2PaymentPort`, `CheckoutMandateRejected`, `AP2ClientExtension` (a `PaymentExtension` for `MerchantSession.pay()`), `complete_ap2_checkout`, `build_ap2_mandates`, `sign/verify_merchant_authorization`, `verify_checkout_receipt`, `AP2_EXTENSION` | UCP binding of AP2 (merchant + agent) |
| `ap2.testing` | `FakeAP2PaymentPort`, `create_fake_ap2_shop`, `DEMO_MERCHANT` | Test doubles layered on `ucp.testing` |
| `ap2.schemas` | `build_json_schemas`, `export_schemas` | JSON Schema (Draft 2020-12) export of AP2 contract models |

---

## Delegated Mandate Flow

```mermaid
sequenceDiagram
    participant User
    participant Agent
    participant Shop as Shop (ucp + AP2Extension)
    participant Provider as Payment Provider

    User->>Agent: issue_open_mandate(constraints, cnf.jwk=agent) [dc+sd-jwt]
    Agent->>Shop: create_checkout(line_items)
    Shop-->>Agent: checkout + ap2.merchant_authorization (detached ECDSA JWS over JCS)
    Agent->>Agent: AP2ClientExtension verifies → checkout_jwt
    Agent->>Agent: close_mandate(checkout_hash) [kb+sd-jwt + sd_hash]
    Agent->>Shop: complete_checkout(ap2.checkout_mandate, payment)
    Shop->>Shop: AP2Extension.prepare → verify_checkout_mandate (before any state change)
    Shop->>Provider: AP2PaymentPort.authorize_ap2(verified, payment_mandate)
    Provider->>Provider: verify_payment_mandate(transaction_id == checkout_hash)
    Provider-->>Shop: authorized
    Shop-->>Agent: completed checkout + ap2.checkout_receipt [ap2-receipt+jwt]
```

### AP2 v0.2 highlights

- **SD-JWT Mandates:** `mandate.checkout[.open].1` / `mandate.payment[.open].1` in a selectively
  disclosed `delegate_payload` (`ES256`/`ES384`/`ES512` only).
- **Human Present & Not Present:** the user signs the closed mandate directly, or signs an open
  mandate with constraints and `cnf.jwk`, which the agent closes via `kb+sd-jwt` (`open~d~~closed~d~`).
- **Strict Verification:** signatures, `aud`, `nonce`, freshness, `exp`, time narrowing,
  `checkout_hash`, merchant `checkout_jwt`, unchanged open claims, every constraint (unknown types
  fail closed), and payment-to-checkout binding (transaction ID, amount, payee).

---

## Local Development

`ap2` resolves `ucp` from a sibling checkout (`[tool.uv.sources] agentsku-ucp = { path = "../ucp" }`):

```bash
git clone https://github.com/agentsku/ucp ../ucp
uv sync --all-extras
uv run ruff check .
uv run ruff format --check .
uv run deptry src
uv run ty check
uv run pytest
```

See [`AGENTS.md`](AGENTS.md) for architecture and design guidelines.

## License

MIT. See [`LICENSE`](LICENSE).
