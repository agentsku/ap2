# AGENTS.md — Design & Architecture Guidelines

Guidelines for agents working on `ap2` (Python 3.15+, AP2 `v0.2`, UCP `2026-08-25` binding).
`ap2` is an extension of [`ucp`](https://github.com/agentsku/ucp): it depends on `ucp`, and `ucp` never depends on `ap2`.

## 1. Layering & Dependency Rule

- Protocol core — `sdjwt.py`, `mandates.py`, `issuer.py`, `verifier.py` — may import only `ucp.core`, `ucp.jose`, and `ucp.protocol` (pure, I/O-free modules). It **must not** import `ucp.server`, `ucp.client`, `ucp.transports`, or HTTP clients.
- `ap2.ucp` is the **only** binding to the UCP runtime: `server.py` (`AP2Extension`, a `ucp.server.CheckoutExtension`), `client.py` (`AP2ClientExtension`, a `ucp.client.ClientExtension`, plus mandate builders and `complete_ap2_checkout`), and `merchant_authorization.py`.
- Never add AP2-specific branches to `ucp`; when the binding needs a new hook, add a generic seam to `ucp` first.
- Stateful test doubles (`FakeAP2PaymentPort`, `create_fake_ap2_shop`) live in `ap2.testing`.

## 2. AP2 v0.2 Mandates

- Mandates use ECDSA (`ES256`/`ES384`/`ES512`) and SD-JWT chains (`open~d~~closed~d~`). `ap2.merchant_authorization` (the `checkout_jwt` seal) is ECDSA-only.
- Reject unknown mandate fields, unknown constraint types, and expired/untrusted receipts; verify payment-to-checkout binding and atomic ledger state.
- All AP2 wire amounts are integer minor units (`ucp.core.Money`).

## 3. Merchant Extension Invariants

- `AP2Extension.requires()` security-locks a checkout (`policy="required"`, or `"optional"` when the caller negotiated `dev.ucp.common.payment.ap2_mandate`). A locked checkout never completes without a verified Checkout Mandate — `ucp` fails closed if the extension is missing after a restart.
- Verify against the record's private seal (`CheckoutRecord.seals[AP2_EXTENSION]`), never against client-supplied data. All verification happens in `prepare()`, before the checkout enters `complete_in_progress`.
- The `ap2` completion block accepts exactly `{"checkout_mandate": str}`.

## 4. Python 3.15+ Conventions & Verification

- Target Python 3.15+ idioms where appropriate (PEP 810 `lazy import`, PEP 814 `frozendict`, PEP 661 `UNSET` sentinel, PEP 695 generics).
- Document code with docstrings only: every public module, class, function and method has one (ruff `D1`), and rationale (SEC/BUG/PROTO notes, "why") lives in the docstring of the code it explains. No inline or standalone `#` comments in `src/`, `tests/` or `examples/`; only tool directives (`# noqa`, `# ty: ignore`, `# fmt: skip`, `# pragma: no cover`). `tests/test_conventions.py` enforces this.
- Local development expects a sibling checkout of `ucp` at `../ucp` (`[tool.uv.sources]`); CI checks both repositories out side by side.
- Run all checks before completing work:
  ```bash
  uv run ruff check .
  uv run ruff format --check .
  uv run deptry src
  uv run ty check
  uv run pytest
  ```
- Maintain test coverage at or above the configured `95%` threshold.
