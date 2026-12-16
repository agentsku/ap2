"""Language-agnostic JSON Schema (Draft 2020-12) exporter for the AP2 v0.2 contract models."""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel
from ucp.schemas import build_json_schemas as _build
from ucp.schemas import export_schemas as _export

from ap2.mandates import (
    ClosedCheckoutMandate,
    ClosedPaymentMandate,
    MandateReceipt,
    OpenCheckoutMandate,
    OpenPaymentMandate,
)

SCHEMA_MODELS: frozendict[str, type[BaseModel]] = frozendict(
    {
        "ap2/v0.2/open_checkout_mandate.schema.json": OpenCheckoutMandate,
        "ap2/v0.2/closed_checkout_mandate.schema.json": ClosedCheckoutMandate,
        "ap2/v0.2/open_payment_mandate.schema.json": OpenPaymentMandate,
        "ap2/v0.2/closed_payment_mandate.schema.json": ClosedPaymentMandate,
        "ap2/v0.2/mandate_receipt.schema.json": MandateReceipt,
    }
)


def build_json_schemas() -> frozendict[str, str]:
    """Generate deterministic JSON Schema strings for every AP2 contract model."""
    return _build(SCHEMA_MODELS)


def export_schemas(output_dir: Path) -> dict[str, Path]:
    """Write all versioned AP2 JSON Schemas into `output_dir`."""
    return _export(output_dir, SCHEMA_MODELS)
