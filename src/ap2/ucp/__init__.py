"""UCP binding of AP2 v0.2: the `dev.ucp.common.payment.ap2_mandate` checkout extension.

- Merchant: `AP2Extension` plugs into `ucp.server.MerchantServer(extensions=[...])`.
- Agent: `AP2ClientExtension` plugs into `ucp.client.UCPClient(extensions=[...])`, and
  `complete_ap2_checkout()` signs both mandates and completes a checkout in one call.
"""

from ap2.ucp.client import (
    AP2ClientExtension,
    build_ap2_mandates,
    build_ap2_payment,
    checkout_nonce,
    complete_ap2_checkout,
    mandate_fields,
    verify_checkout_receipt,
)
from ap2.ucp.merchant_authorization import (
    sign_merchant_authorization,
    verify_merchant_authorization,
)
from ap2.ucp.server import (
    AP2_EXTENSION,
    AP2_FIELD,
    AP2Extension,
    AP2PaymentPort,
    CheckoutMandateRejected,
    UserKeyResolver,
)

__all__ = [
    "AP2_EXTENSION",
    "AP2_FIELD",
    "AP2ClientExtension",
    "AP2Extension",
    "AP2PaymentPort",
    "CheckoutMandateRejected",
    "UserKeyResolver",
    "build_ap2_mandates",
    "build_ap2_payment",
    "checkout_nonce",
    "complete_ap2_checkout",
    "mandate_fields",
    "sign_merchant_authorization",
    "verify_checkout_receipt",
    "verify_merchant_authorization",
]
