"""SD-JWT (RFC 9901) and Delegate SD-JWT chain primitives used by AP2 v0.2 mandates.

A mandate chain is serialized as `<open SD-JWT>~<closing KB-SD-JWT>~<disclosures>~`, i.e.
`open_jwt~d1~~closed_jwt~cd1~`. Each JWT carries its mandate in a selectively disclosed
`delegate_payload` array element and may include nested `_sd` / `...` disclosures.

Hardening (SEC-15): presentations are capped at `MAX_PRESENTATION_BYTES` and each SD-JWT at
`MAX_DISCLOSURES`; duplicate and unreferenced disclosures are rejected; a disclosure can never
shadow a registered JWT claim (`RESERVED_CLAIMS`); and digests left undisclosed inside a
`fully_disclosed` claim (AP2 `constraints`) fail closed, so a holder cannot hide a constraint.
"""

from __future__ import annotations

import secrets
from collections.abc import Collection, Sequence
from dataclasses import dataclass, replace
from typing import Any

from ucp.jose import (
    JOSEError,
    b64url_decode,
    b64url_encode,
    json_compact,
    json_strict,
    sha256_b64url,
)

SD_ALG = "sha-256"
ARRAY_DIGEST_KEY = "..."
MAX_PRESENTATION_BYTES = 64 * 1024
MAX_DISCLOSURES = 64
RESERVED_CLAIMS: frozenset[str] = frozenset(
    {"iss", "sub", "aud", "exp", "nbf", "iat", "cnf", "vct", "_sd", "_sd_alg", "..."}
)
"""Claims a disclosure may never introduce (RFC 9901 §5.2.2 / §7.1 and SEC-15)."""


def make_disclosure(value: Any, *, name: str | None = None, salt: str | None = None) -> str:
    """Create an object-property (`name` given) or array-element disclosure."""
    salt = salt or secrets.token_urlsafe(16)
    arr = [salt, value] if name is None else [salt, name, value]
    return b64url_encode(json_compact(arr))


def disclosure_digest(disclosure: str) -> str:
    """Compute the base64url SHA-256 digest of a serialized SD-JWT disclosure."""
    return sha256_b64url(disclosure)


def decode_disclosure(disclosure: str) -> list[Any]:
    """Decode and validate a serialized SD-JWT disclosure array."""
    try:
        decoded = json_strict(b64url_decode(disclosure))
    except ValueError as exc:
        raise JOSEError("Malformed SD-JWT disclosure") from exc
    if (
        not isinstance(decoded, list)
        or len(decoded) not in (2, 3)
        or not isinstance(decoded[0], str)
    ):
        raise JOSEError("SD-JWT disclosure must be [salt, value] or [salt, name, value]")
    return decoded


@dataclass(frozen=True, slots=True)
class SDJWT:
    """One issuer-signed JWT plus its disclosures."""

    jwt: str
    disclosures: tuple[str, ...] = ()

    def serialize(self) -> str:
        """Serialize as `<jwt>~<d1>~...~`."""
        return self.jwt + "~" + "".join(f"{d}~" for d in self.disclosures)


def serialize_chain(chain: Sequence[SDJWT]) -> str:
    """Serialize a sequence of SD-JWTs into a delegate presentation chain."""
    return "~".join(part.serialize() for part in chain)


def parse_chain(presentation: str) -> tuple[SDJWT, ...]:
    """Parse `jwt~d~...~[~jwt~d~...~]` into its SD-JWT components."""
    if (
        not isinstance(presentation, str)
        or not presentation.isascii()
        or not presentation.endswith("~")
    ):
        raise JOSEError("SD-JWT presentation must end with '~'")
    if len(presentation) > MAX_PRESENTATION_BYTES:
        raise JOSEError("SD-JWT presentation is too large")
    parts: list[SDJWT] = []
    for segment in presentation[:-1].split("~~"):
        pieces = segment.split("~")
        if not pieces[0] or any(not p for p in pieces):
            raise JOSEError("Malformed SD-JWT presentation")
        if len(pieces) - 1 > MAX_DISCLOSURES:
            raise JOSEError("SD-JWT has too many disclosures")
        parts.append(SDJWT(jwt=pieces[0], disclosures=tuple(pieces[1:])))
    return tuple(parts)


def delegate_payload_claim(mandate: dict[str, Any]) -> tuple[list[dict[str, str]], str]:
    """Return (`delegate_payload` claim value, its disclosure) for a mandate object."""
    disclosure = make_disclosure(mandate)
    return [{ARRAY_DIGEST_KEY: disclosure_digest(disclosure)}], disclosure


def _expand_nested(
    value: Any,
    by_digest: dict[str, str],
    used: set[str],
    *,
    depth: int = 0,
    hidden: list[int] | None = None,
) -> Any:
    """Recursively resolve RFC 9901 `_sd` and `...` digests with claim-shadowing defense."""
    if depth > 16:
        raise JOSEError("SD-JWT nesting too deep")
    if isinstance(value, list):
        out: list[Any] = []
        for item in value:
            if isinstance(item, dict) and list(item.keys()) == [ARRAY_DIGEST_KEY]:
                digest = item[ARRAY_DIGEST_KEY]
                if not isinstance(digest, str):
                    raise JOSEError("Malformed array disclosure digest")
                if digest in by_digest:
                    if digest in used:
                        raise JOSEError("Duplicate SD-JWT digest reference")
                    used.add(digest)
                    decoded = decode_disclosure(by_digest[digest])
                    if len(decoded) != 2:
                        raise JOSEError("Array disclosure must be [salt, value]")
                    out.append(
                        _expand_nested(decoded[1], by_digest, used, depth=depth + 1, hidden=hidden)
                    )
                elif hidden is not None:
                    hidden[0] += 1
            else:
                out.append(_expand_nested(item, by_digest, used, depth=depth + 1, hidden=hidden))
        return out
    if isinstance(value, dict):
        result = {
            k: _expand_nested(v, by_digest, used, depth=depth + 1, hidden=hidden)
            for k, v in value.items()
            if k != "_sd"
        }
        sd_list = value.get("_sd")
        if sd_list is not None:
            if not isinstance(sd_list, list):
                raise JOSEError("_sd claim must be an array of digests")
            for digest in sd_list:
                if not isinstance(digest, str):
                    raise JOSEError("_sd entries must be strings")
                if digest not in by_digest:
                    if hidden is not None:
                        hidden[0] += 1
                    continue
                if digest in used:
                    raise JOSEError("Duplicate SD-JWT digest reference")
                used.add(digest)
                decoded = decode_disclosure(by_digest[digest])
                if len(decoded) != 3 or not isinstance(decoded[1], str):
                    raise JOSEError("Object disclosure must be [salt, name, value]")
                name, claim_val = decoded[1], decoded[2]
                if name in RESERVED_CLAIMS or name in result:
                    raise JOSEError(
                        f"SD-JWT disclosure shadows existing or reserved claim {name!r}"
                    )
                result[name] = _expand_nested(
                    claim_val, by_digest, used, depth=depth + 1, hidden=hidden
                )
        return result
    return value


def resolve_delegate_payload(
    payload: dict[str, Any],
    disclosures: Sequence[str],
    *,
    allow_undisclosed: bool = False,
) -> dict[str, Any]:
    """Resolve `delegate_payload` (including nested `_sd`/`...`); reject unused disclosures.

    With `allow_undisclosed=False` (open mandates) any digest the holder left undisclosed is an
    error: an open mandate's claims are restrictions, and withholding one would loosen them.
    Closed mandates may be minimized (`allow_undisclosed=True`).
    """
    if len(disclosures) > MAX_DISCLOSURES:
        raise JOSEError("SD-JWT has too many disclosures")
    if payload.get("_sd_alg", SD_ALG) != SD_ALG:
        raise JOSEError("Unsupported _sd_alg (only sha-256)")
    by_digest = {disclosure_digest(d): d for d in disclosures}
    if len(by_digest) != len(disclosures):
        raise JOSEError("Duplicate SD-JWT disclosures")
    elements = payload.get("delegate_payload")
    if not isinstance(elements, list) or len(elements) != 1 or not isinstance(elements[0], dict):
        raise JOSEError("delegate_payload must contain exactly one element")
    digest = elements[0].get(ARRAY_DIGEST_KEY)
    if not isinstance(digest, str) or digest not in by_digest:
        raise JOSEError("delegate_payload element is not disclosed")
    decoded = decode_disclosure(by_digest[digest])
    if len(decoded) != 2 or not isinstance(decoded[1], dict):
        raise JOSEError("delegate_payload disclosure must be an array element holding an object")
    used: set[str] = {digest}
    hidden = [0]
    resolved = _expand_nested(decoded[1], by_digest, used, hidden=hidden)
    if hidden[0] and not allow_undisclosed:
        raise JOSEError("Open mandate withholds selectively disclosable claims")
    if len(used) != len(by_digest):
        raise JOSEError("SD-JWT contains unreferenced disclosures")
    return resolved


def _referenced_digests(value: Any) -> set[str]:
    found: set[str] = set()
    if isinstance(value, list):
        for item in value:
            if isinstance(item, dict) and list(item) == [ARRAY_DIGEST_KEY]:
                found.add(str(item[ARRAY_DIGEST_KEY]))
            else:
                found |= _referenced_digests(item)
    elif isinstance(value, dict):
        sd = value.get("_sd")
        if isinstance(sd, list):
            found |= {d for d in sd if isinstance(d, str)}
        for k, v in value.items():
            if k != "_sd":
                found |= _referenced_digests(v)
    return found


def minimize_presentation(sd_jwt: SDJWT | str, *, withhold: Collection[str]) -> SDJWT:
    """Selective Disclosure Minimization: drop the named object-claim disclosures.

    Disclosures reachable only through a withheld one are dropped too. Minimize a closed mandate
    before presenting it, or an open mandate *before* closing it (the closing `sd_hash` binds the
    exact disclosures). Verifiers reject withheld claims in open mandates, so only withhold what
    the issuer made optional.
    """
    part = parse_chain(sd_jwt)[-1] if isinstance(sd_jwt, str) else sd_jwt
    if RESERVED_CLAIMS & set(withhold):
        raise ValueError("Cannot withhold reserved claims")
    try:
        payload = json_strict(b64url_decode(part.jwt.split(".")[1]))
    except (ValueError, IndexError) as exc:
        raise JOSEError("Malformed SD-JWT") from exc
    kept = {
        d
        for d in part.disclosures
        if not ((dec := decode_disclosure(d)) and len(dec) == 3 and dec[1] in withhold)
    }
    while True:
        reachable = _referenced_digests(payload)
        for d in kept:
            reachable |= _referenced_digests(decode_disclosure(d)[-1])
        pruned = {d for d in kept if disclosure_digest(d) in reachable}
        if pruned == kept:
            break
        kept = pruned
    return replace(part, disclosures=tuple(d for d in part.disclosures if d in kept))


def sd_hash(sd_jwt: SDJWT) -> str:
    """Hash binding a KB-JWT to the preceding SD-JWT (including its disclosures)."""
    return sha256_b64url(sd_jwt.serialize())
