"""Stable, traceable identities for participating records.

A :class:`Participation` binds one record's stable primary key (``record``) to
one logical step and carries the exact random word that decided inclusion plus
a self-describing token.  Everything needed to re-verify the identity is public
and derivable from ``(seed, step, record)``; no process-local state is involved.
"""
import hashlib
import hmac
from dataclasses import dataclass

from . import reference as ref


@dataclass(frozen=True)
class Participation:
    """One record's participation in one logical (privacy) step."""

    step: int
    record: int
    slot: int          # ordinal among the step's included records, ascending key
    word: int          # the uint64 random word u that decided inclusion
    token: bytes       # stable identity string, SPEC section 6

    def token_text(self) -> str:
        return self.token.decode("ascii")


def make_participation(step, record, slot, word):
    token = ref.render_token(step, record, word)
    return Participation(step=int(step), record=int(record), slot=int(slot),
                         word=int(word), token=token)


def verify_token(token, root):
    """Re-derive the decision behind a token from the public seed.

    Returns the parsed ``Participation`` fields plus a boolean confirming that
    the word embedded in the token equals the spec recomputation.  Raises only
    on malformed token shape.
    """
    step, record, word = ref.parse_token(token)
    expect = ref.address_word(root, step, record)
    return {
        "step": step,
        "record": record,
        "word": word,
        "recomputed": expect,
        "valid": word == expect,
    }


def derive_auth_key(root):
    """Domain-separated HMAC key, so the auth key is never the raw seed."""
    return hashlib.sha256(b"iid1-auth-key:" + root.to_bytes(8, "big")).digest()


def auth_tag(token, root):
    """HMAC-SHA256/32 over a token, for deployments requiring provenance."""
    key = derive_auth_key(root)
    return hmac.new(key, token, hashlib.sha256).digest()


def verify_auth(token, tag, root):
    return hmac.compare_digest(auth_tag(token, root), bytes(tag))
