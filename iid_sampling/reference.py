"""Independent pure-Python oracle for the per-record sampling plan.

This module is a *standalone* implementation of SPEC.md: it imports nothing from
the package except the Python standard library, shares no code with the C core
in ``_native/native.c``, and is deliberately written for obvious correctness
rather than speed.  The acceptance audit recomputes every address with these
functions and compares the result word-for-word with the fast engine.
"""
import hashlib

MASK64 = (1 << 64) - 1
GOLDEN = 0x9E3779B97F4A7C15
MIX1 = 0xBF58476D1CE4E5B9
MIX2 = 0x94D049BB133111EB
DOM_SEED = 0xD1B54A32D192ED03
TWO64 = 1 << 64

_B32_ALPHABET = "0123456789abcdefghijklmnopqrstuv"
_B32_LOOKUP = {ch: i for i, ch in enumerate(_B32_ALPHABET)}
_B32_WIDTH = 13  # ceil(64 / 5)


def normalize_seed(seed):
    """SPEC section 2: fold an arbitrary seed into a 64-bit root word."""
    if isinstance(seed, int) and not isinstance(seed, bool):
        if seed < 0:
            raise ValueError("seed must be non-negative")
        digest = hashlib.sha256(str(seed).encode("ascii")).digest()
        return int.from_bytes(digest[:8], "big")
    if isinstance(seed, (bytes, bytearray)):
        padded = (b"\x00" * 8 + bytes(seed))[-8:]
        return int.from_bytes(padded, "big")
    raise TypeError("seed must be a non-negative int or bytes")


def splitmix64(x):
    """SPEC section 3: Vigna's SplitMix64, arithmetic mod 2^64."""
    z = (x + GOLDEN) & MASK64
    z = ((z ^ (z >> 30)) * MIX1) & MASK64
    z = ((z ^ (z >> 27)) * MIX2) & MASK64
    return z ^ (z >> 31)


def address_word(root, step, record):
    """SPEC section 4: the per-address random word u(seed, step, record)."""
    if step < 0 or record < 0:
        raise ValueError("step and record must be non-negative")
    h0 = splitmix64((root & MASK64) ^ DOM_SEED)
    h1 = splitmix64(h0 ^ (step & MASK64))
    return splitmix64(h1 ^ (record & MASK64))


def threshold(q):
    """SPEC section 5: t = floor(q * 2^64) with explicit 0/1 edges."""
    q = float(q)
    if q <= 0.0:
        return 0
    if q >= 1.0:
        return TWO64  # represented as 2^64; predicate u < t is always true
    t = int(q * TWO64)
    if t <= 0:
        return 0
    if t >= TWO64:
        return TWO64
    return t


def included(root, step, record, q):
    """One independent Bernoulli decision: u < t(q)."""
    if q <= 0.0:
        return False
    if q >= 1.0:
        return True
    return address_word(root, step, record) < threshold(q)


def step_members(root, step, n, q):
    """Reference membership list, records in ascending order."""
    if q <= 0.0:
        return []
    if q >= 1.0:
        return list(range(n))
    t = threshold(q)
    return [r for r in range(n) if address_word(root, step, r) < t]


def step_count(root, step, n, q):
    return len(step_members(root, step, n, q))


def base32hex(value):
    """Fixed-width (13 char) RFC 4648 base32hex encoding of a uint64."""
    value &= MASK64
    chars = [""] * _B32_WIDTH
    for i in range(_B32_WIDTH - 1, -1, -1):
        chars[i] = _B32_ALPHABET[value & 31]
        value >>= 5
    return "".join(chars)


def decode_base32hex(text):
    if len(text) != _B32_WIDTH or any(ch not in _B32_LOOKUP for ch in text):
        raise ValueError("not a fixed-width base32hex word: %r" % text)
    value = 0
    for ch in text:
        value = (value << 5) | _B32_LOOKUP[ch]
    return value & MASK64


def render_token(step, record, word):
    """SPEC section 6: ASCII token ``iid1:<b32 step>:<b32 record>:<hex16 u>``."""
    return ("iid1:" + base32hex(step) + ":" + base32hex(record) + ":"
            + "%016x" % (word & MASK64)).encode("ascii")


def parse_token(token):
    """Return (step, record, word); raise if the shape is not well-formed."""
    if isinstance(token, str):
        token = token.encode("ascii")
    parts = token.split(b":")
    if len(parts) != 4 or parts[0] != b"iid1":
        raise ValueError("malformed token: %r" % token)
    step = decode_base32hex(parts[1].decode("ascii"))
    record = decode_base32hex(parts[2].decode("ascii"))
    word = int(parts[3], 16)
    if not (0 <= word <= MASK64) or len(parts[3]) != 16:
        raise ValueError("malformed token: %r" % token)
    return step, record, word
