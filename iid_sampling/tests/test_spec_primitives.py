"""Unit tests for the spec primitives: seed folding, SplitMix64, tokens."""
import hashlib
import unittest

from iid_sampling import reference as ref
from iid_sampling.identity import (
    auth_tag, derive_auth_key, make_participation, verify_auth, verify_token,
)


class TestSeed(unittest.TestCase):
    def test_integer_seed_matches_sha256_spec(self):
        for seed in (0, 1, 7, 2**63, 2**64 + 3):
            digest = hashlib.sha256(str(seed).encode("ascii")).digest()
            self.assertEqual(ref.normalize_seed(seed),
                             int.from_bytes(digest[:8], "big"))

    def test_bytes_seed_padding(self):
        self.assertEqual(ref.normalize_seed(b"\x01"), 1)
        self.assertEqual(ref.normalize_seed(b"\x00" * 8), 0)
        self.assertEqual(
            ref.normalize_seed(b"\xff" * 9),
            int.from_bytes(b"\xff" * 8, "big"),
        )

    def test_bad_seed_rejected(self):
        with self.assertRaises(ValueError):
            ref.normalize_seed(-1)
        with self.assertRaises(TypeError):
            ref.normalize_seed(1.5)
        self.assertRaises(TypeError, ref.normalize_seed, True)


class TestSplitMix(unittest.TestCase):
    def test_known_vector_zero(self):
        # Published SplitMix64 first output for state seed 0 is 0xE220A8397B1DCDAF.
        self.assertEqual(ref.splitmix64(0), 0xE220A8397B1DCDAF)

    def test_wrapping_is_mod_2_64(self):
        # no overflow regardless of input magnitude
        for x in (2**64 - 1, 2**70, 0):
            z = ref.splitmix64(x)
            self.assertTrue(0 <= z < 2**64)

    def test_distinct_addresses_distinct_words_usually(self):
        root = ref.normalize_seed(42)
        words = {ref.address_word(root, s, r)
                 for s in range(8) for r in range(256)}
        self.assertGreater(len(words), 2000)


class TestThreshold(unittest.TestCase):
    def test_edges(self):
        self.assertEqual(ref.threshold(0.0), 0)
        self.assertEqual(ref.threshold(-0.5), 0)
        self.assertEqual(ref.threshold(1.0), 2**64)
        self.assertEqual(ref.threshold(1.5), 2**64)

    def test_half(self):
        self.assertEqual(ref.threshold(0.5), 2**63)

    def test_monotone(self):
        ts = [ref.threshold(q) for q in (0.01, 0.1, 0.5, 0.9, 0.999)]
        self.assertEqual(ts, sorted(ts))


class TestTokens(unittest.TestCase):
    def test_roundtrip(self):
        for step, record, word in ((0, 0, 0), (999, 2047, 2**64 - 1),
                                   (123, 45, 0xDEADBEEFCAFEBABE)):
            token = ref.render_token(step, record, word)
            self.assertEqual(ref.parse_token(token), (step, record, word))

    def test_fixed_width(self):
        token = ref.render_token(0, 0, 0)
        parts = token.split(b":")
        self.assertEqual(len(parts[1]), 13)
        self.assertEqual(len(parts[2]), 13)
        self.assertEqual(len(parts[3]), 16)

    def test_malformed_rejected(self):
        for bad in (b"iid2:a:b:c", b"iid1:a:b", b"iid1:0:0:xyz1234567890abc"):
            with self.assertRaises(ValueError):
                ref.parse_token(bad)

    def test_participation_and_independent_verify(self):
        root = ref.normalize_seed(77)
        p = make_participation(3, 11, 2, ref.address_word(root, 3, 11))
        verdict = verify_token(p.token, root)
        self.assertTrue(verdict["valid"])
        # tampering must be detected
        bad = p.token[:-1] + (b"0" if p.token[-1:] != b"0" else b"1")
        self.assertFalse(verify_token(bad, root)["valid"])

    def test_hmac_provenance(self):
        root = ref.normalize_seed(77)
        p = make_participation(1, 2, 0, ref.address_word(root, 1, 2))
        tag = auth_tag(p.token, root)
        self.assertTrue(verify_auth(p.token, tag, root))
        self.assertFalse(verify_auth(p.token, tag[:-1] + b"\x00", root))
        self.assertEqual(len(derive_auth_key(root)), 32)


if __name__ == "__main__":
    unittest.main()
