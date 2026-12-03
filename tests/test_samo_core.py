"""Automated cryptographic, ML surrogate, cipher, and image-analytics verification tests.

Runs cleanly with either `python -m unittest discover -s tests -v` or `pytest`.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
import numpy as np

from samo_core import (
    AES_SBOX,
    DUONG_S01,
    SBOX44,
    SpectralMultiOutputSurrogate,
    component_nls,
    coordinate_nls,
    decrypt_blocks,
    decrypt_container,
    decrypt_pixels,
    encrypt_blocks,
    encrypt_container,
    encrypt_pixels,
    evaluate_exact,
    expand_key,
    inverse_sbox,
    is_bijective,
    is_invertible_rows,
    make_sbox_from_rows,
    rank_gf2,
    recover_k_from_sbox,
    run_samo_search,
    spectral_row_xor_features,
    wu2011_critical_values,
)


class TestSamoCore(unittest.TestCase):
    def test_fips197_aes128_test_vector(self) -> None:
        """Verify custom AES-128 matches NIST FIPS 197 Appendix B bit-for-bit."""
        key = bytes.fromhex("2b7e151628aed2a6abf7158809cf4f3c")
        pt = bytes.fromhex("3243f6a8885a308d313198a2e0370734")
        expected_ct = bytes.fromhex("3925841d02dc09fbdc118597196a0b32")

        rk = expand_key(key, AES_SBOX)
        ct = encrypt_blocks(np.frombuffer(pt, dtype=np.uint8).reshape(1, 16), rk, AES_SBOX)
        self.assertEqual(ct.tobytes(), expected_ct)

        inv = inverse_sbox(AES_SBOX)
        dec = decrypt_blocks(ct, rk, inv)
        self.assertEqual(dec.tobytes(), pt)

    def test_aes_and_sbox44_exact_metrics(self) -> None:
        """Verify AES (FIPS 197) and S-box44 (Alamsyah et al., 2025) match published ground truth."""
        aes_rows, aes_c = recover_k_from_sbox(AES_SBOX)
        self.assertEqual(aes_c, 0x63)
        self.assertTrue(is_invertible_rows(aes_rows))
        self.assertTrue(np.array_equal(make_sbox_from_rows(aes_rows, aes_c), AES_SBOX))

        m_aes = evaluate_exact(AES_SBOX, include_bct=True, include_poly=True)
        self.assertEqual(m_aes["min_component_nl"], 112.0)
        self.assertEqual(m_aes["min_coordinate_nl"], 112.0)
        self.assertEqual(m_aes["du"], 4.0)
        self.assertEqual(m_aes["lap"], 0.0625)
        self.assertEqual(m_aes["boomerang_uniformity"], 6)
        self.assertEqual(m_aes["fixed_points"], 0)
        self.assertEqual(m_aes["opposite_fixed_points"], 0)
        self.assertEqual(m_aes["poly_terms_gf256"], 9)
        self.assertEqual(m_aes["poly_degree_gf256"], 254)
        self.assertAlmostEqual(m_aes["transparency_order"], 7.860049, places=5)

        m_s44 = evaluate_exact(SBOX44, include_bct=False, include_poly=False)
        self.assertEqual(m_s44["min_component_nl"], 112.0)
        self.assertAlmostEqual(m_s44["SAC_mean"], 0.500732, places=5)
        self.assertAlmostEqual(m_s44["BIC_SAC_mean"], 0.502372, places=5)
        self.assertEqual(m_s44["fixed_points"], 1)
        self.assertAlmostEqual(m_s44["transparency_order"], 7.853186, places=5)

    def test_component_nl_catches_duong_pham_weakness(self) -> None:
        """Ensure true S-box Component NL (255 masks) catches Duong & Pham drop below 112."""
        coord = coordinate_nls(DUONG_S01)
        comp = component_nls(DUONG_S01)
        self.assertEqual(int(coord.min()), 116)
        self.assertLessEqual(int(comp.min()), 108)

    def test_rank_gf2_and_singular_rejection(self) -> None:
        """Ensure singular matrices (zero row or linearly dependent rows) are rejected."""
        self.assertEqual(rank_gf2([1, 2, 4, 8, 16, 32, 64, 128]), 8)
        self.assertTrue(is_invertible_rows([1, 2, 4, 8, 16, 32, 64, 128]))
        singular = [1, 2, 3, 8, 16, 32, 64, 128]
        self.assertEqual(rank_gf2(singular), 7)
        self.assertFalse(is_invertible_rows(singular))
        with self.assertRaises(ValueError):
            spectral_row_xor_features(singular, validate_invertible=True)
        with self.assertRaises(ValueError):
            spectral_row_xor_features([0, 2, 4, 8, 16, 32, 64, 128], validate_invertible=True)

    def test_samoimg2_authenticated_container_and_tamper_detection(self) -> None:
        """Verify CTR/CBC round-trip and 100% HMAC-SHA256 rejection on wrong key, S-box, or tamper."""
        key = b"UnitTestKey-2026"
        wrong_key = b"UnitTestKey-2027"
        payload = b"Sensitive test image payload " * 100

        for mode in ("CTR", "CBC"):
            blob = encrypt_container(payload, key, SBOX44, mode=mode, ext=".bmp")
            recovered, meta = decrypt_container(blob, key, SBOX44)
            self.assertEqual(recovered, payload)
            self.assertEqual(meta["mode"], mode)
            self.assertEqual(meta["ext"], ".bmp")
            self.assertEqual(meta["authenticated"], "HMAC-SHA256")

            with self.assertRaisesRegex(ValueError, "HMAC-SHA256"):
                decrypt_container(blob, wrong_key, SBOX44)

            with self.assertRaisesRegex(ValueError, "HMAC-SHA256"):
                decrypt_container(blob, key, AES_SBOX)

            tampered = bytearray(blob)
            tampered[40] ^= 1
            with self.assertRaisesRegex(ValueError, "HMAC-SHA256"):
                decrypt_container(bytes(tampered), key, SBOX44)

    def test_pixel_encryption_roundtrip_and_wu2011(self) -> None:
        """Verify lossless pixel encryption (CTR & CBC) and Wu et al. (2011) thresholds."""
        rng = np.random.default_rng(7)
        img = rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8)
        key = b"PixelKey-1234567"
        for mode in ("CTR", "CBC"):
            c, iv = encrypt_pixels(img, key, AES_SBOX, mode=mode)
            d = decrypt_pixels(c, key, iv, AES_SBOX, mode=mode)
            self.assertTrue(np.array_equal(img, d))

        wu = wu2011_critical_values(512, 512, alpha=0.05)
        self.assertAlmostEqual(wu["npcr_ideal"], 99.609375, places=5)
        self.assertAlmostEqual(wu["uaci_ideal"], 33.46354167, places=4)
        self.assertTrue(99.5 < wu["npcr_min_pass"] < 99.61)

    def test_surrogate_npz_serialization_and_organic_search(self) -> None:
        """Verify pickle-free .npz round-trip and organic SAMO search produces valid S-boxes."""
        res = run_samo_search(
            seed=99,
            n_init=120,
            n_generations=2,
            population_size=24,
            pool_candidates=100,
            active_batch=8,
            include_to=True,
        )
        self.assertTrue(is_bijective(res["sbox_samo1"]))
        self.assertTrue(is_bijective(res["sbox_samo2"]))
        self.assertEqual(res["total_exact_evals"], len(res["archive_K"]))

        with tempfile.TemporaryDirectory() as td:
            npz_path = Path(td) / "surrogate.npz"
            res["surrogate"].save_npz(npz_path)
            loaded = SpectralMultiOutputSurrogate.load_npz(npz_path)
            p1 = res["surrogate"].predict_rows(res["k_samo1"])
            p2 = loaded.predict_rows(res["k_samo1"])
            for k in p1:
                self.assertAlmostEqual(p1[k], p2[k], places=5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
