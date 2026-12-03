"""Image encryption security analytics: Entropy (Global & Local), Chi-Square,
Adjacent Pixel Correlation, NPCR/UACI (Wu et al., 2011), Reduced-Round Avalanche,
Key Sensitivity, Occlusion & Noise Robustness.
"""

from __future__ import annotations

import hashlib
import math
import numpy as np

from .aes_cipher import decrypt_pixels, encrypt_blocks, encrypt_pixels, expand_key


def mse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    m = mse(a, b)
    return float("inf") if m == 0.0 else float(10.0 * math.log10((255.0 ** 2) / m))


def shannon_entropy(arr: np.ndarray) -> float:
    counts = np.bincount(np.asarray(arr, dtype=np.uint8).ravel(), minlength=256)
    p = counts[counts > 0] / counts.sum()
    return float(-np.sum(p * np.log2(p)))


def local_shannon_entropy(
    gray: np.ndarray,
    k_blocks: int = 30,
    block_size: int = 44,
    seed: int = 2026,
) -> tuple[float, float]:
    """Local Shannon Entropy (Wu et al., 2013): mean and std over k non-overlapping blocks.

    For k=30 and TB=1936 (44x44), theoretical ideal range at alpha=0.05 is [7.9019, 7.9030].
    """
    g = np.asarray(gray, dtype=np.uint8)
    h, w = g.shape[:2]
    bs = min(block_size, h // 2, w // 2)
    rows = h // bs
    cols = w // bs
    coords = [(r * bs, c * bs) for r in range(rows) for c in range(cols)]
    rng = np.random.default_rng(seed)
    chosen = rng.choice(len(coords), size=min(k_blocks, len(coords)), replace=False)
    entropies = [
        shannon_entropy(g[coords[i][0] : coords[i][0] + bs, coords[i][1] : coords[i][1] + bs])
        for i in chosen
    ]
    return float(np.mean(entropies)), float(np.std(entropies))


def _chi2_sf_df255(chi2_stat: float) -> float:
    """Survival function P(X >= chi2_stat) for chi-square with df=255 via Wilson-Hilferty."""
    df = 255.0
    if chi2_stat <= 0.0:
        return 1.0
    z = ((chi2_stat / df) ** (1.0 / 3.0) - (1.0 - 2.0 / (9.0 * df))) / math.sqrt(2.0 / (9.0 * df))
    return 0.5 * math.erfc(z / math.sqrt(2.0))


def histogram_chi_square(arr: np.ndarray, alpha: float = 0.05) -> tuple[float, float, bool]:
    """Return (chi2_statistic, p_value, passed_uniformity_test) for 256 intensity bins."""
    counts = np.bincount(np.asarray(arr, dtype=np.uint8).ravel(), minlength=256).astype(np.float64)
    expected = counts.sum() / 256.0
    stat = float(np.sum(((counts - expected) ** 2) / expected))
    p_val = _chi2_sf_df255(stat)
    # Critical value for df=255 at alpha=0.05 is 293.2478
    return stat, p_val, bool(p_val > alpha)


def adjacent_correlations(channel: np.ndarray) -> dict[str, float]:
    """Exact Pearson correlation of all adjacent pixel pairs (H, V, D)."""
    a = np.asarray(channel, dtype=np.float64)
    if a.ndim == 3:
        a = a.mean(axis=2)
    h = float(np.corrcoef(a[:, :-1].ravel(), a[:, 1:].ravel())[0, 1])
    v = float(np.corrcoef(a[:-1, :].ravel(), a[1:, :].ravel())[0, 1])
    d = float(np.corrcoef(a[:-1, :-1].ravel(), a[1:, 1:].ravel())[0, 1])
    return {"horizontal": h, "vertical": v, "diagonal": d}


def npcr_uaci(c1: np.ndarray, c2: np.ndarray) -> tuple[float, float]:
    a = np.asarray(c1, dtype=np.uint8).ravel()
    b = np.asarray(c2, dtype=np.uint8).ravel()
    npcr = 100.0 * float(np.mean(a != b))
    uaci = 100.0 * float(np.mean(np.abs(a.astype(np.float64) - b.astype(np.float64)) / 255.0))
    return npcr, uaci


def wu2011_critical_values(height: int, width: int, alpha: float = 0.05) -> dict[str, float]:
    """Exact theoretical NPCR & UACI critical thresholds (Wu, Noonan, & Agaian, 2011).

    For an 8-bit image (F = 255) of size M x N:
    - NPCR critical lower bound: N*_alpha = (F - Phi^-1(alpha)*sqrt(F/(MN))) / (F + 1)
    - UACI critical interval: U*_{alpha+-} = mu_u +- Phi^-1(alpha/2)*sigma_u
    """
    F = 255.0
    mn = float(height * width)
    # Standard normal quantiles for common alpha levels
    z_one = {0.05: 1.6448536269514722, 0.01: 2.3263478740408408, 0.001: 3.090232306167813}.get(
        alpha, 1.6448536269514722
    )
    z_two = {0.05: 1.959963984540054, 0.01: 2.5758293035489004, 0.001: 3.2905267314919255}.get(
        alpha, 1.959963984540054
    )
    npcr_ideal = 100.0 * (F / (F + 1.0))
    npcr_crit = 100.0 * (F - z_one * math.sqrt(F / mn)) / (F + 1.0)

    mu_u = (F + 2.0) / (3.0 * F + 3.0)
    sigma_u = math.sqrt(((F + 2.0) * (F * F + 2.0 * F + 3.0)) / (18.0 * ((F + 1.0) ** 2) * F * mn))
    return {
        "npcr_ideal": npcr_ideal,
        "npcr_min_pass": npcr_crit,
        "uaci_ideal": 100.0 * mu_u,
        "uaci_min_pass": 100.0 * (mu_u - z_two * sigma_u),
        "uaci_max_pass": 100.0 * (mu_u + z_two * sigma_u),
    }


def evaluate_image_security(
    image_rgb: np.ndarray,
    image_gray: np.ndarray,
    key: bytes,
    sbox: np.ndarray,
    mode: str = "CBC",
    fixed_iv: bytes = bytes(range(16)),
) -> dict:
    """Comprehensive image encryption evaluation for a single (image, key, S-box) configuration."""
    c_rgb, _ = encrypt_pixels(image_rgb, key, sbox, mode=mode, iv=fixed_iv)
    d_rgb = decrypt_pixels(c_rgb, key, fixed_iv, sbox, mode=mode)
    c_gray, _ = encrypt_pixels(image_gray, key, sbox, mode=mode, iv=fixed_iv)

    # Protocol A: Fixed-IV first-pixel 1-bit flip (CBC isolates pure internal diffusion)
    gray_flip0 = image_gray.copy()
    gray_flip0[0, 0] ^= 1
    c_gray_flip0, _ = encrypt_pixels(gray_flip0, key, sbox, mode="CBC", iv=fixed_iv)
    c_gray_cbc, _ = encrypt_pixels(image_gray, key, sbox, mode="CBC", iv=fixed_iv)
    npcr_fix, uaci_fix = npcr_uaci(c_gray_cbc, c_gray_flip0)

    # Protocol B: Plaintext-bound SHA-256 Dynamic-IV, center-pixel 1-bit flip
    gray_flipc = image_gray.copy()
    h, w = image_gray.shape[:2]
    gray_flipc[h // 2, w // 2] ^= 1
    iv1 = hashlib.sha256(image_gray.tobytes()).digest()[:16]
    iv2 = hashlib.sha256(gray_flipc.tobytes()).digest()[:16]
    c_dyn1, _ = encrypt_pixels(image_gray, key, sbox, mode=mode, iv=iv1)
    c_dyn2, _ = encrypt_pixels(gray_flipc, key, sbox, mode=mode, iv=iv2)
    npcr_dyn, uaci_dyn = npcr_uaci(c_dyn1, c_dyn2)

    chi2_stat, chi2_p, chi2_pass = histogram_chi_square(c_gray)
    lse_mean, lse_std = local_shannon_entropy(c_gray)
    corrs = adjacent_correlations(c_gray)
    wu = wu2011_critical_values(h, w, alpha=0.05)

    return {
        "entropy_rgb": shannon_entropy(c_rgb),
        "entropy_gray": shannon_entropy(c_gray),
        "local_entropy_mean": lse_mean,
        "local_entropy_std": lse_std,
        "chi2_gray": chi2_stat,
        "chi2_pvalue": chi2_p,
        "chi2_pass_005": chi2_pass,
        "corr_h": corrs["horizontal"],
        "corr_v": corrs["vertical"],
        "corr_d": corrs["diagonal"],
        "npcr_fixed_iv": npcr_fix,
        "uaci_fixed_iv": uaci_fix,
        "npcr_fixed_pass": npcr_fix >= wu["npcr_min_pass"],
        "uaci_fixed_pass": wu["uaci_min_pass"] <= uaci_fix <= wu["uaci_max_pass"],
        "npcr_dynamic_iv": npcr_dyn,
        "uaci_dynamic_iv": uaci_dyn,
        "npcr_dyn_pass": npcr_dyn >= wu["npcr_min_pass"],
        "uaci_dyn_pass": wu["uaci_min_pass"] <= uaci_dyn <= wu["uaci_max_pass"],
        "mse_decrypt": mse(image_rgb, d_rgb),
        "psnr_decrypt": psnr(image_rgb, d_rgb),
        "cipher_rgb": c_rgb,
        "cipher_gray": c_gray,
        "decrypted_rgb": d_rgb,
    }


def key_sensitivity_test(
    image_rgb: np.ndarray,
    key: bytes,
    sbox: np.ndarray,
    mode: str = "CTR",
    iv: bytes = bytes(range(16)),
) -> dict:
    """Flip 1 bit of the 128-bit key and measure ciphertext NPCR/UACI + wrong-key decryption."""
    k2 = bytearray(key)
    k2[0] ^= 1
    key2 = bytes(k2)
    c1, _ = encrypt_pixels(image_rgb, key, sbox, mode=mode, iv=iv)
    c2, _ = encrypt_pixels(image_rgb, key2, sbox, mode=mode, iv=iv)
    wrong_dec = decrypt_pixels(c1, key2, iv, sbox, mode=mode)
    npcr_val, uaci_val = npcr_uaci(c1, c2)
    return {
        "key_npcr": npcr_val,
        "key_uaci": uaci_val,
        "wrong_key_psnr": psnr(image_rgb, wrong_dec),
        "wrong_key_image": wrong_dec,
    }


def occlusion_attack(
    image_rgb: np.ndarray,
    key: bytes,
    sbox: np.ndarray,
    crop_fraction: float = 0.25,
    mode: str = "CTR",
    iv: bytes = bytes(range(16)),
) -> dict:
    """Zero out a square block covering `crop_fraction` of ciphertext area, then decrypt."""
    c_rgb, _ = encrypt_pixels(image_rgb, key, sbox, mode=mode, iv=iv)
    damaged = c_rgb.copy()
    h, w = damaged.shape[:2]
    side_h = max(1, int(round(h * math.sqrt(crop_fraction))))
    side_w = max(1, int(round(w * math.sqrt(crop_fraction))))
    r0 = (h - side_h) // 2
    c0 = (w - side_w) // 2
    damaged[r0 : r0 + side_h, c0 : c0 + side_w] = 0
    recovered = decrypt_pixels(damaged, key, iv, sbox, mode=mode)
    return {
        "damaged_cipher": damaged,
        "recovered_image": recovered,
        "psnr_recovered": psnr(image_rgb, recovered),
        "mse_recovered": mse(image_rgb, recovered),
    }


def salt_pepper_noise_attack(
    image_rgb: np.ndarray,
    key: bytes,
    sbox: np.ndarray,
    density: float = 0.05,
    mode: str = "CTR",
    iv: bytes = bytes(range(16)),
    seed: int = 2026,
) -> dict:
    """Apply salt-and-pepper noise to ciphertext pixels, then decrypt."""
    c_rgb, _ = encrypt_pixels(image_rgb, key, sbox, mode=mode, iv=iv)
    damaged = c_rgb.copy()
    rng = np.random.default_rng(seed)
    mask = rng.random(damaged.shape)
    damaged[mask < density / 2.0] = 0
    damaged[(mask >= density / 2.0) & (mask < density)] = 255
    recovered = decrypt_pixels(damaged, key, iv, sbox, mode=mode)
    return {
        "damaged_cipher": damaged,
        "recovered_image": recovered,
        "psnr_recovered": psnr(image_rgb, recovered),
        "mse_recovered": mse(image_rgb, recovered),
    }


def reduced_round_avalanche(
    sbox: np.ndarray,
    key: bytes = b"ResearchKey-2026",
    rounds: int = 1,
    n_samples: int = 2048,
    seed: int = 2026,
) -> dict[str, float]:
    """Measure 1-bit input flip bit-avalanche after `rounds` AES rounds (1..10).

    Unlike full 10-round AES (where all strong S-boxes saturate to a uniform PRP),
    1-round and 2-round avalanche exposes causal differences in S-box SAC uniformity.
    """
    rng = np.random.default_rng(seed)
    rk = expand_key(key, sbox)
    plain = rng.integers(0, 256, size=(n_samples, 16), dtype=np.uint8)
    plain_flip = plain.copy()
    # Flip 1 random bit in byte 0 for each sample
    bit_pos = rng.integers(0, 8, size=n_samples)
    plain_flip[np.arange(n_samples), 0] ^= (1 << bit_pos).astype(np.uint8)

    c1 = encrypt_blocks(plain, rk, sbox, rounds=rounds)
    c2 = encrypt_blocks(plain_flip, rk, sbox, rounds=rounds)
    diff = np.unpackbits(c1 ^ c2, axis=1)  # (n_samples, 128)
    bit_probs = diff.mean(axis=0)
    # In round 1, byte 0 diffuses to 4 bytes (32 bits) via ShiftRows + MixColumns (actually 1st column)
    active = bit_probs[bit_probs > 0]
    return {
        "rounds": int(rounds),
        "mean_bit_flip_prob": float(active.mean()) if len(active) else 0.0,
        "mad_from_0_5": float(np.mean(np.abs(active - 0.5))) if len(active) else 0.5,
        "max_dev_from_0_5": float(np.max(np.abs(active - 0.5))) if len(active) else 0.5,
        "active_bits": int(len(active)),
    }
