"""Exact cryptographic evaluation engine for 8x8 S-boxes (28+ criteria)."""

from __future__ import annotations

import numpy as np

from .gf256 import PARITY, POPCOUNT, gf_mul, inverse_sbox, is_bijective

# Precomputed sign matrix for 256 8-bit beta masks used in Transparency Order
_BETAS = np.arange(256, dtype=np.uint8)
_BETA_SIGNS = np.array(
    [[(-1 if ((b >> j) & 1) else 1) for j in range(8)] for b in _BETAS],
    dtype=np.int32,
)
_WT_BETA = POPCOUNT[_BETAS].astype(np.float64)

# Precompute GF(2^8) multiplication and exponent tables for fast Lagrange interpolation
_GF_EXP = np.zeros(512, dtype=np.uint8)
_GF_LOG = np.zeros(256, dtype=np.int32)
_v = 1
for _i in range(255):
    _GF_EXP[_i] = _v
    _GF_EXP[_i + 255] = _v
    _GF_LOG[_v] = _i
    _v = gf_mul(_v, 0x03, 0x11B)  # 0x03 is a generator of GF(2^8)* mod 0x11B


def fwht(a: np.ndarray) -> np.ndarray:
    """Fast Walsh-Hadamard Transform for a length-256 integer array."""
    arr = np.asarray(a, dtype=np.int32).copy()
    h = 1
    n = len(arr)
    while h < n:
        arr = arr.reshape(-1, 2, h)
        u = arr[:, 0, :].copy()
        v = arr[:, 1, :].copy()
        arr[:, 0, :] = u + v
        arr[:, 1, :] = u - v
        arr = arr.reshape(n)
        h <<= 1
    return arr


def bit_function(sbox: np.ndarray, bit: int) -> np.ndarray:
    return ((np.asarray(sbox, dtype=np.uint8) >> bit) & 1).astype(np.uint8)


def coordinate_nls(sbox: np.ndarray) -> np.ndarray:
    """Nonlinearity of each of the 8 coordinate Boolean functions f_0..f_7."""
    vals = []
    for b in range(8):
        f = bit_function(sbox, b)
        W = fwht(1 - 2 * f.astype(np.int32))
        vals.append(128 - int(np.max(np.abs(W))) // 2)
    return np.array(vals, dtype=int)


def component_nls(sbox: np.ndarray) -> np.ndarray:
    """True S-box Nonlinearity over ALL 255 nonzero linear combinations <b, S(x)>."""
    s = np.asarray(sbox, dtype=np.uint8)
    vals = np.empty(255, dtype=int)
    for mask in range(1, 256):
        f = PARITY[s & mask]
        W = fwht(1 - 2 * f.astype(np.int32))
        vals[mask - 1] = 128 - int(np.max(np.abs(W))) // 2
    return vals


def sac_matrix(sbox: np.ndarray) -> np.ndarray:
    """8x8 Strict Avalanche Criterion probability matrix."""
    s = np.asarray(sbox, dtype=np.uint8)
    x = np.arange(256, dtype=np.uint16)
    M = np.zeros((8, 8), dtype=float)
    for i in range(8):
        d = s ^ s[x ^ (1 << i)]
        for j in range(8):
            M[i, j] = float(np.mean((d >> j) & 1))
    return M


def bic_nl_values(sbox: np.ndarray) -> tuple[np.ndarray, list[str]]:
    vals, labels = [], []
    for j in range(8):
        fj = bit_function(sbox, j)
        for k in range(j + 1, 8):
            pair = fj ^ bit_function(sbox, k)
            W = fwht(1 - 2 * pair.astype(np.int32))
            vals.append(128 - int(np.max(np.abs(W))) // 2)
            labels.append(f"f{j} XOR f{k}")
    return np.asarray(vals, dtype=int), labels


def bic_sac_values(sbox: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (28 pair means, 224 full pair-input probabilities) for BIC-SAC."""
    s = np.asarray(sbox, dtype=np.uint8)
    x = np.arange(256, dtype=np.uint16)
    pair_means = []
    full_224 = []
    for j in range(8):
        for k in range(j + 1, 8):
            per_input = []
            for i in range(8):
                d = s ^ s[x ^ (1 << i)]
                pair = ((d >> j) & 1) ^ ((d >> k) & 1)
                m_val = float(np.mean(pair))
                per_input.append(m_val)
                full_224.append(m_val)
            pair_means.append(float(np.mean(per_input)))
    return np.asarray(pair_means, dtype=float), np.asarray(full_224, dtype=float)


def differential_uniformity(sbox: np.ndarray) -> int:
    s = np.asarray(sbox, dtype=np.uint8)
    x = np.arange(256, dtype=np.uint16)
    best = 0
    for a in range(1, 256):
        counts = np.bincount(s ^ s[x ^ a], minlength=256)
        m = int(counts.max())
        if m > best:
            best = m
    return best


def boomerang_uniformity(sbox: np.ndarray) -> int:
    s = np.asarray(sbox, dtype=np.uint8)
    inv = inverse_sbox(s)
    x = np.arange(256, dtype=np.uint16)
    best = 0
    for a in range(1, 256):
        s_x = s[x]
        s_xa = s[x ^ a]
        for b in range(1, 256):
            cnt = int(np.sum((inv[s_x ^ b] ^ inv[s_xa ^ b]) == a))
            if cnt > best:
                best = cnt
    return best


def lap_value(sbox: np.ndarray) -> float:
    s = np.asarray(sbox, dtype=np.uint8)
    max_abs = 0
    for mask in range(1, 256):
        f = PARITY[s & mask]
        W = fwht(1 - 2 * f.astype(np.int32))
        m = int(np.max(np.abs(W[1:])))
        if m > max_abs:
            max_abs = m
    return max_abs / 512.0


def anf_degree(f: np.ndarray) -> int:
    a = np.asarray(f, dtype=np.uint8).copy()
    for bit in range(8):
        step = 1 << bit
        for mask in range(256):
            if mask & step:
                a[mask] ^= a[mask ^ step]
    active = np.flatnonzero(a)
    return max((int(POPCOUNT[i]) for i in active), default=0)


def gac_indicators(sbox: np.ndarray) -> tuple[int, int]:
    """Global Avalanche Characteristics across all 255 nonzero component functions.

    Returns (max_sum_of_squares_indicator sigma_F, max_absolute_indicator Delta_F).
    Lower is better for both.
    """
    s = np.asarray(sbox, dtype=np.uint8)
    x = np.arange(256, dtype=np.uint16)
    max_ssi = 0
    max_ai = 0
    for mask in range(1, 256):
        f = PARITY[s & mask]
        # Autocorrelation via Wiener-Khinchin: AC = FWHT(W^2) / 256
        W = fwht(1 - 2 * f.astype(np.int32))
        ac = fwht((W.astype(np.int64) * W.astype(np.int64)).astype(np.int32)) // 256
        ssi = int(np.sum(ac.astype(np.int64) ** 2))
        ai = int(np.max(np.abs(ac[1:])))
        if ssi > max_ssi:
            max_ssi = ssi
        if ai > max_ai:
            max_ai = ai
    return max_ssi, max_ai


def _fwht_2d(mat: np.ndarray) -> np.ndarray:
    """Vectorized Fast Walsh-Hadamard Transform along axis=1 for shape (M, 256)."""
    arr = np.asarray(mat, dtype=np.float64).copy()
    m = arr.shape[0]
    h = 1
    while h < 256:
        arr = arr.reshape(m, -1, 2, h)
        u = arr[:, :, 0, :].copy()
        v = arr[:, :, 1, :].copy()
        arr[:, :, 0, :] = u + v
        arr[:, :, 1, :] = u - v
        arr = arr.reshape(m, 256)
        h <<= 1
    return arr


def transparency_order(sbox: np.ndarray) -> float:
    """Original Transparency Order (Prouff, FSE 2005) via vectorized Wiener-Khinchin FWHT."""
    s = np.asarray(sbox, dtype=np.uint8)
    # Sign matrix S_sign[j, x] = (-1)^f_j(x), shape (8, 256)
    S_sign = 1.0 - 2.0 * np.vstack([bit_function(s, j) for j in range(8)]).astype(np.float64)
    W = _fwht_2d(S_sign)
    # Autocorrelation A[j, a] = sum_x (-1)^{f_j(x) ^ f_j(x^a)} = FWHT(W^2)/256
    A = _fwht_2d(W * W)[:, 1:] / 256.0  # shape (8, 255)
    corr_sum = np.sum(np.abs(_BETA_SIGNS @ A), axis=1)
    to_vals = np.abs(8.0 - 2.0 * _WT_BETA) - (corr_sum / (256.0 * 255.0))
    return float(np.max(to_vals))


def modified_transparency_order(sbox: np.ndarray) -> float:
    """Revised/Modified Transparency Order (Chakraborty et al., 2017) via batched 2D FWHT.

    Accounts for pairwise output-bit cross-correlation C_{f_i, f_j}(a), addressing
    the known flaw in Prouff (2005). Lower is better.
    """
    s = np.asarray(sbox, dtype=np.uint8)
    S_sign = 1.0 - 2.0 * np.vstack([bit_function(s, j) for j in range(8)]).astype(np.float64)
    # H[beta, x] = sum_j (-1)^{beta_j + f_j(x)}, shape (256, 256)
    H = _BETA_SIGNS.astype(np.float64) @ S_sign
    W = _fwht_2d(H)
    ac = _fwht_2d(W * W)[:, 1:] / 256.0  # shape (256, 255), excludes a = 0
    mto_vals = 8.0 - np.sum(np.abs(ac), axis=1) / (256.0 * 255.0 * 8.0)
    return float(np.max(mto_vals))


def lagrange_poly_terms(sbox: np.ndarray) -> tuple[int, int]:
    """Compute univariate Lagrange interpolation polynomial S(x) = sum c_k x^k over GF(2^8).

    Returns (num_nonzero_terms, max_univariate_degree).
    For standard AES S-box over GF(2^8) mod 0x11B, num_nonzero_terms == 9 and degree == 254.
    """
    s = np.asarray(sbox, dtype=np.uint8)
    # Mattson-Solomon / Fourier coefficients over GF(2^8)*:
    # c_0 = S(0)
    # For k = 1..254: c_k = sum_{x != 0} S(x) * x^{-k}
    # c_255 = S(0) ^ sum_{x != 0} S(x)
    c0 = int(s[0])
    nonzero_terms = 1 if c0 != 0 else 0
    max_deg = 0

    nz_x = [x for x in range(1, 256) if s[x] != 0]
    nz_s_log = [int(_GF_LOG[int(s[x])]) for x in nz_x]
    nz_x_log = [int(_GF_LOG[x]) for x in nz_x]

    for k in range(1, 255):
        acc = 0
        for s_l, x_l in zip(nz_s_log, nz_x_log):
            acc ^= int(_GF_EXP[(s_l - k * x_l) % 255])
        if acc != 0:
            nonzero_terms += 1
            max_deg = k

    c255 = c0
    for x in range(1, 256):
        c255 ^= int(s[x])
    if c255 != 0:
        nonzero_terms += 1
        max_deg = 255

    return nonzero_terms, max_deg


def fixed_and_cycles(sbox: np.ndarray) -> tuple[int, int, int, int, int, list[list[int]]]:
    s = np.asarray(sbox, dtype=np.uint8)
    x = np.arange(256, dtype=np.uint8)
    fp = int(np.sum(s == x))
    ofp = int(np.sum(s == (x ^ 0xFF)))
    visited = np.zeros(256, dtype=bool)
    cycles: list[list[int]] = []
    for start in range(256):
        if not visited[start]:
            cyc = []
            cur = start
            while not visited[cur]:
                visited[cur] = True
                cyc.append(cur)
                cur = int(s[cur])
            cycles.append(cyc)
    lengths = [len(c) for c in cycles]
    return fp, ofp, len(cycles), max(lengths), min(lengths), cycles


def evaluate_exact(
    sbox: np.ndarray,
    include_bct: bool = False,
    include_poly: bool = True,
) -> dict:
    """Compute complete exact cryptographic profile (28+ criteria)."""
    if not is_bijective(sbox):
        raise ValueError("Candidate S-box is not bijective.")

    coord_nl = coordinate_nls(sbox)
    comp_nl = component_nls(sbox)
    sac = sac_matrix(sbox)
    bic_nl, _ = bic_nl_values(sbox)
    bic_pair, bic_224 = bic_sac_values(sbox)
    du = differential_uniformity(sbox)
    lap = lap_value(sbox)
    degs = [anf_degree(bit_function(sbox, b)) for b in range(8)]
    gac_ssi, gac_ai = gac_indicators(sbox)
    to_val = transparency_order(sbox)
    mto_val = modified_transparency_order(sbox)
    fp, ofp, n_cyc, max_cyc, min_cyc, _ = fixed_and_cycles(sbox)
    ones = [int(np.sum(bit_function(sbox, b))) for b in range(8)]

    sac_mean = float(sac.mean())
    bic_sac_mean = float(bic_pair.mean())
    s_score = (abs(sac_mean - 0.5) + abs(bic_sac_mean - 0.5)) / 2.0
    sv_score = (
        (120.0 - float(comp_nl.min()))
        + abs(0.5 - sac_mean)
        + (120.0 - float(bic_nl.min()))
        + abs(0.5 - bic_sac_mean)
    )

    res = {
        "bijective": True,
        "balanced": all(v == 128 for v in ones),
        "min_component_nl": float(comp_nl.min()),
        "mean_component_nl": float(comp_nl.mean()),
        "min_coordinate_nl": float(coord_nl.min()),
        "mean_coordinate_nl": float(coord_nl.mean()),
        "BIC_NL_min": float(bic_nl.min()),
        "SAC_mean": sac_mean,
        "BIC_SAC_mean": bic_sac_mean,
        "Nilai_S": float(s_score),
        "Alamsyah_SV": float(sv_score),
        "sac_deviation": float(np.mean(np.abs(sac - 0.5))),
        "sac_max_deviation": float(np.max(np.abs(sac - 0.5))),
        "bic_sac_deviation": float(np.mean(np.abs(bic_pair - 0.5))),
        "bic_sac_max_deviation": float(np.max(np.abs(bic_pair - 0.5))),
        "bic_sac_full224_deviation": float(np.mean(np.abs(bic_224 - 0.5))),
        "lap": float(lap),
        "dap_from_du": float(du / 256.0),
        "du": float(du),
        "min_algebraic_degree": float(min(degs)),
        "max_algebraic_degree": float(max(degs)),
        "gac_ssi": int(gac_ssi),
        "gac_ai": int(gac_ai),
        "transparency_order": float(to_val),
        "modified_transparency_order": float(mto_val),
        "fixed_points": int(fp),
        "opposite_fixed_points": int(ofp),
        "num_cycles": int(n_cyc),
        "max_cycle_length": int(max_cyc),
        "min_cycle_length": int(min_cyc),
    }
    if include_poly:
        n_terms, poly_deg = lagrange_poly_terms(sbox)
        res["poly_terms_gf256"] = int(n_terms)
        res["poly_degree_gf256"] = int(poly_deg)
    if include_bct:
        res["boomerang_uniformity"] = int(boomerang_uniformity(sbox))
    return res
