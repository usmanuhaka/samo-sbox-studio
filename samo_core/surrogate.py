"""Spectral Row-XOR (512-dim) Multi-Output ML Surrogate — pickle-free & version-safe."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence
import numpy as np
import pandas as pd

from .gf256 import is_invertible_rows

# Additive targets (exact linear in Spectral Row-XOR space)
ADDITIVE_TARGETS: tuple[str, ...] = (
    "SAC_mean",
    "BIC_SAC_mean",
    "sac_deviation",
    "bic_sac_deviation",
    "bic_sac_full224_deviation",
)

# Non-additive / expensive targets (benefit authentically from nonlinear ML surrogate)
NONLINEAR_TARGETS: tuple[str, ...] = (
    "sac_max_deviation",
    "transparency_order",
    "modified_transparency_order",
)

SURROGATE_TARGETS: tuple[str, ...] = ADDITIVE_TARGETS + NONLINEAR_TARGETS


def spectral_row_xor_features(
    rows: Sequence[int],
    validate_invertible: bool = True,
) -> np.ndarray:
    """Transform an invertible 8-row affine matrix K into a 512-dim Spectral Row-XOR vector.

    Slots 0..255: occurrence indicator of each row r_j (weight 1/8).
    Slots 256..511: occurrence indicator of each pairwise XOR r_j ^ r_k (weight 1/28).
    Permutation-invariant over row ordering S_8.
    """
    r_list = [int(r) for r in rows]
    if len(r_list) != 8:
        raise ValueError("rows must contain exactly 8 integers.")
    for r in r_list:
        if not (1 <= r <= 255):
            raise ValueError(f"Each affine row must be in 1..255 (non-zero); got {r}.")
    if validate_invertible and not is_invertible_rows(r_list):
        raise ValueError("Affine matrix K is singular (rank over GF(2) < 8); S-box is not bijective.")

    v = np.zeros(512, dtype=np.float64)
    for r in r_list:
        v[r] += 1.0 / 8.0
    for j in range(8):
        rj = r_list[j]
        for k in range(j + 1, 8):
            v[256 + (rj ^ r_list[k])] += 1.0 / 28.0
    return v


def spectral_row_xor_batch(
    rows_list: Sequence[Sequence[int]],
    validate_invertible: bool = False,
) -> np.ndarray:
    """Fast vectorized 512-dim Spectral Row-XOR feature extraction for N matrices."""
    arr = np.asarray(rows_list, dtype=np.int32)
    if arr.ndim != 2 or arr.shape[1] != 8:
        raise ValueError("rows_list must have shape (N, 8).")
    if validate_invertible:
        for i in range(len(arr)):
            if not is_invertible_rows(arr[i]):
                raise ValueError(f"Row set at index {i} is singular over GF(2).")
    n = len(arr)
    X = np.zeros((n, 512), dtype=np.float64)
    row_idx = np.arange(n)[:, None]
    np.add.at(X, (row_idx, arr), 1.0 / 8.0)
    for j in range(8):
        for k in range(j + 1, 8):
            xor_col = 256 + (arr[:, j] ^ arr[:, k])
            np.add.at(X, (np.arange(n), xor_col), 1.0 / 28.0)
    return X


def _fit_ridge(X: np.ndarray, y: np.ndarray, alpha: float) -> tuple[np.ndarray, float]:
    """Closed-form centered Ridge regression matching sklearn.linear_model.Ridge."""
    x_mean = X.mean(axis=0)
    y_mean = float(y.mean())
    Xc = X - x_mean
    yc = y - y_mean
    d = X.shape[1]
    A = Xc.T @ Xc
    A[np.diag_indices(d)] += alpha
    w = np.linalg.solve(A, Xc.T @ yc)
    b = y_mean - float(x_mean @ w)
    return w, b


class SpectralMultiOutputSurrogate:
    """Multi-output surrogate with exact Ridge for additive metrics and RBF Kernel Ridge
    for expensive non-additive cryptographic targets (TO, MTO, SAC_MaxDev).

    Serialized as pure NumPy `.npz` (zero pickle/joblib fragility across Python versions).
    """

    def __init__(
        self,
        alpha_linear: float = 1e-4,
        alpha_kernel: float = 1e-2,
        gamma: float = 4.0,
        max_kernel_basis: int = 800,
    ):
        self.alpha_linear = float(alpha_linear)
        self.alpha_kernel = float(alpha_kernel)
        self.gamma = float(gamma)
        self.max_kernel_basis = int(max_kernel_basis)

        self.linear_weights: dict[str, np.ndarray] = {}
        self.linear_intercepts: dict[str, float] = {}
        self.kernel_X: np.ndarray | None = None
        self.kernel_dual: dict[str, np.ndarray] = {}
        self.kernel_y_mean: dict[str, float] = {}
        self.targets_: list[str] = []

    def _rbf_kernel(self, A: np.ndarray, B: np.ndarray) -> np.ndarray:
        a2 = np.sum(A * A, axis=1, keepdims=True)
        b2 = np.sum(B * B, axis=1, keepdims=True).T
        sq_dist = np.maximum(0.0, a2 + b2 - 2.0 * (A @ B.T))
        return np.exp(-self.gamma * sq_dist)

    def fit(self, X: np.ndarray, y_df: pd.DataFrame) -> "SpectralMultiOutputSurrogate":
        X = np.asarray(X, dtype=np.float64)
        self.targets_ = [c for c in SURROGATE_TARGETS if c in y_df.columns]

        for col in self.targets_:
            if col in ADDITIVE_TARGETS:
                w, b = _fit_ridge(X, y_df[col].to_numpy(dtype=np.float64), self.alpha_linear)
                self.linear_weights[col] = w
                self.linear_intercepts[col] = b

        nl_cols = [c for c in self.targets_ if c in NONLINEAR_TARGETS]
        if nl_cols:
            # Cap kernel basis size so inference stays sub-millisecond on large archives
            if len(X) > self.max_kernel_basis:
                idx = np.linspace(0, len(X) - 1, self.max_kernel_basis, dtype=int)
                Xk = X[idx]
            else:
                idx = np.arange(len(X))
                Xk = X
            self.kernel_X = Xk.copy()
            K = self._rbf_kernel(Xk, Xk)
            K[np.diag_indices(len(Xk))] += self.alpha_kernel
            for col in nl_cols:
                yk = y_df[col].to_numpy(dtype=np.float64)[idx]
                ym = float(yk.mean())
                dual = np.linalg.solve(K, yk - ym)
                self.kernel_dual[col] = dual
                self.kernel_y_mean[col] = ym
        return self

    def predict(self, X: np.ndarray) -> pd.DataFrame:
        X = np.asarray(X, dtype=np.float64)
        if X.ndim == 1:
            X = X.reshape(1, -1)
        out: dict[str, np.ndarray] = {}
        for col, w in self.linear_weights.items():
            out[col] = X @ w + self.linear_intercepts[col]
        if self.kernel_X is not None and self.kernel_dual:
            K_pred = self._rbf_kernel(X, self.kernel_X)
            for col, dual in self.kernel_dual.items():
                out[col] = K_pred @ dual + self.kernel_y_mean[col]
        if "SAC_mean" in out and "BIC_SAC_mean" in out:
            out["Nilai_S"] = (np.abs(out["SAC_mean"] - 0.5) + np.abs(out["BIC_SAC_mean"] - 0.5)) / 2.0
        return pd.DataFrame(out)

    def predict_rows(self, rows: Sequence[int], validate_invertible: bool = True) -> dict[str, float]:
        x = spectral_row_xor_features(rows, validate_invertible=validate_invertible)
        df = self.predict(x)
        return {col: float(df[col].iloc[0]) for col in df.columns}

    def save_npz(self, path: str | Path) -> None:
        payload: dict[str, np.ndarray] = {
            "meta_params": np.array([self.alpha_linear, self.alpha_kernel, self.gamma, self.max_kernel_basis], dtype=np.float64),
            "targets": np.array(self.targets_, dtype="U64"),
        }
        for col, w in self.linear_weights.items():
            payload[f"lin_w__{col}"] = w
            payload[f"lin_b__{col}"] = np.array([self.linear_intercepts[col]], dtype=np.float64)
        if self.kernel_X is not None and self.kernel_dual:
            payload["kernel_X"] = self.kernel_X.astype(np.float32)
            for col, dual in self.kernel_dual.items():
                payload[f"ker_dual__{col}"] = dual
                payload[f"ker_ym__{col}"] = np.array([self.kernel_y_mean[col]], dtype=np.float64)
        np.savez_compressed(path, **payload)

    @classmethod
    def load_npz(cls, path: str | Path) -> "SpectralMultiOutputSurrogate":
        data = np.load(path, allow_pickle=False)
        alpha_lin, alpha_ker, gamma, max_kb = data["meta_params"]
        obj = cls(
            alpha_linear=float(alpha_lin),
            alpha_kernel=float(alpha_ker),
            gamma=float(gamma),
            max_kernel_basis=int(max_kb),
        )
        obj.targets_ = [str(t) for t in data["targets"]]
        for col in obj.targets_:
            if f"lin_w__{col}" in data:
                obj.linear_weights[col] = data[f"lin_w__{col}"].astype(np.float64)
                obj.linear_intercepts[col] = float(data[f"lin_b__{col}"][0])
            if f"ker_dual__{col}" in data:
                obj.kernel_dual[col] = data[f"ker_dual__{col}"].astype(np.float64)
                obj.kernel_y_mean[col] = float(data[f"ker_ym__{col}"][0])
        if "kernel_X" in data:
            obj.kernel_X = data["kernel_X"].astype(np.float64)
        return obj
