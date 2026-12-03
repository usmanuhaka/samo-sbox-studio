"""Reproducible end-to-end research pipeline for SAMO-SBox.

Generates ALL verified artifacts in `research_outputs/` and `assets/`:
1. Organic SAMO-SBox active multi-objective search (zero hardcoded champions)
2. Multi-seed reproducibility study (5 seeds)
3. ML Feature Representation Ablation (Raw 64-bit vs Raw 256-byte vs Spectral Row-XOR 512-dim)
   across BOTH additive targets AND non-additive expensive targets (MTO, SAC_MaxDev)
4. 28-metric Cryptographic Audit (all literature S-boxes + organic SAMO-1 & SAMO-2)
5. Multi-trial Image Encryption Security Evaluation on authentic `baboon24.bmp` (NO synthetic fallback!)
6. Pickle-free `assets/pretrained_bundle.npz` + `assets/bundle_metadata.json` for Streamlit Cloud
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from samo_core import (
    AES_SBOX,
    ALAMSYAH_2023_SBOX1,
    REFERENCE_SBOXES,
    SBOX44,
    SINGLE_OBJ_GA_SBOX,
    SpectralMultiOutputSurrogate,
    adjacent_correlations,
    evaluate_exact,
    evaluate_image_security,
    histogram_chi_square,
    inverse_sbox,
    key_sensitivity_test,
    local_shannon_entropy,
    make_sbox_from_rows,
    occlusion_attack,
    reduced_round_avalanche,
    run_samo_search,
    salt_pepper_noise_attack,
    sample_invertible_k,
    shannon_entropy,
    spectral_row_xor_batch,
    wu2011_critical_values,
)
from samo_core.optimizer import evaluate_oracle_targets


def _spearman_np(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    rt = pd.Series(y_true).rank().to_numpy(dtype=np.float64)
    rp = pd.Series(y_pred).rank().to_numpy(dtype=np.float64)
    if np.std(rt) == 0 or np.std(rp) == 0:
        return 0.0
    return float(np.corrcoef(rt, rp)[0, 1])


def _r2_np(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0


def run_ablation(seed: int = 2026, n_samples: int = 1200) -> pd.DataFrame:
    """Compare Raw 64-bit, Raw 256-byte, and Spectral Row-XOR 512-dim on additive & non-additive targets."""
    print(f"\n[1/5] Running ML Feature Representation Ablation ({n_samples} invertible matrices)...")
    rng = np.random.default_rng(123)
    K_list = [sample_invertible_k(rng) for _ in range(n_samples)]
    X_64 = np.array([[(r >> b) & 1 for r in k for b in range(8)] for k in K_list], dtype=np.float64)
    X_256 = np.array([make_sbox_from_rows(k, 0x63) / 255.0 for k in K_list], dtype=np.float64)
    X_512 = spectral_row_xor_batch(K_list)

    # Evaluate exact oracle including expensive non-additive Modified Transparency Order!
    t0 = time.perf_counter()
    y_df = pd.DataFrame([evaluate_oracle_targets(k, include_to=True) for k in K_list])
    print(f"      Oracle evaluated {n_samples} matrices (incl. TO & MTO) in {time.perf_counter() - t0:.2f}s")

    idx = np.arange(n_samples)
    rng_split = np.random.default_rng(seed)
    rng_split.shuffle(idx)
    n_tr = int(0.8 * n_samples)
    tr, te = idx[:n_tr], idx[n_tr:]

    rows = []
    reps = [
        ("1. Raw 64-Bit Matrix K", X_64),
        ("2. Raw 256-Byte S-Box LUT", X_256),
        ("3. Spectral Row-XOR (512-Dim, Proposed)", X_512),
    ]

    # Try sklearn baselines if available, always include our closed-form Ridge + RBF Kernel Ridge
    has_sklearn = False
    try:
        from sklearn.ensemble import RandomForestRegressor
        from sklearn.neighbors import KNeighborsRegressor
        from sklearn.svm import LinearSVR

        has_sklearn = True
    except ImportError:
        pass

    for rep_name, X_mat in reps:
        Xtr, Xte = X_mat[tr], X_mat[te]

        # Pure-NumPy Ridge (additive) + RBF Kernel Ridge (non-additive)
        t_s = time.perf_counter()
        from samo_core.surrogate import _fit_ridge

        w_sac, b_sac = _fit_ridge(Xtr, y_df["SAC_mean"].iloc[tr].to_numpy(), 1e-4)
        w_bic, b_bic = _fit_ridge(Xtr, y_df["BIC_SAC_mean"].iloc[tr].to_numpy(), 1e-4)
        w_mad, b_mad = _fit_ridge(Xtr, y_df["sac_deviation"].iloc[tr].to_numpy(), 1e-4)
        p_sac = Xte @ w_sac + b_sac
        p_bic = Xte @ w_bic + b_bic
        p_s = (np.abs(p_sac - 0.5) + np.abs(p_bic - 0.5)) / 2.0
        p_mad = Xte @ w_mad + b_mad

        # RBF Kernel Ridge for non-additive targets (MTO & SAC_MaxDev)
        gamma = 4.0 if Xtr.shape[1] == 512 else (1.0 / Xtr.shape[1])
        a2 = np.sum(Xtr * Xtr, axis=1, keepdims=True)
        K_tr = np.exp(-gamma * np.maximum(0.0, a2 + a2.T - 2.0 * (Xtr @ Xtr.T)))
        K_tr[np.diag_indices(len(Xtr))] += 1e-2
        b2 = np.sum(Xte * Xte, axis=1, keepdims=True)
        K_te = np.exp(-gamma * np.maximum(0.0, b2 + a2.T - 2.0 * (Xte @ Xtr.T)))

        y_mto_tr = y_df["modified_transparency_order"].iloc[tr].to_numpy()
        y_mto_te = y_df["modified_transparency_order"].iloc[te].to_numpy()
        ym = float(y_mto_tr.mean())
        dual_mto = np.linalg.solve(K_tr, y_mto_tr - ym)
        p_mto = K_te @ dual_mto + ym

        y_max_tr = y_df["sac_max_deviation"].iloc[tr].to_numpy()
        y_max_te = y_df["sac_max_deviation"].iloc[te].to_numpy()
        ymax_m = float(y_max_tr.mean())
        dual_max = np.linalg.solve(K_tr, y_max_tr - ymax_m)
        p_max = K_te @ dual_max + ymax_m

        rows.append({
            "Representasi Fitur": rep_name,
            "Model ML": "SAMO Hybrid Surrogate (Ridge + RBF-KRR)",
            "R2 (Nilai S)": _r2_np(y_df["Nilai_S"].iloc[te].to_numpy(), p_s),
            "Spearman (Nilai S)": _spearman_np(y_df["Nilai_S"].iloc[te].to_numpy(), p_s),
            "R2 (SAC_MAD)": _r2_np(y_df["sac_deviation"].iloc[te].to_numpy(), p_mad),
            "Spearman (SAC_MAD)": _spearman_np(y_df["sac_deviation"].iloc[te].to_numpy(), p_mad),
            "R2 (SAC_MaxDev)": _r2_np(y_max_te, p_max),
            "Spearman (SAC_MaxDev)": _spearman_np(y_max_te, p_max),
            "R2 (Modified_TO)": _r2_np(y_mto_te, p_mto),
            "Spearman (Modified_TO)": _spearman_np(y_mto_te, p_mto),
            "Waktu Latih (detik)": time.perf_counter() - t_s,
        })

        if has_sklearn:
            for m_name, maker in [
                ("KNN (k=15)", lambda: KNeighborsRegressor(n_neighbors=15)),
                ("Random Forest", lambda: RandomForestRegressor(n_estimators=60, max_depth=12, random_state=seed, n_jobs=-1)),
                ("Linear SVR", lambda: LinearSVR(C=1.0, epsilon=1e-6, max_iter=4000, random_state=seed)),
            ]:
                t_s = time.perf_counter()
                ms = maker().fit(Xtr, y_df["SAC_mean"].iloc[tr].to_numpy())
                mb = maker().fit(Xtr, y_df["BIC_SAC_mean"].iloc[tr].to_numpy())
                mm = maker().fit(Xtr, y_df["sac_deviation"].iloc[tr].to_numpy())
                mx = maker().fit(Xtr, y_max_tr)
                mt = maker().fit(Xtr, y_mto_tr)
                ps = (np.abs(ms.predict(Xte) - 0.5) + np.abs(mb.predict(Xte) - 0.5)) / 2.0
                rows.append({
                    "Representasi Fitur": rep_name,
                    "Model ML": m_name,
                    "R2 (Nilai S)": _r2_np(y_df["Nilai_S"].iloc[te].to_numpy(), ps),
                    "Spearman (Nilai S)": _spearman_np(y_df["Nilai_S"].iloc[te].to_numpy(), ps),
                    "R2 (SAC_MAD)": _r2_np(y_df["sac_deviation"].iloc[te].to_numpy(), mm.predict(Xte)),
                    "Spearman (SAC_MAD)": _spearman_np(y_df["sac_deviation"].iloc[te].to_numpy(), mm.predict(Xte)),
                    "R2 (SAC_MaxDev)": _r2_np(y_max_te, mx.predict(Xte)),
                    "Spearman (SAC_MaxDev)": _spearman_np(y_max_te, mx.predict(Xte)),
                    "R2 (Modified_TO)": _r2_np(y_mto_te, mt.predict(Xte)),
                    "Spearman (Modified_TO)": _spearman_np(y_mto_te, mt.predict(Xte)),
                    "Waktu Latih (detik)": time.perf_counter() - t_s,
                })

    df = pd.DataFrame(rows)
    print(df[["Representasi Fitur", "Model ML", "Spearman (Nilai S)", "R2 (SAC_MAD)", "Spearman (Modified_TO)"]].round(4).to_string(index=False))
    return df


def main() -> None:
    out_dir = ROOT / "research_outputs"
    assets_dir = ROOT / "assets"
    out_dir.mkdir(parents=True, exist_ok=True)
    assets_dir.mkdir(parents=True, exist_ok=True)

    # Strict check: authentic baboon24.bmp MUST exist (no silent synthetic fallback!)
    baboon_path = ROOT / "baboon24.bmp"
    if not baboon_path.exists():
        raise FileNotFoundError(f"Authentic Mandrill dataset missing at {baboon_path}")
    img = Image.open(baboon_path)
    img_rgb = np.array(img.convert("RGB"), dtype=np.uint8)
    img_gray = np.array(img.convert("L"), dtype=np.uint8)
    print(f"Loaded authentic Mandrill/Baboon image: {baboon_path.name} | RGB={img_rgb.shape} | Gray={img_gray.shape}")

    # 1. ML Feature Ablation
    ablation_df = run_ablation(seed=2026, n_samples=1000)
    ablation_df.to_csv(out_dir / "ml_feature_representation_ablation.csv", index=False)

    # 2. Organic SAMO-SBox Primary Run (ZERO hardcoded champions!)
    print("\n[2/5] Running Organic SAMO-SBox Primary Search (seed=2026)...")
    primary = run_samo_search(
        seed=2026,
        n_init=600,
        n_generations=15,
        population_size=56,
        pool_candidates=700,
        active_batch=24,
        include_to=True,
    )
    print(
        f"      Done in {primary['elapsed_sec']:.2f}s | Exact oracle evals={primary['total_exact_evals']} | "
        f"S=0 found={int(primary['history']['S_zero_candidates_found'].iloc[-1])}"
    )
    primary["history"].to_csv(out_dir / "search_history.csv", index=False)

    # 3. Multi-Seed Reproducibility Study (5 independent seeds, n_init > 512 dims)
    print("\n[3/5] Running Multi-Seed Reproducibility Benchmark (seeds 101..105)...")
    seed_rows = []
    for sd in (101, 102, 103, 104, 105):
        r = run_samo_search(
            seed=sd,
            n_init=560,
            n_generations=10,
            population_size=48,
            pool_candidates=500,
            active_batch=20,
            include_to=True,
        )
        m1 = evaluate_exact(r["sbox_samo1"], include_bct=False, include_poly=False)
        m2 = evaluate_exact(r["sbox_samo2"], include_bct=False, include_poly=False)
        seed_rows.append({
            "seed": sd,
            "total_exact_evals": r["total_exact_evals"],
            "elapsed_sec": round(r["elapsed_sec"], 2),
            "S_zero_found": int(r["history"]["S_zero_candidates_found"].iloc[-1]),
            "SAMO1_Nilai_S": m1["Nilai_S"],
            "SAMO1_SAC_MAD": m1["sac_deviation"],
            "SAMO1_BIC_Pair_MAD": m1["bic_sac_deviation"],
            "SAMO1_MTO": m1["modified_transparency_order"],
            "SAMO1_FP": m1["fixed_points"],
            "SAMO1_OFP": m1["opposite_fixed_points"],
            "SAMO1_MaxCycle": m1["max_cycle_length"],
            "SAMO2_SAC_MAD": m2["sac_deviation"],
            "SAMO2_SAC_MaxDev": m2["sac_max_deviation"],
        })
    repro_df = pd.DataFrame(seed_rows)
    repro_df.to_csv(out_dir / "multiseed_reproducibility.csv", index=False)
    print(repro_df.round(6).to_string(index=False))

    # 4. Complete 28-Metric Cryptographic Audit
    print("\n[4/5] Running Complete 28-Metric Cryptographic Audit...")
    all_sboxes = {
        **REFERENCE_SBOXES,
        "Proposed SAMO-1 (Organic Pareto Champion)": primary["sbox_samo1"],
        "Proposed SAMO-2 (Organic Low-SAC Extreme)": primary["sbox_samo2"],
    }
    comp_rows = []
    for name, sb in all_sboxes.items():
        m = evaluate_exact(sb, include_bct=True, include_poly=True)
        comp_rows.append({"S-box": name, **m})
    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(out_dir / "final_cryptographic_comparison_all_sboxes.csv", index=False)
    print(
        comp_df[[
            "S-box", "min_component_nl", "min_coordinate_nl", "Nilai_S",
            "sac_deviation", "sac_max_deviation", "bic_sac_deviation",
            "transparency_order", "modified_transparency_order",
            "poly_terms_gf256", "fixed_points", "opposite_fixed_points", "max_cycle_length",
        ]].round(6).to_string(index=False)
    )

    # 5. Authentic Mandrill Image Security Evaluation (Single + Multi-Trial 10 Keys + Reduced-Round)
    print("\n[5/5] Running Authentic Mandrill (`baboon24.bmp`) Security Evaluation & Multi-Trial Stats...")
    eval_configs = [
        ("AES (FIPS 197)", AES_SBOX),
        ("Alamsyah et al. (2023) S-box1", ALAMSYAH_2023_SBOX1),
        ("Alamsyah et al. (2025) S-box44", SBOX44),
        ("Single-Objective GA (Baseline)", SINGLE_OBJ_GA_SBOX),
        ("Proposed SAMO-1 (Ours)", primary["sbox_samo1"]),
        ("Proposed SAMO-2 (Ours)", primary["sbox_samo2"]),
    ]

    plain_chi2, plain_p, plain_pass = histogram_chi_square(img_gray)
    plain_lse_m, plain_lse_s = local_shannon_entropy(img_gray)
    plain_corr = adjacent_correlations(img_gray)
    img_rows = [{
        "Konfigurasi Cipher": "Citra Asli Mandrill (Plain)",
        "Entropi RGB": shannon_entropy(img_rgb),
        "Entropi Gray": shannon_entropy(img_gray),
        "Local Entropy Mean": plain_lse_m,
        "Chi-Square Gray": plain_chi2,
        "Chi-Square p-value": plain_p,
        "Chi2 Pass (a=0.05)": plain_pass,
        "Korelasi H": plain_corr["horizontal"],
        "Korelasi V": plain_corr["vertical"],
        "Korelasi D": plain_corr["diagonal"],
        "NPCR Fixed-IV (%)": np.nan,
        "UACI Fixed-IV (%)": np.nan,
        "NPCR Dynamic-IV (%)": np.nan,
        "UACI Dynamic-IV (%)": np.nan,
        "MSE Dekripsi": 0.0,
        "PSNR Dekripsi (dB)": float("inf"),
    }]

    exp_key = b"ResearchKey-2026"
    fixed_iv = bytes(range(16))
    for label, sb in eval_configs:
        res = evaluate_image_security(img_rgb, img_gray, exp_key, sb, mode="CBC", fixed_iv=fixed_iv)
        img_rows.append({
            "Konfigurasi Cipher": label,
            "Entropi RGB": res["entropy_rgb"],
            "Entropi Gray": res["entropy_gray"],
            "Local Entropy Mean": res["local_entropy_mean"],
            "Chi-Square Gray": res["chi2_gray"],
            "Chi-Square p-value": res["chi2_pvalue"],
            "Chi2 Pass (a=0.05)": res["chi2_pass_005"],
            "Korelasi H": res["corr_h"],
            "Korelasi V": res["corr_v"],
            "Korelasi D": res["corr_d"],
            "NPCR Fixed-IV (%)": res["npcr_fixed_iv"],
            "UACI Fixed-IV (%)": res["uaci_fixed_iv"],
            "NPCR Dynamic-IV (%)": res["npcr_dynamic_iv"],
            "UACI Dynamic-IV (%)": res["uaci_dynamic_iv"],
            "MSE Dekripsi": res["mse_decrypt"],
            "PSNR Dekripsi (dB)": res["psnr_decrypt"],
        })
        if label == "Proposed SAMO-1 (Ours)":
            Image.fromarray(res["cipher_rgb"]).save(out_dir / "mandrill_cipher_samo1.png")
            Image.fromarray(res["decrypted_rgb"]).save(out_dir / "mandrill_decrypted_samo1.png")

    img_df = pd.DataFrame(img_rows)
    img_df.to_csv(out_dir / "image_encryption_comparison.csv", index=False)
    print(img_df[["Konfigurasi Cipher", "Entropi Gray", "Chi-Square Gray", "NPCR Fixed-IV (%)", "UACI Fixed-IV (%)"]].round(4).to_string(index=False))

    # Multi-trial (10 random keys in fast vectorized CTR mode) for statistical rigor (Mean +/- Std + Wu-2011 pass rate)
    trial_rows = []
    rng_k = np.random.default_rng(2026)
    keys_10 = [rng_k.bytes(16) for _ in range(10)]
    wu05 = wu2011_critical_values(512, 512, alpha=0.05)
    for label, sb in eval_configs:
        ents, chi2s, npcrs, uacis, npcr_ok, uaci_ok = [], [], [], [], 0, 0
        for tk in keys_10:
            r = evaluate_image_security(img_rgb, img_gray, tk, sb, mode="CTR", fixed_iv=fixed_iv)
            ents.append(r["entropy_gray"])
            chi2s.append(r["chi2_gray"])
            npcrs.append(r["npcr_dynamic_iv"])
            uacis.append(r["uaci_dynamic_iv"])
            if r["npcr_dynamic_iv"] >= wu05["npcr_min_pass"]:
                npcr_ok += 1
            if wu05["uaci_min_pass"] <= r["uaci_dynamic_iv"] <= wu05["uaci_max_pass"]:
                uaci_ok += 1
        trial_rows.append({
            "S-box": label,
            "Trials": len(keys_10),
            "Entropy_Mean": float(np.mean(ents)),
            "Entropy_Std": float(np.std(ents)),
            "Chi2_Mean": float(np.mean(chi2s)),
            "Chi2_Std": float(np.std(chi2s)),
            "NPCR_Mean": float(np.mean(npcrs)),
            "NPCR_Std": float(np.std(npcrs)),
            "NPCR_PassRate": f"{npcr_ok}/{len(keys_10)}",
            "UACI_Mean": float(np.mean(uacis)),
            "UACI_Std": float(np.std(uacis)),
            "UACI_PassRate": f"{uaci_ok}/{len(keys_10)}",
        })
    multitrial_df = pd.DataFrame(trial_rows)
    multitrial_df.to_csv(out_dir / "image_multitrial_stats.csv", index=False)

    # Reduced-round 1R & 2R Avalanche test (exposes S-box SAC uniformity causally!)
    rr_rows = []
    for label, sb in eval_configs:
        for rnd in (1, 2, 10):
            rr = reduced_round_avalanche(sb, rounds=rnd, n_samples=2048, seed=2026)
            rr_rows.append({"S-box": label, **rr})
    rr_df = pd.DataFrame(rr_rows)
    rr_df.to_csv(out_dir / "reduced_round_avalanche.csv", index=False)

    # Key Sensitivity + Occlusion + Noise Robustness on Proposed SAMO-1
    ks_res = key_sensitivity_test(img_rgb, exp_key, primary["sbox_samo1"], mode="CTR")
    occ_res = occlusion_attack(img_rgb, exp_key, primary["sbox_samo1"], crop_fraction=0.25, mode="CTR")
    sp_res = salt_pepper_noise_attack(img_rgb, exp_key, primary["sbox_samo1"], density=0.05, mode="CTR")

    # Export pickle-free pretrained bundle for Streamlit Cloud!
    primary["surrogate"].save_npz(assets_dir / "surrogate_weights.npz")
    s1 = primary["sbox_samo1"].astype(np.uint8)
    s2 = primary["sbox_samo2"].astype(np.uint8)
    np.savez_compressed(
        assets_dir / "pretrained_sboxes.npz",
        samo1=s1,
        inv_samo1=inverse_sbox(s1),
        k_samo1=np.array(primary["k_samo1"], dtype=np.uint8),
        samo2=s2,
        inv_samo2=inverse_sbox(s2),
        k_samo2=np.array(primary["k_samo2"], dtype=np.uint8),
    )

    meta = {
        "method": "SAMO-SBox (Organic Spectral Row-XOR Hybrid Surrogate + GL(8,GF(2)) Active Pareto Memetic Search + S8 Cycle Optimizer)",
        "seed": 2026,
        "total_exact_evals": int(primary["total_exact_evals"]),
        "dataset": "baboon24.bmp (512x512 24-bit RGB Mandrill/Baboon)",
        "constant_C_hex": "0x63",
        "irreducible_polynomial": "x^8 + x^4 + x^3 + x + 1 (0x11B)",
        "samo1_k_rows_lsb_to_msb": primary["k_samo1"],
        "samo2_k_rows_lsb_to_msb": primary["k_samo2"],
        "samo1_sha256": hashlib.sha256(s1.tobytes()).hexdigest(),
        "samo2_sha256": hashlib.sha256(s2.tobytes()).hexdigest(),
        "serialization": "NumPy .npz (pickle-free, cross-version safe)",
        "robustness_samo1_ctr": {
            "key_sensitivity_npcr": round(ks_res["key_npcr"], 4),
            "key_sensitivity_uaci": round(ks_res["key_uaci"], 4),
            "wrong_key_psnr_db": round(ks_res["wrong_key_psnr"], 4),
            "occlusion_25pct_psnr_db": round(occ_res["psnr_recovered"], 4),
            "salt_pepper_5pct_psnr_db": round(sp_res["psnr_recovered"], 4),
        },
        "warning": "Research prototype for academic evaluation; use vetted libraries (AES-GCM/ChaCha20-Poly1305) for production data.",
    }
    (assets_dir / "bundle_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    (out_dir / "experiment_config.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    # Also save CSV decimal tables of organic SAMO-1 and SAMO-2
    pd.DataFrame(s1.reshape(16, 16)).to_csv(out_dir / "proposed_sbox_samo1_decimal.csv", index=False)
    pd.DataFrame(s2.reshape(16, 16)).to_csv(out_dir / "proposed_sbox_samo2_decimal.csv", index=False)

    print("\nALL RESEARCH ARTIFACTS & DEPLOY BUNDLE GENERATED SUCCESSFULLY!")
    print("  SAMO-1 SHA-256:", meta["samo1_sha256"])
    print("  SAMO-2 SHA-256:", meta["samo2_sha256"])


if __name__ == "__main__":
    main()
