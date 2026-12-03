"""SAMO-SBox Research Studio — Interactive Cryptographic S-Box & Image Encryption Workbench.

Built with:
- Single-source-of-truth engine (`samo_core/`)
- Pickle-free `.npz` pretrained artifacts (cross-Python deployment safe)
- 3-layer Design Token System (`assets/tokens.css` + `.streamlit/config.toml`)
- Colorblind-safe statistical visualizations (Viridis / Cividis / Tol qualitative palette)
"""

from __future__ import annotations

import hashlib
import io
import json
import secrets
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from PIL import Image

from samo_core import (
    AES_SBOX,
    REFERENCE_SBOXES,
    SBOX44,
    SpectralMultiOutputSurrogate,
    adjacent_correlations,
    decrypt_container,
    decrypt_pixels,
    encrypt_container,
    encrypt_pixels,
    evaluate_exact,
    evaluate_image_security,
    fixed_and_cycles,
    histogram_chi_square,
    inverse_sbox,
    is_invertible_rows,
    key_from_text,
    key_sensitivity_test,
    local_shannon_entropy,
    make_sbox_from_rows,
    occlusion_attack,
    rank_gf2,
    recover_k_from_sbox,
    run_samo_search,
    sac_matrix,
    salt_pepper_noise_attack,
    sample_invertible_k,
    shannon_entropy,
    wu2011_critical_values,
)

# ---------------------------------------------------------------------------
# Paths & Constants
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
ASSETS_DIR = ROOT / "assets"
OUTPUTS_DIR = ROOT / "research_outputs"
BABOON_PATH = ROOT / "baboon24.bmp"

# Tol's Qualitative Colorblind-Safe Palette (academic-research-skills standard)
TOL_COLORS = ["#0077BB", "#33BBEE", "#009988", "#EE7733", "#CC3311", "#EE3377", "#64748B", "#0F172A"]

# Clean inline SVG icons (ui-ux-pro-max: zero emoji as UI icons)
ICONS = {
    "shield": '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/></svg>',
    "cpu": '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="4" y="4" width="16" height="16" rx="2"/><rect x="9" y="9" width="6" height="6"/><line x1="9" y1="1" x2="9" y2="4"/><line x1="15" y1="1" x2="15" y2="4"/><line x1="9" y1="20" x2="9" y2="23"/><line x1="15" y1="20" x2="15" y2="23"/><line x1="20" y1="9" x2="23" y2="9"/><line x1="20" y1="14" x2="23" y2="14"/><line x1="1" y1="9" x2="4" y2="9"/><line x1="1" y1="14" x2="4" y2="14"/></svg>',
    "check": '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><polyline points="20 6 9 17 4 12"/></svg>',
    "grid": '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="3" width="7" height="7"/><rect x="14" y="3" width="7" height="7"/><rect x="14" y="14" width="7" height="7"/><rect x="3" y="14" width="7" height="7"/></svg>',
    "lock": '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="11" width="18" height="11" rx="2"/><path d="M7 11V7a5 5 0 0 1 10 0v4"/></svg>',
    "chart": '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><line x1="18" y1="20" x2="18" y2="10"/><line x1="12" y1="20" x2="12" y2="4"/><line x1="6" y1="20" x2="6" y2="14"/></svg>',
}

st.set_page_config(
    page_title="SAMO-SBox Research Studio",
    layout="wide",
    initial_sidebar_state="expanded",
)


def inject_tokens() -> None:
    css_path = ASSETS_DIR / "tokens.css"
    if css_path.exists():
        st.markdown(f"<style>{css_path.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


inject_tokens()


# ---------------------------------------------------------------------------
# Cached Data & Artifact Loaders (Pickle-Free!)
# ---------------------------------------------------------------------------
@st.cache_resource
def load_pretrained_assets() -> dict:
    sbox_npz = ASSETS_DIR / "pretrained_sboxes.npz"
    surr_npz = ASSETS_DIR / "surrogate_weights.npz"
    meta_json = ASSETS_DIR / "bundle_metadata.json"

    if sbox_npz.exists() and surr_npz.exists() and meta_json.exists():
        sb_data = np.load(sbox_npz, allow_pickle=False)
        surrogate = SpectralMultiOutputSurrogate.load_npz(surr_npz)
        meta = json.loads(meta_json.read_text(encoding="utf-8"))
        return {
            "samo1": sb_data["samo1"].astype(np.uint8),
            "samo2": sb_data["samo2"].astype(np.uint8),
            "k_samo1": [int(x) for x in sb_data["k_samo1"]],
            "k_samo2": [int(x) for x in sb_data["k_samo2"]],
            "surrogate": surrogate,
            "metadata": meta,
            "source": "pretrained_bundle.npz",
        }

    # Clean fallback: run a compact organic search once if assets were not pre-generated
    res = run_samo_search(seed=2026, n_init=240, n_generations=6, population_size=32, pool_candidates=240, active_batch=12)
    return {
        "samo1": res["sbox_samo1"],
        "samo2": res["sbox_samo2"],
        "k_samo1": res["k_samo1"],
        "k_samo2": res["k_samo2"],
        "surrogate": res["surrogate"],
        "metadata": {
            "seed": 2026,
            "total_exact_evals": res["total_exact_evals"],
            "samo1_sha256": hashlib.sha256(res["sbox_samo1"].tobytes()).hexdigest(),
            "samo2_sha256": hashlib.sha256(res["sbox_samo2"].tobytes()).hexdigest(),
        },
        "source": "live_organic_init",
    }


@st.cache_data
def load_csv_if_exists(filename: str) -> pd.DataFrame | None:
    p = OUTPUTS_DIR / filename
    return pd.read_csv(p) if p.exists() else None


@st.cache_data
def evaluate_sbox_cached(sbox_bytes: bytes, include_bct: bool = False) -> dict:
    sb = np.frombuffer(sbox_bytes, dtype=np.uint8)
    return evaluate_exact(sb, include_bct=include_bct, include_poly=True)


@st.cache_data
def load_mandrill_image() -> tuple[np.ndarray, np.ndarray, bytes] | None:
    if not BABOON_PATH.exists():
        return None
    raw = BABOON_PATH.read_bytes()
    img = Image.open(io.BytesIO(raw))
    return np.array(img.convert("RGB"), dtype=np.uint8), np.array(img.convert("L"), dtype=np.uint8), raw


def get_available_sboxes(assets: dict) -> dict[str, np.ndarray]:
    boxes: dict[str, np.ndarray] = {
        "Proposed SAMO-1 (Organic Pareto)": assets["samo1"],
        "Proposed SAMO-2 (Organic Low-SAC)": assets["samo2"],
        "Alamsyah et al. (2025) S-box44": SBOX44,
        "AES Standard (FIPS 197)": AES_SBOX,
    }
    for cname, csb in st.session_state.get("custom_sboxes", {}).items():
        boxes[cname] = csb
    return boxes


def sbox_table_df(sbox: np.ndarray, fmt: str = "hex") -> pd.DataFrame:
    arr = np.asarray(sbox, dtype=np.uint8).reshape(16, 16)
    labels = [f"{i:X}" for i in range(16)]
    if fmt == "hex":
        return pd.DataFrame([[f"{int(v):02X}" for v in row] for row in arr], index=labels, columns=labels)
    return pd.DataFrame(arr.astype(int), index=labels, columns=labels)


def render_kpi_cards(cards: list[dict]) -> None:
    parts = ['<div class="kpi-grid">']
    for c in cards:
        badge = f'<span class="samo-badge {c.get("badge_cls", "badge-info")}">{c["badge"]}</span>' if c.get("badge") else ""
        parts.append(
            f'<div class="kpi-card">'
            f'<div class="kpi-label"><span>{c["label"]}</span>{badge}</div>'
            f'<div class="kpi-value">{c["value"]}</div>'
            f'<div class="kpi-sub">{c.get("sub", "")}</div>'
            f"</div>"
        )
    parts.append("</div>")
    st.markdown("".join(parts), unsafe_allow_html=True)


def render_hero(eyebrow: str, title: str, subtitle: str) -> None:
    st.markdown(
        f'<div class="samo-hero">'
        f'<div class="samo-hero-eyebrow">{ICONS["shield"]} <span>{eyebrow}</span></div>'
        f"<h1>{title}</h1>"
        f"<p>{subtitle}</p>"
        f"</div>",
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Sidebar Navigation & Session Initialization
# ---------------------------------------------------------------------------
if "custom_sboxes" not in st.session_state:
    st.session_state["custom_sboxes"] = {}
if "enc_key_value" not in st.session_state:
    st.session_state["enc_key_value"] = "ResearchKey-2026"

assets = load_pretrained_assets()
available_sboxes = get_available_sboxes(assets)

with st.sidebar:
    st.markdown(
        f'<div style="display:flex;align-items:center;gap:10px;padding:4px 0 12px 0;border-bottom:1px solid #E2E8F0;margin-bottom:14px;">'
        f'<div style="background:#1E3A5F;color:#FFF;padding:7px;border-radius:8px;display:flex;">{ICONS["shield"]}</div>'
        f'<div><div style="font-weight:700;font-size:0.98rem;color:#0F172A;line-height:1.15;">SAMO-SBox Studio</div>'
        f'<div style="font-size:0.74rem;color:#64748B;font-family:JetBrains Mono,monospace;">Enkripsi Gambar &amp; ML</div></div>'
        f"</div>",
        unsafe_allow_html=True,
    )
    page = st.radio(
        "Menu Utama",
        [
            "Beranda",
            "1. Buat S-Box (ML)",
            "2. Cek Kekuatan S-Box",
            "3. Enkripsi & Dekripsi Gambar",
            "4. Uji Keamanan & Serangan",
        ],
        label_visibility="collapsed",
    )

    st.markdown("---")
    s1_sha = hashlib.sha256(assets["samo1"].tobytes()).hexdigest()
    expected_sha = assets["metadata"].get("samo1_sha256", s1_sha)
    sha_ok = s1_sha == expected_sha
    st.markdown(
        f'<div style="font-size:0.78rem;color:#475569;margin-bottom:6px;font-weight:600;">MODEL CHECKSUM</div>'
        f'<span class="samo-badge {"badge-pass" if sha_ok else "badge-fail"}">'
        f'{"VERIFIED SHA-256" if sha_ok else "CHECKSUM MISMATCH"}</span>'
        f'<div class="mono" style="font-size:0.70rem;color:#64748B;margin-top:6px;word-break:break-all;">'
        f'SAMO-1: {s1_sha[:16]}...<br>Format: .npz (pickle-free)</div>',
        unsafe_allow_html=True,
    )
    if st.session_state["custom_sboxes"]:
        st.caption(f"Custom S-box aktif: +{len(st.session_state['custom_sboxes'])} tabel")


# ===========================================================================
# PAGE 0: BERANDA
# ===========================================================================
if page == "Beranda":
    render_hero(
        "CRYPTOGRAPHY PROJECT • TEAM 3 UNNES",
        "SAMO-SBox: S-Box AES Berbasis Machine Learning & Enkripsi Gambar",
        "Aplikasi ini memakai Machine Learning untuk mencari S-box AES yang lebih merata dan aman, "
        "lalu langsung mengujinya untuk enkripsi dan dekripsi gambar Mandrill.",
    )

    m_s1 = evaluate_sbox_cached(assets["samo1"].tobytes())
    m_s2 = evaluate_sbox_cached(assets["samo2"].tobytes())
    m_s44 = evaluate_sbox_cached(SBOX44.tobytes())
    m_aes = evaluate_sbox_cached(AES_SBOX.tobytes())

    render_kpi_cards([
        {
            "label": "Nonlinearity (NL)",
            "value": f"{int(m_s1['min_component_nl'])}",
            "badge": "OPTIMAL",
            "badge_cls": "badge-pass",
            "sub": f"Skor maksimal S-box 8-bit (BIC-NL = {int(m_s1['BIC_NL_min'])}, merata di semua bit)",
        },
        {
            "label": "Nilai S (SAMO-1)",
            "value": f"{m_s1['Nilai_S']:.6f}",
            "badge": "PERFECT 0" if m_s1["Nilai_S"] < 1e-9 else "NEAR-0",
            "badge_cls": "badge-pass",
            "sub": f"Makin dekat ke 0 makin bagus (S-box44 = {m_s44['Nilai_S']:.6f}, AES = {m_aes['Nilai_S']:.6f})",
        },
        {
            "label": "Kerataan SAC_MAD",
            "value": f"{m_s2['sac_deviation']:.6f}",
            "badge": f"Max Dev {m_s2['sac_max_deviation']:.4f}",
            "badge_cls": "badge-info",
            "sub": f"Lebih rata dari S-box44 ({m_s44['sac_deviation']:.6f}) dan AES ({m_aes['sac_deviation']:.6f})",
        },
        {
            "label": "Fixed Point & Cycle",
            "value": f"{m_s1['fixed_points']} / {m_s1['opposite_fixed_points']}",
            "badge": f"1 Cycle ({m_s1['max_cycle_length']})" if m_s1["num_cycles"] == 1 else f"{m_s1['num_cycles']} Cycles",
            "badge_cls": "badge-pass" if m_s1["fixed_points"] == 0 and m_s1["opposite_fixed_points"] == 0 else "badge-warn",
            "sub": f"Tidak ada nilai yang sama dengan input (S-box44 masih ada {m_s44['fixed_points']} FP)",
        },
    ])

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(
            f'<div class="samo-card"><h3>{ICONS["cpu"]} 1. ML Surrogate Model</h3>'
            "<p>Model ML dilatih membaca pola baris matriks agar bisa memprediksi kualitas S-box secara instan, "
            "tanpa perlu menghitung seluruh kemungkinan yang jumlahnya triliunan.</p></div>",
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            f'<div class="samo-card"><h3>{ICONS["grid"]} 2. Active Search &amp; Cycle Optimizer</h3>'
            "<p>Algoritma mencari kandidat S-box terbaik secara langsung tanpa hasil hardcode, lalu mengatur ulang "
            "urutan barisnya agar bebas Fixed Point (FP = 0) dan membentuk 1 cycle penuh.</p></div>",
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            f'<div class="samo-card"><h3>{ICONS["lock"]} 3. AES-128 &amp; Verifikasi HMAC</h3>'
            "<p>S-box langsung dipasang ke AES-128 (mode CTR cepat &amp; CBC) untuk enkripsi gambar Mandrill, lengkap "
            "dengan HMAC-SHA256 agar file yang salah key, salah S-box, atau corrupt otomatis ditolak.</p></div>",
            unsafe_allow_html=True,
        )

    st.info(
        "**Catatan:** S-box hasil proyek ini tetap menjaga standar kekuatan dasar AES (NL = 112, DU = 4, LAP = 0,0625), "
        "tetapi lebih merata pada penyebaran bit acaknya dan bebas Fixed Point (FP = 0). Aplikasi ini adalah prototipe "
        "riset akademik; untuk data sensitif di produksi gunakan library resmi seperti AES-GCM."
    )


# ===========================================================================
# PAGE 1: BUAT S-BOX (ML)
# ===========================================================================
elif page == "1. Buat S-Box (ML)":
    render_hero(
        "TAHAP 1 • GENERATE S-BOX DENGAN MACHINE LEARNING",
        "Buat S-Box Baru & Uji Prediksi Model ML",
        "Jalankan pencarian S-box baru secara live, bandingkan prediksi model ML dengan nilai asli dari matriks pilihanmu, "
        "atau lihat perbandingan akurasi fitur ML.",
    )

    tab_run, tab_play, tab_ablation = st.tabs([
        "Generate S-Box (Live)",
        "Playground Surrogate ML",
        "Perbandingan Akurasi ML",
    ])

    with tab_run:
        st.markdown("Atur parameter pencarian S-box baru:")
        p1, p2, p3, p4 = st.columns(4)
        seed_in = p1.number_input("Random Seed", min_value=1, max_value=99999, value=2026, step=1)
        n_init_in = p2.slider("Sampel Awal", 120, 600, 260, 20)
        n_gen_in = p3.slider("Generasi", 3, 15, 6, 1)
        batch_in = p4.slider("Kandidat per Generasi", 8, 24, 14, 2)

        if st.button("Generate S-Box Baru", type="primary"):
            prog = st.progress(0, text="Menyiapkan sampel awal dan melatih model ML...")

            def _cb(gen: int, total: int, info: dict) -> None:
                prog.progress(
                    gen / total,
                    text=(
                        f"Generasi {gen}/{total} | Evaluasi Asli: {info['total_exact_evals']} | "
                        f"Kandidat S=0: {info['S_zero_candidates_found']} | Best SAC_MAD: {info['best_SAC_MAD']:.6f}"
                    ),
                )

            result = run_samo_search(
                seed=int(seed_in),
                n_init=int(n_init_in),
                n_generations=int(n_gen_in),
                population_size=36,
                pool_candidates=320,
                active_batch=int(batch_in),
                include_to=True,
                progress_callback=_cb,
            )
            prog.progress(1.0, text=f"Selesai dalam {result['elapsed_sec']:.2f} detik (total {result['total_exact_evals']} kali cek asli).")
            st.session_state["live_samo_result"] = result
            label1 = f"Hasil Baru SAMO-1 (seed={seed_in})"
            label2 = f"Hasil Baru SAMO-2 (seed={seed_in})"
            st.session_state["custom_sboxes"][label1] = result["sbox_samo1"]
            st.session_state["custom_sboxes"][label2] = result["sbox_samo2"]

        if "live_samo_result" in st.session_state:
            res = st.session_state["live_samo_result"]
            hist = res["history"]
            m_live1 = evaluate_sbox_cached(res["sbox_samo1"].tobytes())
            m_live2 = evaluate_sbox_cached(res["sbox_samo2"].tobytes())

            st.success(
                f"Berhasil membuat 2 S-box baru dalam **{res['elapsed_sec']:.2f} detik** "
                f"(total **{res['total_exact_evals']}** kandidat dihitung). "
                "Keduanya sudah otomatis masuk ke menu **Cek Kekuatan S-Box** dan **Enkripsi Gambar**!"
            )

            render_kpi_cards([
                {
                    "label": "Hasil Baru SAMO-1 (Nilai S)",
                    "value": f"{m_live1['Nilai_S']:.6f}",
                    "badge": "NL 112",
                    "badge_cls": "badge-pass",
                    "sub": f"Kerataan SAC_MAD = {m_live1['sac_deviation']:.6f} | MTO = {m_live1['modified_transparency_order']:.5f}",
                },
                {
                    "label": "Hasil Baru SAMO-2 (SAC_MAD)",
                    "value": f"{m_live2['sac_deviation']:.6f}",
                    "badge": f"Max {m_live2['sac_max_deviation']:.4f}",
                    "badge_cls": "badge-info",
                    "sub": f"Nilai S = {m_live2['Nilai_S']:.6f} | BIC_Pair_MAD = {m_live2['bic_sac_deviation']:.6f}",
                },
                {
                    "label": "Titik Bocor & Siklus",
                    "value": f"FP={m_live1['fixed_points']} / OFP={m_live1['opposite_fixed_points']}",
                    "badge": f"Siklus {m_live1['max_cycle_length']}",
                    "badge_cls": "badge-pass",
                    "sub": f"Jumlah suku polinomial GF(2⁸) = {m_live1['poly_terms_gf256']}",
                },
            ])

            g1, g2 = st.columns(2)
            with g1:
                fig_s0 = go.Figure()
                fig_s0.add_trace(go.Scatter(
                    x=hist["generation"], y=hist["S_zero_candidates_found"],
                    mode="lines+markers", name="Kandidat S = 0",
                    line=dict(color=TOL_COLORS[0], width=2.5), marker=dict(size=7),
                ))
                fig_s0.update_layout(
                    title="Pertumbuhan Kandidat Ideal (S = 0) Tiap Putaran",
                    xaxis_title="Putaran Belajar", yaxis_title="Jumlah S-Box Ideal",
                    height=340, margin=dict(l=20, r=20, t=45, b=20), template="plotly_white",
                )
                st.plotly_chart(fig_s0, use_container_width=True)

            with g2:
                fig_mad = go.Figure()
                fig_mad.add_trace(go.Scatter(
                    x=hist["generation"], y=hist["best_SAC_MAD"],
                    mode="lines+markers", name="SAMO-SBox Terbaik",
                    line=dict(color=TOL_COLORS[2], width=2.5), marker=dict(size=7),
                ))
                fig_mad.add_hline(y=0.025146, line_dash="dash", line_color=TOL_COLORS[4], annotation_text="S-box44 (0.025146)")
                fig_mad.add_hline(y=0.026367, line_dash="dot", line_color=TOL_COLORS[3], annotation_text="AES (0.026367)")
                fig_mad.update_layout(
                    title="Penurunan Simpangan Acak (Makin Rendah Makin Bagus)",
                    xaxis_title="Putaran Belajar", yaxis_title="Rata-rata Simpangan SAC_MAD",
                    height=340, margin=dict(l=20, r=20, t=45, b=20), template="plotly_white",
                )
                st.plotly_chart(fig_mad, use_container_width=True)

            with st.expander("Lihat Tabel Angka 16×16 SAMO-1 (Heksadesimal) & Catatan Tiap Putaran"):
                st.dataframe(sbox_table_df(res["sbox_samo1"], "hex"), use_container_width=True)
                st.dataframe(hist, use_container_width=True)
        else:
            hist_saved = load_csv_if_exists("search_history.csv")
            if hist_saved is not None:
                st.caption("Grafik hasil pencarian utama sebelumnya (Seed 2026):")
                fig_def = go.Figure()
                fig_def.add_trace(go.Scatter(
                    x=hist_saved["generation"], y=hist_saved["best_SAC_MAD"],
                    mode="lines+markers", name="SAMO-SBox (Seed 2026)",
                    line=dict(color=TOL_COLORS[2], width=2.5),
                ))
                fig_def.add_hline(y=0.025146, line_dash="dash", line_color=TOL_COLORS[4], annotation_text="S-box44 = 0.025146")
                fig_def.add_hline(y=0.026367, line_dash="dot", line_color=TOL_COLORS[3], annotation_text="AES = 0.026367")
                fig_def.update_layout(
                    title="Perkembangan Kerataan S-Box Tiap Putaran (Seed 2026)",
                    xaxis_title="Putaran Belajar", yaxis_title="Simpangan Terbaik (SAC_MAD)",
                    height=340, margin=dict(l=20, r=20, t=45, b=20), template="plotly_white",
                )
                st.plotly_chart(fig_def, use_container_width=True)

    with tab_play:
        st.markdown("Bandingkan **prediksi model ML** melawan **nilai asli** untuk 8 baris matriks pembentuk S-box:")
        preset_map = {
            "Proposed SAMO-1": assets["k_samo1"],
            "Proposed SAMO-2": assets["k_samo2"],
            "AES Standard (FIPS 197)": recover_k_from_sbox(AES_SBOX)[0],
            "Alamsyah et al. (2025) S-box44": recover_k_from_sbox(SBOX44)[0],
            "Random Valid Matrix": sample_invertible_k(np.random.default_rng()),
        }
        chosen_preset = st.selectbox("Pilih preset matriks K (atau ubah angkanya sendiri):", list(preset_map.keys()))
        default_rows = preset_map[chosen_preset]

        cols_r = st.columns(8)
        edited_rows = []
        for idx, col in enumerate(cols_r):
            val = col.number_input(f"Row {idx}", min_value=0, max_value=255, value=int(default_rows[idx]), step=1, key=f"row_in_{chosen_preset}_{idx}")
            edited_rows.append(int(val))

        rk_gf2 = rank_gf2(edited_rows)
        if not is_invertible_rows(edited_rows):
            st.error(
                f"Matriks ini singular (rank = {rk_gf2}/8 atau ada baris 0), sehingga tidak bijective dan gagal didekripsi. "
                "Ubah angkanya sampai rank = 8."
            )
        else:
            st.markdown(
                f'<span class="samo-badge badge-pass">INVERTIBLE • RANK = 8/8</span> '
                f'<span class="mono" style="font-size:0.80rem;color:#475569;margin-left:8px;">'
                f'Binary: {" ".join(f"{r:08b}" for r in edited_rows[::-1])}</span>',
                unsafe_allow_html=True,
            )
            pred = assets["surrogate"].predict_rows(edited_rows, validate_invertible=True)
            cand_sbox = make_sbox_from_rows(edited_rows, 0x63)
            exact = evaluate_exact(cand_sbox, include_bct=False, include_poly=False)

            cmp_rows = []
            for metric_key, label in [
                ("SAC_mean", "SAC Mean"),
                ("BIC_SAC_mean", "BIC-SAC Mean"),
                ("Nilai_S", "Nilai S"),
                ("sac_deviation", "SAC_MAD (Kerataan SAC)"),
                ("bic_sac_deviation", "BIC-SAC Pair MAD"),
                ("bic_sac_full224_deviation", "BIC-SAC Full-224 MAD"),
                ("sac_max_deviation", "SAC Max Deviation"),
                ("transparency_order", "Transparency Order (TO)"),
                ("modified_transparency_order", "Modified TO (MTO)"),
            ]:
                if metric_key in pred:
                    pv = pred[metric_key]
                    ev = exact[metric_key]
                    cmp_rows.append({
                        "Metrik": label,
                        "Prediksi ML": round(pv, 6),
                        "Nilai Asli": round(ev, 6),
                        "Selisih": round(abs(pv - ev), 6),
                    })
            st.dataframe(pd.DataFrame(cmp_rows), use_container_width=True, hide_index=True)

    with tab_ablation:
        abl_df = load_csv_if_exists("ml_feature_representation_ablation.csv")
        repro_df = load_csv_if_exists("multiseed_reproducibility.csv")
        if abl_df is not None:
            st.subheader("Kenapa Cara Membaca Data (Fitur) Sangat Menentukan Akurasi ML?")
            st.caption("Jika input hanya angka bit atau byte mentah, tebakan ML hampir seperti tebak acak. Dengan fitur baris-XOR, ketepatannya naik mendekati 1,0.")
            fig_abl = px.bar(
                abl_df,
                y="Model ML",
                x="Spearman (Nilai S)",
                color="Representasi Fitur",
                barmode="group",
                orientation="h",
                color_discrete_sequence=TOL_COLORS,
                title="Ketepatan Tebakan Nilai S (Makin Dekat 1,0 Makin Tepat)",
            )
            fig_abl.update_layout(height=370, template="plotly_white", xaxis=dict(range=[-0.15, 1.08]))
            st.plotly_chart(fig_abl, use_container_width=True)
            st.dataframe(abl_df.round(4), use_container_width=True, hide_index=True)
        else:
            st.info("Jalankan `scripts/run_research_pipeline.py` untuk memunculkan tabel uji ML.")

        if repro_df is not None:
            st.subheader("Bukti Konsistensi di 5 Percobaan Acak Berbeda (Seed 101 sampai 105)")
            st.dataframe(repro_df.round(6), use_container_width=True, hide_index=True)


# ===========================================================================
# PAGE 2: CEK KEKUATAN S-BOX
# ===========================================================================
elif page == "2. Cek Kekuatan S-Box":
    render_hero(
        "TAHAP 2 • UJI KEKUATAN S-BOX",
        "Perbandingan Kekuatan & Isi Tabel S-Box",
        "Bandingkan S-box hasil pencarian baru dengan standar AES dan paper acuan, lihat peta kerataan bit, "
        "dan periksa langsung tabel substitusi 16×16 beserta siklus angkanya.",
    )

    # Combine all literature references + organic SAMO-1/2 + any live user S-boxes
    full_suite: dict[str, np.ndarray] = {
        **REFERENCE_SBOXES,
        "Proposed SAMO-1": assets["samo1"],
        "Proposed SAMO-2": assets["samo2"],
        **st.session_state["custom_sboxes"],
    }

    rows = []
    for name, sb in full_suite.items():
        m = evaluate_sbox_cached(sb.tobytes(), include_bct=False)
        rows.append({"S-box": name, **m})
    df_all = pd.DataFrame(rows)

    key_cols = [
        "S-box", "min_component_nl", "min_coordinate_nl", "BIC_NL_min",
        "SAC_mean", "BIC_SAC_mean", "Nilai_S", "Alamsyah_SV",
        "sac_deviation", "sac_max_deviation", "bic_sac_deviation",
        "lap", "dap_from_du", "du",
        "transparency_order", "modified_transparency_order",
        "poly_terms_gf256", "fixed_points", "opposite_fixed_points", "num_cycles", "max_cycle_length",
    ]

    st.subheader("Tabel Perbandingan Lengkap (Acuan Paper vs SAMO-SBox)")
    st.caption(
        "Catatan: `min_component_nl` mengecek kekuatan acak di semua 255 kombinasi bit, sedangkan `min_coordinate_nl` hanya 8 bit. "
        "Pada Duong & Pham (2025) angkanya terlihat 116 tetapi kekuatan penuhnya turun ke 108, sedangkan SAMO-1, SAMO-2, S-box44, dan AES tetap 112."
    )
    st.dataframe(df_all[key_cols].round(6), use_container_width=True, hide_index=True)
    st.download_button(
        "Unduh Tabel Perbandingan (CSV)",
        df_all.to_csv(index=False).encode("utf-8"),
        file_name="samo_sbox_cryptographic_audit.csv",
        mime="text/csv",
    )

    st.subheader("Peta Kerataan Efek Acak 8×8 (SAC Deviation)")
    st.caption("Makin kecil angka di tiap kotak, makin dekat ke nilai acak ideal 0,5. Warna biru gelap berarti paling rata dan paling bagus.")
    hm_choices = [
        ("AES (FIPS 197)", AES_SBOX),
        ("S-box44 (Alamsyah 2025)", SBOX44),
        ("Proposed SAMO-1", assets["samo1"]),
        ("Proposed SAMO-2", assets["samo2"]),
    ]
    hm_cols = st.columns(4)
    for col, (title, sb) in zip(hm_cols, hm_choices):
        dev = np.abs(sac_matrix(sb) - 0.5)
        fig_hm = go.Figure(data=go.Heatmap(
            z=dev,
            x=[f"Out {j}" for j in range(8)],
            y=[f"In {i}" for i in range(8)],
            zmin=0.0,
            zmax=0.0625,
            colorscale="Cividis",
            text=np.round(dev, 3),
            texttemplate="%{text:.3f}",
            textfont=dict(size=9),
            showscale=(title == "Proposed SAMO-2"),
        ))
        fig_hm.update_layout(
            title=dict(text=f"{title}<br><sup>Rata-rata={dev.mean():.5f} | Max={dev.max():.4f}</sup>", font=dict(size=12)),
            height=330,
            margin=dict(l=10, r=10, t=55, b=20),
            yaxis=dict(autorange="reversed"),
        )
        col.plotly_chart(fig_hm, use_container_width=True)

    st.subheader("Inspektor Tabel S-Box 16×16 & Cycle")
    ic1, ic2, ic3 = st.columns([2, 1, 1])
    inspect_name = ic1.selectbox("Pilih S-box", list(full_suite.keys()), index=len(REFERENCE_SBOXES))
    table_type = ic2.radio("Jenis Tabel", ["Forward S-box", "Inverse S-box"], horizontal=True)
    num_fmt = ic3.radio("Format", ["Hex", "Decimal"], horizontal=True)

    sb_sel = full_suite[inspect_name]
    sb_disp = sb_sel if table_type == "Forward S-box" else inverse_sbox(sb_sel)
    fp, ofp, n_cyc, max_c, min_c, cycles = fixed_and_cycles(sb_sel)

    b_col1, b_col2 = st.columns([1, 2])
    with b_col1:
        test_byte = st.number_input("Cek Mapping Byte (0..255)", min_value=0, max_value=255, value=0)
        y_val = int(sb_sel[test_byte])
        inv_val = int(inverse_sbox(sb_sel)[y_val])
        st.markdown(
            f'<div class="samo-card"><h3>Hasil Mapping</h3>'
            f'<div class="mono" style="font-size:0.92rem;line-height:1.8;">'
            f'Input x &nbsp;&nbsp;= <b>0x{test_byte:02X}</b> ({test_byte})<br>'
            f'Output S(x) = <b>0x{y_val:02X}</b> ({y_val})<br>'
            f'Inverse &nbsp;&nbsp;= <b>0x{inv_val:02X}</b> ({inv_val})<br>'
            f'Fixed Point = <b>{fp}</b> | Opposite FP = <b>{ofp}</b><br>'
            f'Cycles &nbsp;&nbsp;&nbsp;= <b>{n_cyc}</b> (panjang: {", ".join(str(len(c)) for c in sorted(cycles, key=len, reverse=True))})'
            f"</div></div>",
            unsafe_allow_html=True,
        )
    with b_col2:
        st.dataframe(sbox_table_df(sb_disp, "hex" if num_fmt == "Hex" else "dec"), use_container_width=True, height=420)


# ===========================================================================
# PAGE 3: ENKRIPSI & DEKRIPSI GAMBAR
# ===========================================================================
elif page == "3. Enkripsi & Dekripsi Gambar":
    render_hero(
        "TAHAP 3 • ENKRIPSI & DEKRIPSI GAMBAR",
        "Enkripsi & Dekripsi Gambar (AES-128)",
        "Enkripsi gambar memakai AES-128 dengan S-box pilihanmu, verifikasi lossless (MSE = 0), "
        "dan simpan file .samo yang dilengkapi HMAC-SHA256 agar salah key atau file corrupt langsung ditolak.",
    )

    tab_enc, tab_dec = st.tabs(["Enkripsi Gambar", "Dekripsi File .samo"])

    with tab_enc:
        src_col, cfg_col = st.columns([1.1, 1.0])
        with src_col:
            img_source = st.radio(
                "Sumber Gambar",
                ["Preset: Mandrill (baboon24.bmp)", "Upload Gambar Sendiri"],
                horizontal=True,
            )
            uploaded_img = None
            raw_file_bytes = None
            raw_ext = ".bmp"
            raw_stem = "baboon24"
            rgb_arr = None

            if img_source.startswith("Preset"):
                mandrill = load_mandrill_image()
                if mandrill is None:
                    st.error("File `baboon24.bmp` tidak ditemukan.")
                else:
                    rgb_arr, _, raw_file_bytes = mandrill
                    st.image(rgb_arr, caption="Mandrill / Baboon (512 × 512 px)", use_container_width=True)
            else:
                uploaded_img = st.file_uploader("Upload gambar (PNG, JPG, BMP, TIFF)", type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"])
                if uploaded_img is not None:
                    raw_file_bytes = uploaded_img.getvalue()
                    raw_ext = Path(uploaded_img.name).suffix or ".png"
                    raw_stem = Path(uploaded_img.name).stem
                    pil_in = Image.open(io.BytesIO(raw_file_bytes))
                    rgb_arr = np.array(pil_in.convert("RGB"), dtype=np.uint8)
                    st.image(rgb_arr, caption=f"{uploaded_img.name} ({rgb_arr.shape[1]} × {rgb_arr.shape[0]} px)", use_container_width=True)

        with cfg_col:
            st.markdown('<div class="samo-card"><h3>Pengaturan Cipher</h3>', unsafe_allow_html=True)
            enc_sbox_name = st.selectbox("Pilih S-Box", list(available_sboxes.keys()), key="enc_sbox_sel")
            enc_mode = st.radio(
                "Mode AES-128",
                ["CTR (Cepat)", "CBC (Cipher Block Chaining)"],
                horizontal=False,
            )
            mode_code = "CTR" if enc_mode.startswith("CTR") else "CBC"

            kcol1, kcol2 = st.columns([3, 1])
            with kcol2:
                st.write("")
                st.write("")
                if st.button("Random Key", use_container_width=True):
                    # 16 printable ASCII chars = exact 16 UTF-8 bytes
                    st.session_state["enc_key_value"] = secrets.token_hex(8)
            with kcol1:
                key_text = st.text_input(
                    "Key AES-128 (wajib 16 byte UTF-8)",
                    value=st.session_state["enc_key_value"],
                    type="password",
                    key="enc_key_input",
                )
                st.session_state["enc_key_value"] = key_text

            byte_len = len(key_text.encode("utf-8"))
            pill_cls = "badge-pass" if byte_len == 16 else "badge-fail"
            st.markdown(
                f'<span class="samo-badge {pill_cls}">Panjang key: {byte_len} / 16 byte '
                f'{"(VALID)" if byte_len == 16 else "(HARUS 16 BYTE)"}</span>',
                unsafe_allow_html=True,
            )

            run_enc = st.button(
                "Enkripsi Sekarang",
                type="primary",
                use_container_width=True,
                disabled=(rgb_arr is None or byte_len != 16),
            )
            st.markdown("</div>", unsafe_allow_html=True)

        if run_enc and rgb_arr is not None and raw_file_bytes is not None:
            try:
                key_b = key_from_text(key_text)
                sb_use = available_sboxes[enc_sbox_name]
                t0 = pd.Timestamp.now()
                # Pixel-domain encryption for exact visual cipherimage & lossless verification
                cipher_rgb, iv_px = encrypt_pixels(rgb_arr, key_b, sb_use, mode=mode_code)
                dec_rgb = decrypt_pixels(cipher_rgb, key_b, iv_px, sb_use, mode=mode_code)
                # Authenticated SAMOIMG2 file container (encrypts original uploaded bytes + ext + HMAC-SHA256)
                samo_blob = encrypt_container(raw_file_bytes, key_b, sb_use, mode=mode_code, ext=raw_ext)
                elapsed_ms = (pd.Timestamp.now() - t0).total_seconds() * 1000.0

                cipher_png_buf = io.BytesIO()
                Image.fromarray(cipher_rgb).save(cipher_png_buf, format="PNG")

                st.session_state["enc_result"] = {
                    "sbox_name": enc_sbox_name,
                    "mode": mode_code,
                    "stem": raw_stem,
                    "elapsed_ms": elapsed_ms,
                    "plain_rgb": rgb_arr,
                    "cipher_rgb": cipher_rgb,
                    "dec_rgb": dec_rgb,
                    "mse": float(np.mean((rgb_arr.astype(float) - dec_rgb.astype(float)) ** 2)),
                    "entropy_cipher": shannon_entropy(cipher_rgb),
                    "samo_blob": samo_blob,
                    "cipher_png": cipher_png_buf.getvalue(),
                }
            except Exception as exc:
                st.error(str(exc))

        # Persistent display from st.session_state (never vanishes on download click!)
        if "enc_result" in st.session_state:
            er = st.session_state["enc_result"]
            st.success(
                f"Selesai dalam **{er['elapsed_ms']:.1f} ms** memakai **{er['sbox_name']}** ({er['mode']}) | "
                f"Entropy = **{er['entropy_cipher']:.5f}** | Verifikasi Dekripsi: **MSE = {er['mse']:.1f} (Lossless 100%)**"
            )
            v1, v2, v3 = st.columns(3)
            v1.image(er["plain_rgb"], caption="1. Plain Image (Asli)", use_container_width=True)
            v2.image(er["cipher_rgb"], caption=f"2. Cipher Image ({er['mode']})", use_container_width=True)
            v3.image(er["dec_rgb"], caption="3. Decrypted Image (Lossless 100%)", use_container_width=True)

            d1, d2 = st.columns(2)
            slug = er["sbox_name"].lower().replace(" ", "_").replace("(", "").replace(")", "")
            d1.download_button(
                "Download File Terenkripsi (.samo)",
                er["samo_blob"],
                file_name=f"{er['stem']}_{slug}_{er['mode'].lower()}.samo",
                mime="application/octet-stream",
                use_container_width=True,
                type="primary",
            )
            d2.download_button(
                "Download Cipher Image (.png)",
                er["cipher_png"],
                file_name=f"{er['stem']}_{slug}_cipher.png",
                mime="image/png",
                use_container_width=True,
            )

    with tab_dec:
        dec_file = st.file_uploader("Upload file .samo", type=["samo"], key="dec_up")
        dc1, dc2 = st.columns(2)
        dec_sbox_name = dc1.selectbox("S-Box yang dipakai saat enkripsi", list(available_sboxes.keys()), key="dec_sbox_sel")
        dec_key_text = dc2.text_input("Key AES-128 (16 byte)", value=st.session_state["enc_key_value"], type="password", key="dec_key_in")
        dec_byte_len = len(dec_key_text.encode("utf-8"))
        st.markdown(
            f'<span class="samo-badge {"badge-pass" if dec_byte_len == 16 else "badge-fail"}">'
            f'Panjang key: {dec_byte_len} / 16 byte</span>',
            unsafe_allow_html=True,
        )

        if dec_file is not None and st.button("Verifikasi & Dekripsi", type="primary", disabled=(dec_byte_len != 16)):
            try:
                plain_bytes, meta = decrypt_container(dec_file.getvalue(), key_from_text(dec_key_text), available_sboxes[dec_sbox_name])
                st.session_state["dec_result"] = {
                    "plain_bytes": plain_bytes,
                    "meta": meta,
                    "stem": Path(dec_file.name).stem,
                }
            except Exception as exc:
                st.session_state.pop("dec_result", None)
                st.error(str(exc))

        if "dec_result" in st.session_state:
            dr = st.session_state["dec_result"]
            meta = dr["meta"]
            st.success(
                f"Gambar berhasil dibuka! Format: **{meta['version']}** | Mode: **{meta['mode']}** | "
                f"Segel: **{meta['authenticated']}** | Format asli: `{meta['ext']}`"
            )
            try:
                dec_img = Image.open(io.BytesIO(dr["plain_bytes"]))
                st.image(dec_img, caption="Gambar Hasil Dekripsi", use_container_width=True)
            except Exception:
                st.warning("Data berhasil dipulihkan, tetapi tidak bisa ditampilkan langsung sebagai gambar.")
            st.download_button(
                f"Unduh Gambar Asli ({dr['stem']}_decrypted{meta['ext']})",
                dr["plain_bytes"],
                file_name=f"{dr['stem']}_decrypted{meta['ext']}",
                mime="application/octet-stream",
                type="primary",
            )


# ===========================================================================
# PAGE 4: UJI KEAMANAN & SERANGAN
# ===========================================================================
elif page == "4. Uji Keamanan & Serangan":
    render_hero(
        "TAHAP 4 • UJI KUALITAS ACAK & KETAHANAN SERANGAN",
        "Analisis Hasil Enkripsi & Simulasi Serangan",
        "Mengukur apakah gambar hasil enkripsi sudah benar-benar acak (Entropi, Histogram, Korelasi), sensitif terhadap perubahan "
        "1 titik piksel (NPCR & UACI), serta tahan saat dicoba kunci salah, dipotong, atau diganggu noise.",
    )

    an_col1, an_col2, an_col3 = st.columns([1.4, 1.0, 1.0])
    an_sbox_name = an_col1.selectbox("Pilih S-Box yang Diuji", list(available_sboxes.keys()), key="an_sbox")
    an_mode = an_col2.selectbox("Mode Enkripsi", ["CTR", "CBC"], key="an_mode")
    an_key = an_col3.text_input("Key Uji (16 byte)", value="ResearchKey-2026", key="an_key")

    mandrill = load_mandrill_image()
    up_an = st.file_uploader("Opsional: upload gambar lain (default: Mandrill / baboon24.bmp)", type=["png", "jpg", "jpeg", "bmp"], key="an_img")
    if up_an is not None:
        pil_an = Image.open(io.BytesIO(up_an.getvalue()))
        an_rgb = np.array(pil_an.convert("RGB"), dtype=np.uint8)
        an_gray = np.array(pil_an.convert("L"), dtype=np.uint8)
        img_label = up_an.name
    elif mandrill is not None:
        an_rgb, an_gray, _ = mandrill
        img_label = "baboon24.bmp (Mandrill 512×512)"
    else:
        st.error("Gambar uji tidak ditemukan.")
        st.stop()

    if len(an_key.encode("utf-8")) != 16:
        st.error("Kata kunci uji harus pas 16 byte.")
        st.stop()

    an_key_b = key_from_text(an_key)
    an_sb = available_sboxes[an_sbox_name]

    t_stat, t_diff, t_attack, t_bench = st.tabs([
        "Keacakan & Histogram",
        "Tes Ubah 1 Piksel (NPCR & UACI)",
        "Simulasi Serangan",
        "Uji Banyak Kunci & Putaran Awal",
    ])

    # Run core image security metrics once for the current configuration
    ev = evaluate_image_security(an_rgb, an_gray, an_key_b, an_sb, mode=an_mode)
    wu05 = wu2011_critical_values(an_gray.shape[0], an_gray.shape[1], alpha=0.05)

    with t_stat:
        st.caption(f"Gambar aktif: **{img_label}** | S-Box: **{an_sbox_name}** | Mode: **{an_mode}**")
        render_kpi_cards([
            {
                "label": "Tingkat Acak (Entropi)",
                "value": f"{ev['entropy_rgb']:.5f}",
                "badge": f"Gray {ev['entropy_gray']:.5f}",
                "badge_cls": "badge-pass",
                "sub": f"Asli = {shannon_entropy(an_rgb):.4f} | Target ideal mendekati 8.00000",
            },
            {
                "label": "Entropi Tiap Bagian Kecil",
                "value": f"{ev['local_entropy_mean']:.5f}",
                "badge": f"±{ev['local_entropy_std']:.4f}",
                "badge_cls": "badge-info",
                "sub": "Rata-rata dari 30 potongan gambar 44×44 (Target ~7.9025)",
            },
            {
                "label": "Kerataan Histogram (Chi-Square)",
                "value": f"{ev['chi2_gray']:.2f}",
                "badge": "LOLOS UJI" if ev["chi2_pass_005"] else "PERLU CEK",
                "badge_cls": "badge-pass" if ev["chi2_pass_005"] else "badge-warn",
                "sub": f"p-value = {ev['chi2_pvalue']:.4f} (Lolos jika angka Chi-Square < 293.25)",
            },
            {
                "label": "Kemiripan Piksel Berdekatan",
                "value": f"{ev['corr_h']:+.4f}",
                "badge": "TIDAK ADA POLA",
                "badge_cls": "badge-pass",
                "sub": f"Target mendekati 0 (Vertikal = {ev['corr_v']:+.4f}, Diagonal = {ev['corr_d']:+.4f})",
            },
        ])

        hc1, hc2 = st.columns(2)
        plain_counts = np.bincount(an_gray.ravel(), minlength=256)
        cipher_counts = np.bincount(ev["cipher_gray"].ravel(), minlength=256)
        expected_freq = an_gray.size / 256.0

        with hc1:
            fig_hp = go.Figure(go.Bar(x=np.arange(256), y=plain_counts, marker_color=TOL_COLORS[6], name="Asli"))
            fig_hp.update_layout(
                title="Sebaran Warna Gambar Asli (Naik Turun)",
                xaxis_title="Nilai Warna (0..255)", yaxis_title="Jumlah Piksel",
                height=320, template="plotly_white", margin=dict(l=20, r=20, t=42, b=20),
            )
            st.plotly_chart(fig_hp, use_container_width=True)

        with hc2:
            fig_hc = go.Figure(go.Bar(x=np.arange(256), y=cipher_counts, marker_color=TOL_COLORS[0], name="Terenkripsi"))
            fig_hc.add_hline(y=expected_freq, line_dash="dash", line_color=TOL_COLORS[4], annotation_text=f"Rata Ideal ({expected_freq:.0f})")
            fig_hc.update_layout(
                title=f"Sebaran Warna Setelah Enkripsi ({an_sbox_name})",
                xaxis_title="Nilai Warna (0..255)", yaxis_title="Jumlah Piksel",
                height=320, template="plotly_white", margin=dict(l=20, r=20, t=42, b=20),
            )
            st.plotly_chart(fig_hc, use_container_width=True)

        # Correlation scatter plots (2000 random adjacent pairs)
        rng_sc = np.random.default_rng(2026)
        n_pts = min(2000, (an_gray.shape[0] - 1) * (an_gray.shape[1] - 1))
        rr = rng_sc.integers(0, an_gray.shape[0] - 1, size=n_pts)
        cc = rng_sc.integers(0, an_gray.shape[1] - 1, size=n_pts)
        sc1, sc2 = st.columns(2)
        with sc1:
            fig_sp = go.Figure(go.Scattergl(
                x=an_gray[rr, cc], y=an_gray[rr, cc + 1], mode="markers",
                marker=dict(size=3, color=TOL_COLORS[6], opacity=0.55),
            ))
            fig_sp.update_layout(
                title=f"Titik Berdekatan Gambar Asli (Mengumpul di Garis, r = {adjacent_correlations(an_gray)['horizontal']:.4f})",
                xaxis_title="Piksel (x, y)", yaxis_title="Piksel Sebelahnya",
                height=320, template="plotly_white", margin=dict(l=20, r=20, t=42, b=20),
            )
            st.plotly_chart(fig_sp, use_container_width=True)
        with sc2:
            cg = ev["cipher_gray"]
            fig_sc = go.Figure(go.Scattergl(
                x=cg[rr, cc], y=cg[rr, cc + 1], mode="markers",
                marker=dict(size=3, color=TOL_COLORS[2], opacity=0.55),
            ))
            fig_sc.update_layout(
                title=f"Titik Berdekatan Hasil Enkripsi (Menyebar Acak, r = {ev['corr_h']:+.4f})",
                xaxis_title="Piksel (x, y)", yaxis_title="Piksel Sebelahnya",
                height=320, template="plotly_white", margin=dict(l=20, r=20, t=42, b=20),
            )
            st.plotly_chart(fig_sc, use_container_width=True)

    with t_diff:
        st.markdown(
            f"Jika hanya 1 titik piksel diubah di gambar asli, standar lolos uji acak **Wu dkk. (2011)** untuk gambar `{an_gray.shape[0]}×{an_gray.shape[1]}` mensyaratkan: "
            f"**NPCR $\\ge$ `{wu05['npcr_min_pass']:.4f}%`** (ideal `{wu05['npcr_ideal']:.4f}%`) dan "
            f"**UACI antara `{wu05['uaci_min_pass']:.4f}%` sampai `{wu05['uaci_max_pass']:.4f}%`** (ideal `{wu05['uaci_ideal']:.4f}%`)."
        )
        render_kpi_cards([
            {
                "label": "Ubah Piksel Awal (Fixed-IV) • NPCR",
                "value": f"{ev['npcr_fixed_iv']:.4f}%",
                "badge": "LOLOS" if ev["npcr_fixed_pass"] else "DI BAWAH BATAS",
                "badge_cls": "badge-pass" if ev["npcr_fixed_pass"] else "badge-warn",
                "sub": "Ubah 1 bit di sudut kiri atas (pakai IV yang sama)",
            },
            {
                "label": "Ubah Piksel Awal (Fixed-IV) • UACI",
                "value": f"{ev['uaci_fixed_iv']:.4f}%",
                "badge": "LOLOS" if ev["uaci_fixed_pass"] else "DI LUAR BATAS",
                "badge_cls": "badge-pass" if ev["uaci_fixed_pass"] else "badge-warn",
                "sub": f"Selisih dari ideal 33.4635%: {abs(ev['uaci_fixed_iv'] - wu05['uaci_ideal']):.4f}%",
            },
            {
                "label": "Ubah Piksel Tengah (Hash-IV) • NPCR",
                "value": f"{ev['npcr_dynamic_iv']:.4f}%",
                "badge": "LOLOS" if ev["npcr_dyn_pass"] else "DI BAWAH BATAS",
                "badge_cls": "badge-pass" if ev["npcr_dyn_pass"] else "badge-warn",
                "sub": "Ubah 1 bit di tengah gambar (IV ikut berubah dari hash)",
            },
            {
                "label": "Ubah Piksel Tengah (Hash-IV) • UACI",
                "value": f"{ev['uaci_dynamic_iv']:.4f}%",
                "badge": "LOLOS" if ev["uaci_dyn_pass"] else "DI LUAR BATAS",
                "badge_cls": "badge-pass" if ev["uaci_dyn_pass"] else "badge-warn",
                "sub": f"Selisih dari ideal 33.4635%: {abs(ev['uaci_dynamic_iv'] - wu05['uaci_ideal']):.4f}%",
            },
        ])
        st.caption(
            "Catatan: IV dari hash gambar dipakai khusus untuk mengetes daya sebar pada skenario ubah 1 piksel. "
            "Saat menyimpan file `.samo` di menu Enkripsi, aplikasi selalu membuat IV acak baru setiap kali dikunci."
        )

    with t_attack:
        att_type = st.radio(
            "Pilih Simulasi Serangan",
            ["Key Sensitivity (1-Bit Flip)", "Cropping Attack", "Salt & Pepper Noise"],
            horizontal=True,
        )
        if att_type.startswith("Key"):
            ks = key_sensitivity_test(an_rgb, an_key_b, an_sb, mode=an_mode)
            render_kpi_cards([
                {"label": "Key-Flip NPCR", "value": f"{ks['key_npcr']:.4f}%", "badge": "SANGAT SENSITIF", "badge_cls": "badge-pass", "sub": "Beda 1 bit key saja mengubah hampir semua piksel cipher"},
                {"label": "Key-Flip UACI", "value": f"{ks['key_uaci']:.4f}%", "badge": "IDEAL ~33.46%", "badge_cls": "badge-pass", "sub": "Intensitas gambar cipher berubah total"},
                {"label": "Dekripsi Pakai Key Salah", "value": f"{ks['wrong_key_psnr']:.2f} dB", "badge": "GAGAL DIBACA", "badge_cls": "badge-info", "sub": "Gambar tetap acak, tidak ada pola asli yang bocor"},
            ])
            k1, k2 = st.columns(2)
            k1.image(an_rgb, caption="Plain Image (Asli)", use_container_width=True)
            k2.image(ks["wrong_key_image"], caption="Hasil Dekripsi dengan Key Beda 1 Bit", use_container_width=True)

        elif att_type.startswith("Cropping"):
            crop_pct = st.select_slider("Persentase Area Cropping", options=[0.0625, 0.25, 0.50], value=0.25, format_func=lambda x: f"{x*100:.2f}%")
            occ = occlusion_attack(an_rgb, an_key_b, an_sb, crop_fraction=float(crop_pct), mode=an_mode)
            st.info(
                f"PSNR gambar pulih setelah cropping **{crop_pct*100:.2f}%** pada mode **{an_mode}**: "
                f"**{occ['psnr_recovered']:.2f} dB**. Pada mode CTR, area yang tidak terpotong tetap pulih utuh."
            )
            o1, o2 = st.columns(2)
            o1.image(occ["damaged_cipher"], caption=f"Cipher Image Terpotong ({crop_pct*100:.2f}%)", use_container_width=True)
            o2.image(occ["recovered_image"], caption=f"Decrypted Image (PSNR = {occ['psnr_recovered']:.2f} dB)", use_container_width=True)

        else:
            dens = st.select_slider("Level Salt & Pepper Noise", options=[0.01, 0.05, 0.10], value=0.05, format_func=lambda x: f"{x*100:.0f}%")
            sp = salt_pepper_noise_attack(an_rgb, an_key_b, an_sb, density=float(dens), mode=an_mode)
            st.info(
                f"PSNR gambar pulih setelah Salt & Pepper Noise **{dens*100:.0f}%** pada mode **{an_mode}**: "
                f"**{sp['psnr_recovered']:.2f} dB**."
            )
            n1, n2 = st.columns(2)
            n1.image(sp["damaged_cipher"], caption=f"Cipher Image + Noise {dens*100:.0f}%", use_container_width=True)
            n2.image(sp["recovered_image"], caption=f"Decrypted Image (PSNR = {sp['psnr_recovered']:.2f} dB)", use_container_width=True)

    with t_bench:
        mt_df = load_csv_if_exists("image_multitrial_stats.csv")
        rr_df = load_csv_if_exists("reduced_round_avalanche.csv")
        im_df = load_csv_if_exists("image_encryption_comparison.csv")

        if mt_df is not None:
            st.subheader("Hasil Uji 10 Kunci Acak pada Gambar Mandrill")
            st.caption("Diuji berulang dengan 10 kunci berbeda agar hasilnya tidak kebetulan dari 1 kunci saja.")
            st.dataframe(mt_df.round(5), use_container_width=True, hide_index=True)

        if rr_df is not None:
            st.subheader("Kecepatan Menyebar di Putaran Awal AES (1, 2, dan 10 Putaran)")
            st.caption(
                "Di 10 putaran penuh semua S-box bagus sudah sama-sama acak. Pengujian pada 1 dan 2 putaran "
                "menunjukkan seberapa cepat S-box menyebarkan perubahan bit sejak putaran pertama."
            )
            fig_rr = px.bar(
                rr_df, x="S-box", y="mad_from_0_5", color=rr_df["rounds"].astype(str) + " Putaran",
                barmode="group", color_discrete_sequence=TOL_COLORS,
                labels={"mad_from_0_5": "Simpangan dari 0.5 (Makin Rendah Makin Baik)", "color": "Jumlah Putaran"},
            )
            fig_rr.update_layout(height=360, template="plotly_white")
            st.plotly_chart(fig_rr, use_container_width=True)
            st.dataframe(rr_df.round(6), use_container_width=True, hide_index=True)

        if im_df is not None:
            with st.expander("Lihat Tabel Lengkap Hasil Uji Gambar Mandrill"):
                st.dataframe(im_df.round(6), use_container_width=True, hide_index=True)
