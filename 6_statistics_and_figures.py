import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

import ioegc_utils as U
import ioegc_config as C

ORDER = ["B0", "B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "P", "P_blend", "P_nlm",
         "P_nofov", "P_c1", "P_c1.5", "P_c3", "D2"]
DENOISERS = ["B3", "B4", "B5", "B6", "B7", "B8", "P", "P_blend", "P_nlm", "D2"]
FIXED, CALIB = ["B3", "B4", "B5", "B6"], ["B7", "B8", "P"]
MAIN_PIDS = ["B0", "B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "P", "D2"]
COMPETE = ["B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "P", "D2"]   # Pareto, H4
H3_SET = ["B3", "B4", "B5", "B6", "B7", "B8", "P", "D2"]               # report Sec 8.5
ABLATIONS = ["P_blend", "P_nlm", "P_nofov", "P_c1", "P_c1.5", "P_c3"]
SHORT = {"B0": "Input", "B1": "CLAHE (L*)", "B2": "CLAHE (green)",
         "B3": "Wiener+CLAHE (G)", "B4": "Median+CLAHE", "B5": "Gaussian+CLAHE",
         "B6": "Bilateral+CLAHE", "B7": "NLM+CLAHE", "B8": "BM3D+CLAHE",
         "P": "NC-CLAHE (proposed)", "P_blend": "BM3D blend+CLAHE", "P_nlm": "NLM tuned+CLAHE",
         "P_nofov": "NC-CLAHE, no FOV fill", "P_c1": "NC-CLAHE clip 1",
         "P_c1.5": "NC-CLAHE clip 1.5", "P_c3": "NC-CLAHE clip 3", "D2": "DnCNN+CLAHE"}
COL = {"B0": "#999999", "B1": "#8C8C8C", "B2": "#B07AA1", "B3": "#9C755F", "B4": "#76B7B2",
       "B5": "#59A14F", "B6": "#EDC948", "B7": "#4E79A7", "B8": "#F28E2B", "P": "#E15759",
       "P_blend": "#FF9DA7", "P_nlm": "#BAB0AC", "D2": "#17BECF"}
TEST_METRICS = [("R_MA", "full"), ("CNR_gain", "full"), ("L_SSIM", "full"),
                ("thin_ret", "full"), ("R_MA", "dn")]


def mci(x, d=3):
    m, lo, hi = U.boot_median_ci(np.asarray(x, float))
    return m, lo, hi, (f"{m:.{d}f} [{lo:.{d}f}, {hi:.{d}f}]" if math.isfinite(m) else "-")


def sel(df, pid, level, stage):
    return df[(df.pid == pid) & (df.level == level) & (df.stage == stage)]


def load_npz_all(per_dir: Path, stems):
    data = {}
    for s in stems:
        d = {}
        for suf in ("", "_D2"):
            p = per_dir / f"{s}{suf}.npz"
            if p.is_file():
                z = np.load(p)
                d.update({k: z[k] for k in z.files})
        if d:
            data[s] = d
    return data


def pooled_auc(npz, key, nboot=300, seed=C.SEED):
    stems = [s for s in npz if f"{key}|pos" in npz[s]]
    if not stems:
        return math.nan, math.nan, math.nan, 0
    pos = {s: npz[s][f"{key}|pos"][npz[s]["elig"]] for s in stems}
    neg = {s: npz[s][f"{key}|neg"] for s in stems}
    auc = U.auc_mw(np.concatenate(list(pos.values())), np.concatenate(list(neg.values())))
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(nboot):
        pick = [stems[i] for i in rng.integers(0, len(stems), len(stems))]
        bs.append(U.auc_mw(np.concatenate([pos[s] for s in pick]),
                           np.concatenate([neg[s] for s in pick])))
    bs = np.asarray(bs, float)
    if not np.isfinite(bs).any():
        return auc, math.nan, math.nan, len(stems)
    lo, hi = np.nanpercentile(bs, [2.5, 97.5])
    return auc, float(lo), float(hi), len(stems)


def latex_table(df: pd.DataFrame, caption: str, label: str) -> str:
    cols = list(df.columns)
    L = ["\\begin{table}[t]", "\\centering", "\\scriptsize", f"\\caption{{{caption}}}",
         f"\\label{{{label}}}", "\\begin{tabular}{" + "l" * 1 + "r" * (len(cols) - 1) + "}",
         "\\hline", " & ".join(str(c).replace("_", "\\_") for c in cols) + " \\\\", "\\hline"]
    for _, r in df.iterrows():
        L.append(" & ".join(str(v).replace("_", "\\_").replace("%", "\\%") for v in r.values)
                 + " \\\\")
    L += ["\\hline", "\\end{tabular}", "\\end{table}"]
    return "\n".join(L) + "\n"


def setup_mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7,
                         "legend.fontsize": 6, "xtick.labelsize": 6, "ytick.labelsize": 6,
                         "axes.spines.top": False, "axes.spines.right": False})
    return plt


def savefig(fig, out, name):
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}", dpi=600 if ext == "png" else None,
                    bbox_inches="tight")


def main():
    ap = argparse.ArgumentParser(description="statistics, tables, figures")
    ap.add_argument("--nboot-auc", type=int, default=300)
    args = ap.parse_args()
    out = U.start_stage("6_stats")
    t0 = time.time()
    plt = setup_mpl()
    S = []
    P = S.append
    P("=" * 86)
    P(f"RESULTS SUMMARY - IOEGC-19 fundus denoise+CLAHE study   "
      f"({time.strftime('%Y-%m-%d %H:%M')}, {U.VERSION})")
    P("=" * 86)
    abstract = {}

    # ---------------------------------------------------------------- data / Table 2
    d1 = C.OUT_DIR / "1_data"
    ev = pd.read_csv(d1 / "eval_images.csv")
    ev = ev[ev.in_eval == 1]
    flagged = set(ev[ev.flag.fillna("").astype(str) != ""].stem)
    ma = pd.read_csv(d1 / "ma_table.csv")
    ma = ma[(ma.in_eval == 1) & (ma.eligible == 1)]
    P("\n1. DATA AND NATIVE NOISE (Table 2)")
    t2 = []
    if (d1 / "native_noise.csv").is_file():
        nn = pd.read_csv(d1 / "native_noise.csv")
        for k, lab in (("sigma_imm_Y", "Immerkaer luma"), ("sigma_imm_G", "Immerkaer green"),
                       ("sigma_imm_L", "Immerkaer L*"), ("sigma_hf_lt1px", "<1 px band (upper bound)"),
                       ("chroma_ratio", "chroma / luma noise")):
            if k in nn:
                m, lo, hi, s_ = mci(nn[k])
                p95 = float(np.nanpercentile(nn[k], 95))
                t2.append({"quantity": lab, "median [95% CI]": s_, "p95": f"{p95:.3f}",
                           "n": int(nn[k].notna().sum())})
                P(f"  {lab:28s} {s_}   p95 {p95:.3f}   n={int(nn[k].notna().sum())}")
                if k == "sigma_imm_Y":
                    abstract["noise_median_Y"] = m
        nmap = nn.set_index("stem")["sigma_imm_G"].to_dict()
        cnr0 = [r.C0_green / nmap[r.stem] for r in ma.itertuples()
                if r.stem in nmap and nmap[r.stem] > 0]
    else:
        cnr0 = []
    m_c0 = float(np.median(ma.C0_green))
    P(f"  EVAL images {len(ev)}; eligible MAs {len(ma)} (on {ma.stem.nunique()} images); "
      f"median area {ma.area_px.median():.0f} px; median contrast {m_c0:.2f} grey; "
      f"darker than ring {100 * (ma.C0_green > 0).mean():.1f}%"
      + (f"; median per-pixel CNR0 {np.median(cnr0):.2f}" if cnr0 else ""))
    abstract.update({"n_eval_images": len(ev), "n_ma": len(ma), "ma_contrast": m_c0,
                     "n_ma_images": int(ma.stem.nunique())})
    # v1.1 lesion-halo cleaning of the vessel map (applied in U.Ctx): before / after
    hb = {"V": 0, "halo": 0, "t0": 0, "t1": 0, "n": 0, "near0": 0, "near1": 0}
    for cp in ev.ctx_path:
        try:
            z = np.load(cp)
            cl = U.clean_vessel_sets(z["vessel"], z["lesion_any"], z["interior"], z["disc"],
                                     z["thin_idx"], z["ma_idx"], z["ma_off"])
        except Exception:
            continue
        st = cl["stats"]
        hb["V"] += st["vessel_px"]
        hb["halo"] += st["halo_px"]
        hb["t0"] += st["thin_px_before"]
        hb["t1"] += st["thin_px_after"]
        hb["n"] += st["n_ma"]
        hb["near0"] += int(np.asarray(z["ma_near_vessel"], bool).sum())
        hb["near1"] += st["near_after"]
    if hb["n"]:
        P(f"  vessel map (v1.1 lesion-halo cleaning): halos = {100 * hb['halo'] / max(hb['V'], 1):.1f}%"
          f" of top-hat pixels; thin-vessel pixels kept {100 * hb['t1'] / max(hb['t0'], 1):.1f}%;"
          f" MAs within {C.MA_NEAR_VESSEL_PX} px of a vessel {100 * hb['near0'] / hb['n']:.1f}%"
          f" -> {100 * hb['near1'] / hb['n']:.1f}% (the cleaned flag is used in section 8)")
    t2 += [{"quantity": "EVAL images / eligible MAs", "median [95% CI]": f"{len(ev)} / {len(ma)}",
            "p95": "", "n": ""},
           {"quantity": "MA area (px)", "median [95% CI]": mci(ma.area_px, 1)[3], "p95": "",
            "n": len(ma)},
           {"quantity": "MA contrast C0 (grey, green)", "median [95% CI]": mci(ma.C0_green, 2)[3],
            "p95": "", "n": len(ma)}]
    if cnr0:
        t2.append({"quantity": "MA per-pixel CNR0", "median [95% CI]": mci(cnr0, 2)[3], "p95": "",
                   "n": len(cnr0)})
    t2 = pd.DataFrame(t2)
    t2.to_csv(out / "table2_data_noise.csv", index=False, float_format="%.5g")
    U.atomic_write_text(out / "table2_data_noise.tex",
                        latex_table(t2, "Data and native noise of the 1024x1024 masters.",
                                    "tab:data"))
    fz = C.OUT_DIR / "2_tuning" / "frozen_params.json"
    if fz.is_file():
        frozen = U.load_json(fz)
        P(f"\n2. TUNING (Experiment C): lambda*={frozen['lambda_star']}  k*={frozen['k_star']}  "
          f"alpha*={frozen['alpha_star']}  rule: {frozen['rule']}")
        P(f"   sensitivity: {frozen.get('sensitivity')}")
        if float(frozen["k_star"]) <= min(C.NLM_K_GRID):
            P(f"   note: k* is the smallest NLM grid value ({min(C.NLM_K_GRID):g}); no NLM "
              "strength in the grid kept the retention floor while reducing noise, so P_nlm "
              "is close to CLAHE alone (report this, do not read P_nlm as a tuned denoiser)")
        abstract["lambda_star"] = frozen["lambda_star"]

    # ---------------------------------------------------------------- Experiment A
    pa = C.OUT_DIR / "3_clahe" / "expA_rows.csv"
    verdict = {}
    if pa.is_file():
        A = pd.read_csv(pa)
        A["noise_gain"] = np.where(A.level == 0, A.imm_gain, A.G_N)
        A["cnr"] = np.where(A.level == 0, A.CNR_gain_imm, A.CNR_gain)
        A["thin_cnr"] = np.where(A.level == 0, A.thin_G / A.imm_gain, A.thin_CNR_gain)
        npzA = load_npz_all(C.OUT_DIR / "3_clahe" / "per_image", A.stem.unique())
        P("\n3. EXPERIMENT A - CLAHE ALONE (Table 3). Medians [95% CI] over images.")
        P("   noise gain: native = Immerkaer ratio (valid for CLAHE alone); noisy = exact "
          "paired-noise ratio")
        t3 = []
        for pid in [p for p in A.pid.unique() if p != "B0"]:
            for lev in sorted(A.level.unique()):
                g = sel(A, pid, lev, "full")
                if g.empty:
                    continue
                auc, alo, ahi, _ = pooled_auc(npzA, f"{pid}|{lev}|full", args.nboot_auc)
                auc0 = pooled_auc(npzA, f"B0|{lev}|dn", 0)[0]
                rec = {"method": pid, "sigma_add": lev,
                       "noise_gain": mci(g.noise_gain, 2)[3], "MA_contrast_gain": mci(g.G_C, 2)[3],
                       "MA_CNR_gain": mci(g.cnr, 2)[3], "thin_CNR_gain": mci(g.thin_cnr, 2)[3],
                       "dAUC": f"{auc - auc0:+.3f}", "dE00": f"{g.dE00.median():.2f}",
                       "CII": f"{g.CII.median():.2f}", "EME": f"{g.EME.median():.2f}",
                       "_ng": g.noise_gain.median(), "_gc": g.G_C.median(),
                       "_cnr": g.cnr.median(), "_cnr_lo": mci(g.cnr)[1], "_cnr_hi": mci(g.cnr)[2],
                       "_ng_lo": mci(g.noise_gain)[1], "_ng_hi": mci(g.noise_gain)[2],
                       "_gc_lo": mci(g.G_C)[1], "_gc_hi": mci(g.G_C)[2], "_dauc": auc - auc0}
                t3.append(rec)
                P(f"  {pid:9s} sigma {lev}: noise x{rec['noise_gain']}  contrast x"
                  f"{rec['MA_contrast_gain']}  CNR x{rec['MA_CNR_gain']}  thinCNR x"
                  f"{rec['thin_CNR_gain']}  dAUC {rec['dAUC']}  dE00 {rec['dE00']}")
        t3 = pd.DataFrame(t3)
        t3.drop(columns=[c for c in t3 if c.startswith("_")]).to_csv(out / "table3_clahe.csv",
                                                                       index=False, float_format="%.5g")
        t3tex = t3[t3.sigma_add.isin([0, 4])].drop(columns=[c for c in t3 if c.startswith("_")])
        U.atomic_write_text(out / "table3_clahe.tex", latex_table(
            t3tex, "CLAHE alone: gains in noise, MA contrast and MA CNR (native and "
                   "$\\sigma_{add}=4$).", "tab:clahe"))
        # H1 verdict
        Lrows = t3[t3.method.str.startswith("A_L")]
        nat = Lrows[Lrows.sigma_add == 0]
        s4 = Lrows[Lrows.sigma_add == 4]
        cells = pd.concat([nat, s4])
        below = int((cells._cnr <= 1).sum())
        tot = len(cells)
        dmax = float(np.nanmax(cells._dauc)) if tot else math.nan
        ok_cnr = bool(tot) and below == tot
        ok_auc = bool(tot) and math.isfinite(dmax) and dmax <= 0.02
        verdict["H1"] = ("SUPPORTED" if ok_cnr and ok_auc else
                         "PARTLY SUPPORTED" if ok_cnr or ok_auc else "NOT SUPPORTED")
        verdict["H1_detail"] = (f"median MA CNR gain <= 1 in {below}/{tot} (clip x level) cells of "
                                f"L* CLAHE at native and sigma 4; largest AUC change {dmax:+.3f} "
                                f"(rule: <= +0.02)")
        c2 = t3[(t3.method == f"A_L_c{C.CLAHE_CLIP_MAIN:g}") & (t3.sigma_add == 0)]
        if len(c2):
            abstract.update({"clahe_noise_gain": float(c2._ng.iloc[0]),
                             "clahe_contrast_gain": float(c2._gc.iloc[0]),
                             "clahe_cnr_gain": float(c2._cnr.iloc[0])})
        # figure 2
        clips = list(C.CLAHE_CLIPS)
        fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.3))
        lcol = {0: "k", 2: "#4C72B0", 4: "#DD8452", 8: "#55A868"}
        for lev in sorted(t3.sigma_add.unique()):
            r = [t3[(t3.method == f"A_L_c{c:g}") & (t3.sigma_add == lev)] for c in clips]
            ok = [len(x) > 0 for x in r]
            if not any(ok):
                continue
            xs = [c for c, o in zip(clips, ok) if o]
            rr = [x.iloc[0] for x in r if len(x)]
            lab = "native" if lev == 0 else f"$\\sigma$={lev}"
            for a, k in zip(ax, ("_ng", "_gc", "_cnr")):
                y = [q[k] for q in rr]
                lo = [q[k] - q[k + "_lo"] for q in rr]
                hi = [q[k + "_hi"] - q[k] for q in rr]
                a.errorbar(xs, y, yerr=[lo, hi], marker="o", ms=3, lw=1, capsize=2,
                           color=lcol.get(lev, "grey"), label=lab)
        ax[0].plot(clips, [c + 1 for c in clips], "k--", lw=0.7, label="clip + 1")
        ax[2].axhline(1.0, color="r", lw=0.7)
        for a, t in zip(ax, ("flat-retina noise gain", "MA contrast gain", "MA CNR gain")):
            a.set_xlabel("CLAHE clip limit (L*)")
            a.set_title(t)
        ax[0].legend(frameon=False)
        fig.tight_layout()
        savefig(fig, out, "fig2_clahe")
        plt.close(fig)

    # ---------------------------------------------------------------- Experiment B
    pb = C.OUT_DIR / "5_benchmark" / "expB_rows.csv"
    if not pb.is_file():
        P("\n[!] Experiment B results not found: run 5_benchmark_pipelines.py")
    else:
        B = pd.read_csv(pb)
        base = sel(B, "B0", None, "dn") if False else B[(B.pid == "B0") & (B.stage == "dn")]
        B = B.join(base.set_index(["stem", "level"])["PSNR_ref"].rename("PSNR_B0"),
                   on=["stem", "level"])
        B["dPSNR"] = B.PSNR_ref - B.PSNR_B0
        npzB = load_npz_all(C.OUT_DIR / "5_benchmark" / "per_image", B.stem.unique())
        pids = [p for p in ORDER if p in set(B.pid)]
        levels = sorted(B.level.unique())
        P(f"\n4. EXPERIMENT B - PIPELINES ({B.stem.nunique()} images). "
          f"Medians [95% CI] over images; dn = after denoising, full = after CLAHE.")
        tables, med = {}, {}
        for lev in levels:
            rows = []
            auc0 = pooled_auc(npzB, f"B0|{lev}|dn", 0)[0]
            for pid in pids:
                dn, fu = sel(B, pid, lev, "dn"), sel(B, pid, lev, "full")
                if dn.empty and fu.empty:
                    continue
                af = pooled_auc(npzB, f"{pid}|{lev}|full", args.nboot_auc) if len(fu) else (
                    math.nan,) * 4
                ad = pooled_auc(npzB, f"{pid}|{lev}|dn", 0) if len(dn) else (math.nan,) * 4
                r = {"pid": pid, "name": SHORT.get(pid, pid),
                     "dPSNR_dn": dn.dPSNR.median() if len(dn) else math.nan,
                     "SSIM_dn": dn.SSIM_ref.median() if len(dn) else math.nan,
                     "R_MA_dn": dn.R_MA.median() if len(dn) else math.nan,
                     "CNR_dn": dn.CNR_gain.median() if len(dn) else math.nan,
                     "thin_ret_dn": dn.thin_ret.median() if len(dn) else math.nan,
                     "dAUC_dn": ad[0] - auc0,
                     "R_MA": fu.R_MA.median() if len(fu) else math.nan,
                     "CNR": fu.CNR_gain.median() if len(fu) else math.nan,
                     "L_SSIM": fu.L_SSIM.median() if len(fu) else math.nan,
                     "thin_ret": fu.thin_ret.median() if len(fu) else math.nan,
                     "thin_CNR": fu.thin_CNR_gain.median() if len(fu) else math.nan,
                     "dAUC": af[0] - auc0, "AUC": af[0], "AUC_lo": af[1], "AUC_hi": af[2],
                     "dE00": fu.dE00.median() if len(fu) else math.nan,
                     "CII": fu.CII.median() if len(fu) else math.nan,
                     "EME": fu.EME.median() if len(fu) else math.nan,
                     "time_s": (dn if len(dn) else fu).time_s.median()}
                for k, src in (("R_MA", fu), ("CNR", fu), ("R_MA_dn", dn)):
                    col = {"R_MA": "R_MA", "CNR": "CNR_gain", "R_MA_dn": "R_MA"}[k]
                    _, lo, hi, _ = mci(src[col]) if len(src) else (0, math.nan, math.nan, "")
                    r[k + "_lo"], r[k + "_hi"] = lo, hi
                rows.append(r)
            T = pd.DataFrame(rows)
            tables[lev] = T
            T.to_csv(out / f"table4_pipelines_sigma{lev}.csv", index=False, float_format="%.5g")
            P(f"\n  sigma_add = {lev}")
            P(f"  {'pid':8s} {'dPSNR':>6s} {'R_MA.dn':>14s} {'CNR.dn':>6s} {'R_MA.full':>16s} "
              f"{'CNR.full':>16s} {'L-SSIM':>6s} {'thin':>5s} {'dAUC':>6s} {'dE00':>5s} "
              f"{'CII':>5s} {'t(s)':>5s}")
            for r in rows:
                f3 = lambda k: (f"{r[k]:.3f} [{r[k + '_lo']:.2f},{r[k + '_hi']:.2f}]"
                                if math.isfinite(r[k]) else "-")
                P(f"  {r['pid']:8s} {r['dPSNR_dn']:6.2f} {f3('R_MA_dn'):>14s} {r['CNR_dn']:6.2f} "
                  f"{f3('R_MA'):>16s} {f3('CNR'):>16s} {r['L_SSIM']:6.3f} {r['thin_ret']:5.2f} "
                  f"{r['dAUC']:+6.3f} {r['dE00']:5.2f} {r['CII']:5.2f} {r['time_s']:5.1f}")
        main_lev = 4 if 4 in tables else levels[-1]
        T = tables[main_lev]
        tex = T[T.pid.isin(MAIN_PIDS)][["name", "dPSNR_dn", "R_MA", "CNR", "L_SSIM", "thin_ret",
                                        "dAUC", "dE00", "CII"]].copy()
        for c in tex.columns[1:]:
            tex[c] = tex[c].map(lambda v: "-" if not np.isfinite(v) else f"{v:.2f}"
                                if c not in ("R_MA", "L_SSIM", "thin_ret", "dAUC") else f"{v:.3f}")
        U.atomic_write_text(out / "table4_pipelines_main.tex", latex_table(
            tex, f"Pipelines at $\\sigma_{{add}}={main_lev}$ (medians over images). R\\_MA: MA "
                 "contrast retention vs. ideal enhancement; CNR: MA per-pixel CNR gain.",
            "tab:main"))

        # tests: P vs each baseline -------------------------------------------------
        from scipy.stats import wilcoxon, kendalltau
        trows = []
        if "P" in pids:
            for lev in levels:
                for metric, stage in TEST_METRICS:
                    pv = sel(B, "P", lev, stage).set_index("stem")[metric]
                    res = []
                    for b in [p for p in pids if p not in ("P",) and not p.startswith("P_")]:
                        bv = sel(B, b, lev, stage).set_index("stem")[metric]
                        j = pd.concat([pv, bv], axis=1, keys=["p", "b"]).dropna()
                        if len(j) < 6 or np.allclose(j.p - j.b, 0):
                            continue
                        try:
                            stat, p = wilcoxon(j.p, j.b, zero_method="wilcox")
                        except ValueError:
                            p = math.nan
                        res.append({"level": lev, "metric": f"{metric}.{stage}", "vs": b,
                                    "n": len(j), "median_P": j.p.median(), "median_base": j.b.median(),
                                    "median_diff": (j.p - j.b).median(), "p": p})
                    hp = U.holm([r["p"] for r in res])
                    for r, h in zip(res, hp):
                        r["p_holm"] = h
                    trows += res
        tt = pd.DataFrame(trows)
        tt.to_csv(out / "tests_P_vs_baselines.csv", index=False, float_format="%.5g")
        if len(tt):
            P(f"\n5. TESTS: proposed P vs each baseline at sigma_add = {main_lev} "
              "(paired Wilcoxon, Holm across baselines)")
            for (mtr), g in tt[tt.level == main_lev].groupby("metric"):
                P(f"  {mtr}: " + "; ".join(f"vs {r.vs}: diff {r.median_diff:+.3f} "
                                            f"(p_holm {r.p_holm:.2g})" for r in g.itertuples()))
        # Kendall tau (H3) -------------------------------------------------------------
        P("\n6. PSNR vs MA RETENTION (H3): Kendall tau between denoiser rankings "
          f"({', '.join(p for p in H3_SET if p in pids)})")
        ktab = []
        for lev in levels:
            Tl = tables[lev]
            d = Tl[Tl.pid.isin(H3_SET)].dropna(subset=["dPSNR_dn", "R_MA_dn"])
            if len(d) >= 4:
                tau, p = kendalltau(d.dPSNR_dn, d.R_MA_dn)
                ktab.append({"level": lev, "tau": tau, "p": p, "n_methods": len(d),
                             "psnr_rank": " > ".join(d.sort_values("dPSNR_dn", ascending=False).pid),
                             "retention_rank": " > ".join(d.sort_values("R_MA_dn",
                                                                        ascending=False).pid)})
                P(f"  sigma {lev}: tau = {tau:+.2f} (p {p:.2g}, {len(d)} denoisers)")
                P(f"     by PSNR gain : {ktab[-1]['psnr_rank']}")
                P(f"     by retention : {ktab[-1]['retention_rank']}")
        pd.DataFrame(ktab).to_csv(out / "kendall_psnr_vs_retention.csv", index=False, float_format="%.5g")
        k4 = [k for k in ktab if k["level"] == main_lev]
        if k4:
            verdict["H3"] = "SUPPORTED" if k4[0]["tau"] < 0.5 else "NOT SUPPORTED"
            verdict["H3_detail"] = (f"Kendall tau at sigma {main_lev} = {k4[0]['tau']:+.2f} "
                                    "(rule: < 0.5)")
            abstract["kendall_tau"] = k4[0]["tau"]
        # Pareto (H4) ----------------------------------------------------------------------
        P("\n7. PARETO FRONT of the main pipelines (full pipeline): maximise MA retention AND "
          "MA CNR gain")
        P(f"   'ok' = denoising stage keeps R_MA^dn >= {C.RETENTION_FLOOR} and the CNR gain "
          "beats CLAHE alone (B1)")
        par = []
        for lev in levels:
            if lev == 0:
                continue
            Tl = tables[lev]
            Tl = Tl[Tl.pid.isin(COMPETE)].dropna(subset=["R_MA", "CNR"])
            cnr_b1 = Tl[Tl.pid == "B1"].CNR.iloc[0] if (Tl.pid == "B1").any() else math.nan
            for r in Tl.itertuples():
                dom = ((Tl.R_MA >= r.R_MA) & (Tl.CNR >= r.CNR)
                       & ((Tl.R_MA > r.R_MA) | (Tl.CNR > r.CNR))).any()
                ok_dn = bool(np.isfinite(r.R_MA_dn) and r.R_MA_dn >= C.RETENTION_FLOOR)
                ok_cnr = bool(np.isfinite(cnr_b1) and r.CNR > cnr_b1)
                par.append({"level": lev, "pid": r.pid, "R_MA": r.R_MA, "CNR": r.CNR,
                            "R_MA_dn": r.R_MA_dn, "thin_ret": r.thin_ret, "L_SSIM": r.L_SSIM,
                            "dE00": r.dE00, "pareto": int(not dom),
                            "denoiser": int(r.pid in H3_SET),
                            "feasible": int(r.pid in H3_SET and ok_dn and ok_cnr)})
            front = [q["pid"] for q in par if q["level"] == lev and q["pareto"]]
            feas = [q["pid"] for q in par if q["level"] == lev and q["feasible"]]
            P(f"  sigma {lev}: front = {front};  ok = {feas}")
        pd.DataFrame(par).to_csv(out / "pareto.csv", index=False, float_format="%.5g")
        pm = [q for q in par if q["level"] == main_lev]
        Tm = tables[main_lev].set_index("pid")
        if any(q["pid"] == "P" for q in pm):
            pP = next(q for q in pm if q["pid"] == "P")
            feas = [q for q in pm if q["feasible"]]
            best_thin = max(feas, key=lambda q: q["thin_ret"])["pid"] if feas else None
            best_ls = max(feas, key=lambda q: q["L_SSIM"])["pid"] if feas else None
            ok_front = bool(pP["pareto"])
            de_b1 = Tm.loc["B1", "dE00"] if "B1" in Tm.index else math.nan
            ok_col = bool(np.isfinite(de_b1) and pP["dE00"] <= de_b1 + 1.0)
            n_b = int(best_thin == "P") + int(best_ls == "P")
            verdict["H4"] = ("SUPPORTED" if ok_front and n_b == 2 and ok_col else
                             "PARTLY SUPPORTED" if ok_front or n_b > 0 else "NOT SUPPORTED")
            verdict["H4_detail"] = (f"(a) P on the Pareto front: {ok_front}; (b) P itself 'ok': "
                                    f"{bool(pP['feasible'])}, best thin-vessel among 'ok' = "
                                    f"{best_thin}, best L-SSIM among 'ok' = {best_ls}; (c) dE00 P "
                                    f"{pP['dE00']:.2f} vs B1 {de_b1:.2f}: {ok_col}")
            abstract.update({"P_R_MA": Tm.loc["P", "R_MA"], "P_R_MA_dn": Tm.loc["P", "R_MA_dn"],
                             "P_CNR": Tm.loc["P", "CNR"], "P_thin": Tm.loc["P", "thin_ret"],
                             "P_dE00": Tm.loc["P", "dE00"]})
            if "B1" in Tm.index:
                abstract["B1_CNR"] = Tm.loc["B1", "CNR"]
            fx = Tm.loc[[p for p in FIXED if p in Tm.index]]
            if len(fx):
                abstract["fixed_max_dPSNR"] = float(fx.dPSNR_dn.max())
        # ablations ---------------------------------------------------------------------------
        abl = [p for p in ["P"] + ABLATIONS if p in Tm.index]
        if len(abl) > 1:
            P(f"\n7b. ABLATIONS of P at sigma_add = {main_lev} (medians)")
            P(f"  {'pid':8s} {'R_MA.dn':>7s} {'R_MA':>6s} {'CNR':>5s} {'thin':>5s} {'L-SSIM':>6s} "
              f"{'dE00':>5s} {'dPSNR':>6s}  what changes")
            what = {"P": "proposed", "P_blend": "BM3D(sigma) blended back (alpha*)",
                    "P_nlm": "tuned NLM instead of BM3D", "P_nofov": "no FOV filling",
                    "P_c1": "clip 1", "P_c1.5": "clip 1.5", "P_c3": "clip 3"}
            arows = []
            for p in abl:
                r = Tm.loc[p]
                arows.append({"pid": p, "R_MA_dn": r.R_MA_dn, "R_MA": r.R_MA, "CNR": r.CNR,
                              "thin_ret": r.thin_ret, "L_SSIM": r.L_SSIM, "dE00": r.dE00,
                              "dPSNR_dn": r.dPSNR_dn, "what": what.get(p, "")})
                P(f"  {p:8s} {r.R_MA_dn:7.3f} {r.R_MA:6.3f} {r.CNR:5.2f} {r.thin_ret:5.2f} "
                  f"{r.L_SSIM:6.3f} {r.dE00:5.2f} {r.dPSNR_dn:6.2f}  {what.get(p, '')}")
            pd.DataFrame(arows).to_csv(out / "ablations.csv", index=False, float_format="%.5g")
        # H2 (native) ---------------------------------------------------------------------
        if 0 in tables:
            T0 = tables[0].set_index("pid")
            fr = [T0.loc[p, "R_MA_dn"] for p in FIXED if p in T0.index]
            cr = [T0.loc[p, "R_MA_dn"] for p in CALIB if p in T0.index]
            spread = []
            for p in FIXED:
                v = [tables[l].set_index("pid").loc[p, "R_MA_dn"] for l in levels
                     if p in set(tables[l].pid)]
                if v:
                    spread.append(f"{p} {min(v):.2f}-{max(v):.2f}")
            if fr and cr:
                verdict["H2"] = ("SUPPORTED" if max(fr) < 0.95 and min(cr) >= 0.95 else
                                 "PARTLY SUPPORTED" if np.median(fr) < np.median(cr)
                                 else "NOT SUPPORTED")
                verdict["H2_detail"] = (f"native R_MA^dn: fixed filters {min(fr):.3f}-{max(fr):.3f};"
                                        f" calibrated {min(cr):.3f}-{max(cr):.3f}; fixed-filter "
                                        f"R_MA^dn across levels: {'; '.join(spread)}")
                abstract["fixed_loss_pct_min_max"] = (round(float(100 * (1 - max(fr))), 1),
                                                      round(float(100 * (1 - min(fr))), 1))
        # sensitivity ---------------------------------------------------------------------------
        P("\n8. SENSITIVITY ANALYSES (sigma_add = %d)" % main_lev)
        keep = [s for s in B.stem.unique() if s not in flagged]
        for pid in [p for p in ["B5", "B6", "B8", "P"] if p in pids]:
            g = sel(B, pid, main_lev, "full")
            gk = g[g.stem.isin(keep)]
            P(f"  without {len(flagged & set(B.stem))} flagged images: {pid} R_MA "
              f"{g.R_MA.median():.3f} -> {gk.R_MA.median():.3f}; CNR {g.CNR_gain.median():.2f} -> "
              f"{gk.CNR_gain.median():.2f}")
        sens = []
        allareas = np.concatenate([npzB[s]["ma_area"][npzB[s]["elig"]] for s in npzB]) if npzB else []
        terc = np.percentile(allareas, [33.3, 66.7]) if len(allareas) else [0, 0]
        for pid in [p for p in ["B4", "B5", "B6", "B8", "P"] if p in pids]:
            for stage in ("dn", "full"):
                key = f"{pid}|{main_lev}|{stage}|C"
                rk = sel(B, pid, main_lev, stage).ref_key
                if not len(rk):
                    continue
                rk = rk.iloc[0]
                vals = {"all": [], "not_near_vessel": [], "small": [], "medium": [], "large": []}
                for s, d in npzB.items():
                    if key not in d or rk not in d and rk != "C0":
                        continue
                    ref = d["C0"] if rk == "C0" else d[rk]
                    e = d["elig"]
                    a = d["ma_area"]
                    for name, m in (("all", e), ("not_near_vessel", e & ~d["ma_near_vessel"]),
                                    ("small", e & (a <= terc[0])),
                                    ("medium", e & (a > terc[0]) & (a <= terc[1])),
                                    ("large", e & (a > terc[1]))):
                        if m.sum() >= 1 and abs(ref[m].mean()) > 1e-6:
                            vals[name].append(d[key][m].mean() / ref[m].mean())
                rec = {"pid": pid, "stage": stage}
                rec.update({k: float(np.median(v)) if v else math.nan for k, v in vals.items()})
                sens.append(rec)
                P(f"  {pid:4s} {stage:4s} R_MA all {rec['all']:.3f} | not near vessel "
                  f"{rec['not_near_vessel']:.3f} | MA size small/medium/large "
                  f"{rec['small']:.3f}/{rec['medium']:.3f}/{rec['large']:.3f}")
        pd.DataFrame(sens).to_csv(out / "sensitivity.csv", index=False, float_format="%.5g")
        P(f"  (MA size terciles: <= {terc[0]:.0f} px, <= {terc[1]:.0f} px, larger)")

        # figures ----------------------------------------------------------------------------------
        def pareto_ax(ax, lev, labels=True):
            Tl = tables[lev]
            Tl = Tl[Tl.pid.isin(COMPETE)].dropna(subset=["R_MA", "CNR"])
            okset = {q["pid"] for q in par if q["level"] == lev and q["feasible"]}
            front = {q["pid"] for q in par if q["level"] == lev and q["pareto"]}
            fr = Tl[Tl.pid.isin(front)].sort_values("R_MA")
            ax.plot(fr.R_MA, fr.CNR, "-", color="0.75", lw=0.8, zorder=0)
            for r in Tl.itertuples():
                c = COL.get(r.pid, "k")
                ax.errorbar(r.R_MA, r.CNR, xerr=[[r.R_MA - r.R_MA_lo], [r.R_MA_hi - r.R_MA]],
                            yerr=[[r.CNR - r.CNR_lo], [r.CNR_hi - r.CNR]], fmt="o",
                            ms=5 if r.pid == "P" else 4, color=c, elinewidth=0.6, capsize=1.5,
                            mfc=c if (r.pid in okset or r.pid not in H3_SET) else "white",
                            mec="k" if r.pid == "P" else c, mew=0.8)
            if labels:
                xr = max(Tl.R_MA.max() - Tl.R_MA.min(), 1e-6)
                yr = max(Tl.CNR.max() - Tl.CNR.min(), 1e-6)
                placed = []
                offs = [(3, 3), (3, -8), (-12, 3), (-12, -8), (3, 10)]
                for r in Tl.sort_values("CNR", ascending=False).itertuples():
                    near = sum(1 for (px, py) in placed
                               if abs(px - r.R_MA) / xr < 0.05 and abs(py - r.CNR) / yr < 0.06)
                    ax.annotate(r.pid, (r.R_MA, r.CNR), fontsize=6,
                                xytext=offs[min(near, len(offs) - 1)], textcoords="offset points")
                    placed.append((r.R_MA, r.CNR))
            ax.axhline(1, color="grey", lw=0.6, ls=":")
            ax.set_xlabel("MA contrast retention (full pipeline)")
            ax.set_ylabel("MA per-pixel CNR gain")
            ax.set_title(f"$\\sigma_{{add}}$ = {lev}")

        fig, ax = plt.subplots(figsize=(3.5, 3.0))
        pareto_ax(ax, main_lev)
        fig.tight_layout()
        savefig(fig, out, "fig4_pareto")
        plt.close(fig)
        nz = [l for l in levels if l > 0]
        fig, axs = plt.subplots(1, len(nz), figsize=(2.4 * len(nz), 2.4))
        for a, l in zip(np.atleast_1d(axs), nz):
            pareto_ax(a, l, labels=(l == main_lev))
        fig.tight_layout()
        savefig(fig, out, "fig4_pareto_levels")
        plt.close(fig)
        fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.6))
        for pid in [p for p in H3_SET if p in pids]:
            xs, y1, y2 = [], [], []
            for lev in levels:
                r = tables[lev][tables[lev].pid == pid]
                if len(r):
                    xs.append(lev)
                    y1.append(r.R_MA_dn.iloc[0])
                    y2.append(r.CNR.iloc[0])
            ax[0].plot(xs, y1, "o-", ms=3, lw=1.6 if pid == "P" else 0.9,
                       color=COL.get(pid, "k"), label=SHORT.get(pid, pid))
            ax[1].plot([x for x, v in zip(xs, y2) if np.isfinite(v)],
                       [v for v in y2 if np.isfinite(v)], "o-", ms=3,
                       lw=1.6 if pid == "P" else 0.9, color=COL.get(pid, "k"))
        for lev_b in ("B1",):
            ys = [tables[l][tables[l].pid == lev_b].CNR.iloc[0] for l in levels
                  if l > 0 and len(tables[l][tables[l].pid == lev_b])]
            ax[1].plot([l for l in levels if l > 0][:len(ys)], ys, "k--", lw=0.8,
                       label="CLAHE only")
        ax[0].set_xlabel("$\\sigma_{add}$ (grey levels; 0 = native)")
        ax[0].set_ylabel("MA contrast retention (denoising stage)")
        ax[1].set_xlabel("$\\sigma_{add}$ (grey levels)")
        ax[1].set_ylabel("MA CNR gain (full pipeline)")
        h0, l0 = ax[0].get_legend_handles_labels()
        h1, l1 = ax[1].get_legend_handles_labels()
        fig.legend(h0 + h1, l0 + l1, loc="lower center", ncol=5, frameon=False,
                   bbox_to_anchor=(0.5, 0.0))
        fig.tight_layout(rect=(0, 0.13, 1, 1))
        savefig(fig, out, "fig5_levels")
        plt.close(fig)
        if 0 in tables:
            T0 = tables[0]
            d = T0[T0.pid.isin(H3_SET)].dropna(subset=["R_MA_dn"])
            fig, ax = plt.subplots(figsize=(3.5, 2.4))
            ax.bar(range(len(d)), d.R_MA_dn, color=[COL.get(p, "k") for p in d.pid],
                   yerr=[d.R_MA_dn - d.R_MA_dn_lo, d.R_MA_dn_hi - d.R_MA_dn], capsize=2)
            ax.set_xticks(range(len(d)))
            ax.set_xticklabels(d.pid, rotation=0)
            ax.axhline(1.0, color="k", lw=0.6)
            ax.set_ylim(max(0, d.R_MA_dn.min() - 0.15), 1.05)
            ax.set_ylabel("MA contrast retention at native noise")
            fig.tight_layout()
            savefig(fig, out, "fig_native_retention")
            plt.close(fig)
        Tm = tables[main_lev]
        d = Tm[Tm.pid.isin(H3_SET)].dropna(subset=["dPSNR_dn", "R_MA_dn"])
        fig, ax = plt.subplots(figsize=(3.5, 2.6))
        for r in d.itertuples():
            ax.scatter(r.dPSNR_dn, r.R_MA_dn, color=COL.get(r.pid, "k"), s=18)
            ax.annotate(r.pid, (r.dPSNR_dn, r.R_MA_dn), fontsize=6, xytext=(3, 2),
                        textcoords="offset points")
        ax.set_xlabel(f"PSNR gain of denoising (dB), $\\sigma_{{add}}$={main_lev}")
        ax.set_ylabel("MA contrast retention (denoising stage)")
        if k4:
            ax.set_title(f"Kendall $\\tau$ = {k4[0]['tau']:+.2f}")
        fig.tight_layout()
        savefig(fig, out, "fig_psnr_vs_retention")
        plt.close(fig)
        fig, ax = plt.subplots(figsize=(7.2, 2.2))
        w = 0.8 / max(1, len(nz))
        pl = [p for p in MAIN_PIDS if p in pids and p != "B0"]
        for i, l in enumerate(nz):
            Tl = tables[l].set_index("pid")
            ax.bar(np.arange(len(pl)) + i * w, [Tl.loc[p, "dAUC"] if p in Tl.index else np.nan
                                               for p in pl], w, label=f"$\\sigma$={l}")
        ax.set_xticks(np.arange(len(pl)) + w * (len(nz) - 1) / 2)
        ax.set_xticklabels(pl)
        ax.axhline(0, color="k", lw=0.6)
        ax.set_ylabel("$\\Delta$AUC vs. input (fixed LoG detector)")
        ax.legend(frameon=False, ncol=len(nz))
        fig.tight_layout()
        savefig(fig, out, "fig_auc")
        plt.close(fig)

    # ---------------------------------------------------------------- verdicts + abstract
    P("\n9. HYPOTHESES (pre-registered criteria, report Sec 3.3)")
    for h in ("H1", "H2", "H3", "H4"):
        P(f"  {h}: {verdict.get(h, 'not evaluated')}   {verdict.get(h + '_detail', '')}")
    P("\n10. NUMBERS FOR THE ABSTRACT (copy only these; check each against the tables)")
    for k, v in abstract.items():
        P(f"  {k:22s} = {v if not isinstance(v, float) else round(v, 3)}")
    P(f"\ntime {time.time() - t0:.0f} s")
    txt = "\n".join(S) + "\n"
    U.atomic_write_text(out / "results_summary.txt", txt)
    U.atomic_save_json(out / "verdicts.json", {"verdict": verdict, "abstract": abstract})
    print("\n" + txt)
    return 0


if __name__ == "__main__":
    sys.exit(main())
