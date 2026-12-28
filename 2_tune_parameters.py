import argparse
import json
import sys
import time

import numpy as np
import pandas as pd

import ioegc_utils as U
import ioegc_config as C


def select(summ, method, level, fwhm, floor):
    s = summ[(summ.method == method) & (summ.level == level) & (summ.fwhm == fwhm)]
    if s.empty:
        return None, "no rows"
    feas = s[s.g_med >= floor]
    if len(feas):
        best = feas.sort_values(["CNR_gain", "pval"], ascending=[False, True]).iloc[0]
        return float(best.pval), "max CNR gain with g >= floor"
    best = s.sort_values("g_med", ascending=False).iloc[0]
    return float(best.pval), "WARNING: no setting reaches the floor; highest g taken"


def main():
    ap = argparse.ArgumentParser(description="Experiment C (tuning)")
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    out = U.start_stage("2_tuning")
    t0 = time.time()
    tune_rows = U.read_csv_rows(C.OUT_DIR / "1_data" / "tune_images.csv")
    if not tune_rows:
        raise SystemExit("ERROR: run 1_prepare_data.py first (no TUNE images)")
    levels = sorted(set([C.TUNE_LEVEL] + list(C.TUNE_SENS_LEVELS)))
    cfg = U.config_hash({"levels": levels, "bm3d_fast": C.BM3D_FAST, "exp": "C"})
    pdir = out / "per_image"
    pdir.mkdir(exist_ok=True)
    tasks = [{"ctx_path": r["ctx_path"], "master_path": r["master_path"], "levels": levels,
              "out_dir": str(pdir), "cfg": cfg}
             for r in tune_rows if not U.task_done(pdir, r["stem"], cfg, src=[r["ctx_path"]])]
    workers = U.default_workers(args.workers)
    print(f"  TUNE images {len(tune_rows)}, to run {len(tasks)}, levels {levels}, "
          f"BM3D {'FAST (hard thresholding only)' if C.BM3D_FAST else 'full'}, "
          f"{workers} workers")
    fails = [r for r in U.run_pool(U.tune_image_task, tasks, workers, "tune") if not r.get("ok")]
    if fails:
        print(f"  [!] {len(fails)} tuning images failed; continuing with the rest")
    frames = []
    for r in tune_rows:
        p = pdir / f"{r['stem']}.csv"
        if p.is_file() and p.stat().st_size > 0:
            frames.append(pd.read_csv(p))
    if not frames:
        raise SystemExit("ERROR: no tuning results")
    df = pd.concat(frames, ignore_index=True)
    df["pval"] = pd.to_numeric(df["pval"], errors="coerce")
    df.to_csv(out / "tuning_rows.csv", index=False)
    summ = (df.groupby(["level", "method", "pval", "fwhm"], dropna=False)
              .agg(g_med=("g_med", "median"), CNR_gain=("CNR_gain", "median"),
                   noise_ratio=("sigma_out", "median"), sigma_in=("sigma_in", "median"),
                   sigma_hat=("sigma_hat", "median"), n_crops=("g_med", "size"))
              .reset_index())
    summ["noise_ratio"] = summ["noise_ratio"] / summ["sigma_in"]
    summ.to_csv(out / "tuning_summary.csv", index=False)

    lvl, fw, floor = C.TUNE_LEVEL, C.TUNE_MA_PRIMARY_FWHM, C.RETENTION_FLOOR
    lam, why_l = select(summ, "bm3d", lvl, fw, floor)
    kst, why_k = select(summ, "nlm", lvl, fw, floor)
    alp, why_a = select(summ, "blend", lvl, fw, floor)
    sens = {f"lambda_star_floor_{f_:g}": select(summ, "bm3d", lvl, fw, f_)[0]
            for f_ in C.RETENTION_FLOOR_SENS}
    sens.update({f"lambda_star_level_{l_}": select(summ, "bm3d", l_, fw, floor)[0]
                 for l_ in C.TUNE_SENS_LEVELS})
    frozen = {"lambda_star": lam, "k_star": kst, "alpha_star": alp,
              "rule": f"max median CNR gain s.t. median g >= {floor} at sigma_add={lvl}, "
                      f"FWHM {fw:g} px", "why": {"lambda": why_l, "k": why_k, "alpha": why_a},
              "sensitivity": sens, "bm3d_fast": C.BM3D_FAST, "n_tune_images": len(frames),
              "created": time.strftime("%Y-%m-%d %H:%M:%S"), "cfg": cfg}
    fp = out / "frozen_params.json"
    if fp.is_file() and not args.force:
        old = U.load_json(fp)
        print(f"  frozen_params.json already exists (pre-registration): keeping it.\n"
              f"    existing lambda*={old.get('lambda_star')} k*={old.get('k_star')} "
              f"alpha*={old.get('alpha_star')}; this run would give lambda*={lam} k*={kst} "
              f"alpha*={alp}. Use --force to replace it.")
        frozen = old
    else:
        U.atomic_save_json(fp, frozen)

    # text summary ---------------------------------------------------------------------
    T = []
    P = T.append
    P("=" * 78)
    P(f"EXPERIMENT C - TUNING ({time.strftime('%Y-%m-%d %H:%M')})")
    P("=" * 78)
    P(f"TUNE images {len(frames)}; crops {int(summ.n_crops.max())} per setting; "
      f"BM3D {'FAST' if C.BM3D_FAST else 'full'}")
    P(f"rule: {frozen['rule']}")
    P(f"FROZEN: lambda* = {frozen['lambda_star']}   k* = {frozen['k_star']}   "
      f"alpha* = {frozen['alpha_star']}")
    P(f"why   : {frozen.get('why')}")
    P(f"sensitivity: {frozen.get('sensitivity')}")
    for level in levels:
        P("")
        P(f"sigma_add = {level}:  median over crops (g = retained MA contrast; CNR gain; "
          f"noise ratio = sigma_out/sigma_in)")
        P(f"  {'method':10s} {'param':>6s}  " + "  ".join(
            f"g@{f_:g}px CNR@{f_:g}px" for f_ in C.TUNE_MA_FWHM) + "   noise ratio")
        for (m, pv), grp in summ[summ.level == level].groupby(["method", "pval"], dropna=False):
            cells = []
            for f_ in C.TUNE_MA_FWHM:
                r = grp[grp.fwhm == f_]
                cells.append(f"{r.g_med.iloc[0]:6.3f} {r.CNR_gain.iloc[0]:8.2f}" if len(r)
                             else " " * 15)
            pvs = "" if pd.isna(pv) else f"{pv:g}"
            P(f"  {m:10s} {pvs:>6s}  " + "  ".join(cells)
              + f"   {grp.noise_ratio.median():.3f}")
    P("")
    P(f"time {time.time() - t0:.0f} s")
    txt = "\n".join(T) + "\n"
    U.atomic_write_text(out / "tuning_summary.txt", txt)
    print("\n" + txt)

    # figure ---------------------------------------------------------------------------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8))
    cols = {2: "#4C72B0", 4: "#DD8452", 8: "#55A868"}
    for level in levels:
        s = summ[(summ.method == "bm3d") & (summ.level == level) & (summ.fwhm == fw)
                 ].sort_values("pval")
        ax[0].plot(s.pval, s.g_med, "o-", color=cols.get(level, "k"), ms=3,
                   label=f"$\\sigma$={level}")
        ax[1].plot(s.pval, s.CNR_gain, "o-", color=cols.get(level, "k"), ms=3)
    for m, ls in (("gauss", ":"), ("median3", "--"), ("bilateral", "-.")):
        s = summ[(summ.method == m) & (summ.level == lvl) & (summ.fwhm == fw)]
        if len(s):
            ax[0].axhline(s.g_med.iloc[0], color="grey", ls=ls, lw=0.8, label=f"{m} ($\\sigma$={lvl})")
            ax[1].axhline(s.CNR_gain.iloc[0], color="grey", ls=ls, lw=0.8)
    ax[0].axhline(floor, color="r", lw=0.8)
    for a in ax:
        a.axvline(frozen["lambda_star"], color="r", ls=":", lw=0.8)
        a.set_xlabel("$\\lambda$ (BM3D $\\sigma_{psd} = \\lambda\\,\\hat\\sigma$)")
    ax[0].set_ylabel(f"retained MA contrast g ({fw:g} px)")
    ax[1].set_ylabel("per-pixel CNR gain")
    ax[0].legend(fontsize=6, frameon=False)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(out / f"fig_tuning.{ext}", dpi=600 if ext == "png" else None)
    plt.close(fig)
    return 0


if __name__ == "__main__":
    sys.exit(main())
