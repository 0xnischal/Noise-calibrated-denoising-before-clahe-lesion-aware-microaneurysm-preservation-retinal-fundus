import argparse
import os
import sys
import time

import numpy as np
import pandas as pd

import ioegc_utils as U
import ioegc_config as C


def main():
    ap = argparse.ArgumentParser(description="Experiment B (pipelines)")
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--redo", action="store_true")
    ap.add_argument("--no-ablations", action="store_true")
    ap.add_argument("--with-dncnn", action="store_true")
    ap.add_argument("--dncnn-ckpt", default="")
    ap.add_argument("--max-images", type=int, default=0)
    args = ap.parse_args()
    out = U.start_stage("5_benchmark")
    t0 = time.time()
    fp = C.OUT_DIR / "2_tuning" / "frozen_params.json"
    if not fp.is_file():
        raise SystemExit("ERROR: run 2_tune_parameters.py first (frozen_params.json missing)")
    frozen = U.load_json(fp)
    if bool(frozen.get("bm3d_fast", False)) != bool(C.BM3D_FAST):
        raise SystemExit("ERROR: BM3D mode differs from the tuning run "
                         f"(tuning fast={frozen.get('bm3d_fast')}, now fast={C.BM3D_FAST}). "
                         "Set IOEGC_BM3D_FAST the same way as for 2_.")
    ck = args.dncnn_ckpt or str(C.OUT_DIR / "4_dncnn" / "best.pt")
    if args.with_dncnn and not os.path.isfile(ck):
        raise SystemExit(f"ERROR: --with-dncnn but no checkpoint at {ck} "
                         "(run 4_train_dncnn.py or drop --with-dncnn)")
    print(f"  frozen params: lambda*={frozen['lambda_star']} k*={frozen['k_star']} "
          f"alpha*={frozen['alpha_star']}  (BM3D {'FAST' if C.BM3D_FAST else 'full'})")
    ev = [r for r in U.read_csv_rows(C.OUT_DIR / "1_data" / "eval_images.csv")
          if r["in_eval"] == "1"]
    if args.max_images:
        ev = ev[:args.max_images]
    specs = U.pipeline_specs(frozen, with_ablations=not args.no_ablations)
    cfg = U.config_hash({"exp": "B", "pids": [s["pid"] for s in specs],
                         "levels": C.NOISE_LEVELS, "frozen": [frozen["lambda_star"],
                                                              frozen["k_star"],
                                                              frozen["alpha_star"]],
                         "bm3d_fast": C.BM3D_FAST})
    pdir = out / "per_image"
    pdir.mkdir(exist_ok=True)
    tasks = [{"exp": "B", "ctx_path": r["ctx_path"], "master_path": r["master_path"],
              "grade": r["grade"], "specs": specs, "levels": list(C.NOISE_LEVELS),
              "out_dir": str(pdir), "cfg": cfg}
             for r in ev if args.redo or not U.task_done(pdir, r["stem"], cfg, src=[r["ctx_path"]])]
    workers = U.default_workers(args.workers)
    print(f"  EVAL images {len(ev)}, to run {len(tasks)}, pipelines "
          f"{[s['pid'] for s in specs]}, levels {C.NOISE_LEVELS}, {workers} workers")
    print("  BM3D dominates the time: roughly 16 BM3D calls per image.", flush=True)
    U.atomic_save_json(out / "run_meta.json", {"frozen": frozen, "cfg": cfg,
                                               "pids": [s["pid"] for s in specs],
                                               "levels": C.NOISE_LEVELS,
                                               "n_eval": len(ev), "started": time.ctime()})
    fails = [r["stem"] for r in U.run_pool(U.evaluate_image_task, tasks, workers, "expB")
             if not r.get("ok")]
    if fails:
        print(f"  [!] failed images: {fails}. Rerun the script to retry them.")

    # optional deep arm (main process, GPU if available) --------------------------
    if args.with_dncnn:
        try:
            deep = U.dncnn_load(ck)
            dspec = [s for s in U.pipeline_specs(frozen, False, True) if s["pid"] == "D2"]
            dcfg = cfg + "-D2"
            print(f"  D2 (DnCNN) on {deep['device']} from {ck}")
            for i, r in enumerate(ev, 1):
                if not args.redo and U.task_done(pdir, r["stem"], dcfg, "_D2", src=[r["ctx_path"], ck]):
                    continue
                t1 = time.time()
                U.evaluate_image({"exp": "B", "ctx_path": r["ctx_path"],
                                  "master_path": r["master_path"], "grade": r["grade"],
                                  "specs": dspec, "levels": list(C.NOISE_LEVELS),
                                  "out_dir": str(pdir), "cfg": dcfg, "suffix": "_D2"},
                                 deep=deep)
                print(f"  [D2] {i}/{len(ev)} {r['stem']} {time.time() - t1:.1f}s", flush=True)
        except Exception as e:
            import traceback
            traceback.print_exc()
            print(f"  [!] D2 skipped: {e}")

    frames = []
    for r in ev:
        for suf in ("", "_D2"):
            p = pdir / f"{r['stem']}{suf}.csv"
            if p.is_file():
                frames.append(pd.read_csv(p))
    if not frames:
        raise SystemExit("ERROR: no results")
    df = pd.concat(frames, ignore_index=True)
    df.to_csv(out / "expB_rows.csv", index=False)
    base = (df[(df.pid == "B0") & (df.stage == "dn")]
            .set_index(["stem", "level"])["PSNR_ref"].rename("PSNR_B0"))
    df = df.join(base, on=["stem", "level"])
    df["dPSNR"] = df.PSNR_ref - df.PSNR_B0
    T = ["=" * 78, f"EXPERIMENT B - quick medians over {df.stem.nunique()} images "
         f"({time.strftime('%Y-%m-%d %H:%M')})", "=" * 78,
         "dn = after denoising; full = after CLAHE. R_MA = MA contrast retention; CNR = MA "
         "per-pixel CNR gain;", "thin = thin-vessel retention; L-SSIM = lesion-region SSIM; "
         "dPSNR = PSNR gain of the dn stage vs the noisy input.", ""]
    for lev in sorted(df.level.unique()):
        T.append(f"sigma_add = {lev}")
        T.append(f"  {'pid':9s} {'dPSNR':>6s} {'R_MA.dn':>7s} {'CNR.dn':>7s} {'R_MA':>6s} "
                 f"{'CNR':>6s} {'thin':>6s} {'L-SSIM':>6s} {'dE00':>5s} {'CII':>5s} {'t(s)':>6s}")
        d = df[df.level == lev]
        for pid in [s["pid"] for s in specs] + ["D2"]:
            dn = d[(d.pid == pid) & (d.stage == "dn")]
            fu = d[(d.pid == pid) & (d.stage == "full")]
            if dn.empty and fu.empty:
                continue
            m = lambda x, k: x[k].median() if len(x) else np.nan
            T.append(f"  {pid:9s} {m(dn, 'dPSNR'):6.2f} {m(dn, 'R_MA'):7.3f} "
                     f"{m(dn, 'CNR_gain'):7.2f} {m(fu, 'R_MA'):6.3f} {m(fu, 'CNR_gain'):6.2f} "
                     f"{m(fu, 'thin_ret'):6.3f} {m(fu, 'L_SSIM'):6.3f} {m(fu, 'dE00'):5.2f} "
                     f"{m(fu, 'CII'):5.2f} {m(dn if len(dn) else fu, 'time_s'):6.1f}")
        T.append("")
    T.append(f"time {time.time() - t0:.0f} s")
    txt = "\n".join(T) + "\n"
    U.atomic_write_text(out / "expB_quick_summary.txt", txt)
    print("\n" + txt)
    return 0


if __name__ == "__main__":
    sys.exit(main())
