import argparse
import sys
import time

import numpy as np
import pandas as pd

import ioegc_utils as U
import ioegc_config as C


def main():
    ap = argparse.ArgumentParser(description="Experiment A (CLAHE alone)")
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--redo", action="store_true")
    args = ap.parse_args()
    out = U.start_stage("3_clahe")
    t0 = time.time()
    ev = [r for r in U.read_csv_rows(C.OUT_DIR / "1_data" / "eval_images.csv")
          if r["in_eval"] == "1"]
    if not ev:
        raise SystemExit("ERROR: run 1_prepare_data.py first (no EVAL images)")
    specs = U.clahe_specs()
    cfg = U.config_hash({"exp": "A", "pids": [s["pid"] for s in specs],
                         "levels": C.NOISE_LEVELS})
    pdir = out / "per_image"
    pdir.mkdir(exist_ok=True)
    tasks = [{"exp": "A", "ctx_path": r["ctx_path"], "master_path": r["master_path"],
              "grade": r["grade"], "specs": specs, "levels": list(C.NOISE_LEVELS),
              "out_dir": str(pdir), "cfg": cfg}
             for r in ev if args.redo or not U.task_done(pdir, r["stem"], cfg, src=[r["ctx_path"]])]
    workers = U.default_workers(args.workers)
    print(f"  EVAL images {len(ev)}, to run {len(tasks)}, specs "
          f"{[s['pid'] for s in specs]}, levels {C.NOISE_LEVELS}, {workers} workers")
    for _ in U.run_pool(U.evaluate_image_task, tasks, workers, "expA"):
        pass
    frames = [pd.read_csv(pdir / f"{r['stem']}.csv") for r in ev
              if (pdir / f"{r['stem']}.csv").is_file()]
    if not frames:
        raise SystemExit("ERROR: no results")
    df = pd.concat(frames, ignore_index=True)
    df.to_csv(out / "expA_rows.csv", index=False)
    df["noise_gain"] = np.where(df.level == 0, df.imm_gain, df.G_N)
    df["cnr"] = np.where(df.level == 0, df.CNR_gain_imm, df.CNR_gain)
    df["thin_cnr"] = np.where(df.level == 0, df.thin_G / df.imm_gain, df.thin_CNR_gain)
    T = ["=" * 78, f"EXPERIMENT A - CLAHE ALONE   quick medians over {df.stem.nunique()} images "
         f"({time.strftime('%Y-%m-%d %H:%M')})", "=" * 78,
         "noise gain: native = Immerkaer ratio; noisy = paired-noise ratio.  "
         "CNR = MA contrast gain / noise gain (H1: <= 1)", ""]
    T.append(f"  {'pid':10s} {'level':>5s} {'noise':>7s} {'G_C':>7s} {'CNR':>7s} "
             f"{'thinCNR':>8s} {'dE00':>6s} {'CII':>6s} {'EME':>6s} {'EME_in':>7s}")
    full = df[df.stage == "full"]
    for (pid, lev), g in full.groupby(["pid", "level"]):
        T.append(f"  {pid:10s} {lev:5d} {g.noise_gain.median():7.3f} {g.G_C.median():7.3f} "
                 f"{g.cnr.median():7.3f} {g.thin_cnr.median():8.3f} {g.dE00.median():6.2f} "
                 f"{g.CII.median():6.2f} {g.EME.median():6.2f} {g.EME_in.median():7.2f}")
    T.append("")
    T.append(f"time {time.time() - t0:.0f} s")
    txt = "\n".join(T) + "\n"
    U.atomic_write_text(out / "expA_quick_summary.txt", txt)
    print("\n" + txt)
    return 0


if __name__ == "__main__":
    sys.exit(main())
