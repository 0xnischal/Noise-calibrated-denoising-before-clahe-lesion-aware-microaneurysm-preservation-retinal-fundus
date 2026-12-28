import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import cv2

import ioegc_utils as U
import ioegc_config as C


def pct(a, q):
    a = np.asarray([x for x in a if x is not None and math.isfinite(x)], float)
    return float(np.percentile(a, q)) if len(a) else math.nan


def qc_figures(out: Path, eval_rows, ma_rows, ctx_dir: Path, les, natives):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rng = np.random.default_rng(C.SEED)
    # MA patches -------------------------------------------------------------
    elig = [m for m in ma_rows if int(m["eligible"]) == 1]
    pick = [elig[i] for i in rng.permutation(len(elig))[:30]]
    if pick:
        fig, axes = plt.subplots(5, 6, figsize=(9, 7.8))
        imgs = {}
        for ax, m in zip(axes.ravel(), pick):
            st = m["stem"]
            if st not in imgs:
                r = next(e for e in eval_rows if e["stem"] == st)
                imgs[st] = (U.read_rgb(r["master_path"]), np.load(ctx_dir / f"{st}.npz"))
            rgb, z = imgs[st]
            cy, cx = int(round(m["cy"])), int(round(m["cx"]))
            h = 16
            y0, x0 = max(cy - h, 0), max(cx - h, 0)
            g = rgb[y0:y0 + 2 * h, x0:x0 + 2 * h, 1].astype(np.float32)
            lo, hi = np.percentile(g, 1), np.percentile(g, 99)
            ax.imshow(np.clip((g - lo) / max(hi - lo, 1), 0, 1), cmap="gray")
            mm = np.zeros(rgb.shape[:2], np.uint8)
            mm.ravel()[z["ma_idx"]] = 1
            ax.contour(mm[y0:y0 + 2 * h, x0:x0 + 2 * h], levels=[0.5], colors="r",
                       linewidths=0.6)
            ax.set_title(f"{st[-8:]}  C0={m['C0_green']:.1f}", fontsize=6)
            ax.axis("off")
        for ax in axes.ravel()[len(pick):]:
            ax.axis("off")
        fig.suptitle("Mapped expert MAs (green channel, red = mapped outline)", fontsize=9)
        fig.tight_layout()
        fig.savefig(out / "qc_ma_patches.png", dpi=200)
        plt.close(fig)
    # registration -------------------------------------------------------------
    sel = sorted(eval_rows, key=lambda r: r["reg_ncc"])[:2] + sorted(
        eval_rows, key=lambda r: -r["reg_ncc"])[:2]
    if sel:
        fig, axes = plt.subplots(len(sel), 3, figsize=(9, 3 * len(sel)))
        axes = np.atleast_2d(axes)
        for row, r in zip(axes, sel):
            st = r["stem"]
            master = U.read_rgb(r["master_path"])
            nat = U.read_rgb(r["src_image"])
            W = np.asarray(json.loads(r["reg_W"]), np.float32)
            warped = cv2.warpAffine(nat[..., 1], W, (master.shape[1], master.shape[0]),
                                    flags=cv2.INTER_AREA | cv2.WARP_INVERSE_MAP)
            row[0].imshow(master[..., 1], cmap="gray")
            row[1].imshow(warped, cmap="gray")
            d = np.abs(master[..., 1].astype(np.float32) - warped.astype(np.float32))
            row[2].imshow(np.clip(d * 4, 0, 255), cmap="magma")
            row[0].set_title(f"{st}: master green", fontsize=7)
            row[1].set_title(f"registered lesion image (NCC {r['reg_ncc']:.4f})", fontsize=7)
            row[2].set_title("|difference| x4", fontsize=7)
            for a in row:
                a.axis("off")
        fig.tight_layout()
        fig.savefig(out / "qc_registration.png", dpi=150)
        plt.close(fig)
    # regions --------------------------------------------------------------------
    if eval_rows:
        r = max(eval_rows, key=lambda e: e["n_ma_eligible"])
        rgb = U.read_rgb(r["master_path"]).astype(np.float32)
        z = np.load(ctx_dir / f"{r['stem']}.npz")
        H, W = z["fov"].shape
        ov = rgb.copy() * 0.7

        def paint(idx_or_mask, col, a=0.6):
            m = idx_or_mask if idx_or_mask.dtype == bool else np.zeros(H * W, bool)
            if idx_or_mask.dtype != bool:
                m[idx_or_mask] = True
                m = m.reshape(H, W)
            ov[m] = (1 - a) * ov[m] + a * np.array(col, np.float32)

        paint(z["flat"], (60, 90, 255), 0.25)
        paint(z["thin_idx"], (0, 255, 0), 0.8)
        paint(z["ma_idx"], (255, 0, 0), 0.9)
        neg = np.zeros(H * W, np.uint8)
        neg[z["neg_idx"]] = 1
        neg = cv2.dilate(neg.reshape(H, W), U.ellipse(7)) > 0
        paint(neg, (255, 255, 0), 0.9)
        fig, ax = plt.subplots(figsize=(7, 7))
        ax.imshow(np.clip(ov, 0, 255).astype(np.uint8))
        ax.set_title(f"{r['stem']}: flat retina (blue), thin vessels (green), MAs (red), "
                     f"detector negatives (yellow)", fontsize=7)
        ax.axis("off")
        fig.tight_layout()
        fig.savefig(out / "qc_regions.png", dpi=200)
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="IOEGC-19 data preparation")
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--n-tune", type=int, default=0)
    ap.add_argument("--redo", action="store_true")
    ap.add_argument("--skip-noise-profile", action="store_true")
    args = ap.parse_args()
    out = U.start_stage("1_data")
    t0 = time.time()
    workers = U.default_workers(args.workers)
    L = U.get_layout()
    print(f"  data root : {L['root']}")
    print(f"  masters   : {L['masters']}")
    print(f"  FOV masks : {L['mask_dir']}")
    masters = [p for p in U.list_images(L["masters"]) if p.suffix.lower() == ".png"]
    if not masters:
        masters = U.list_images(L["masters"])
    if not masters:
        raise SystemExit(f"ERROR: no masters in {L['masters']}")
    print(f"  masters found: {len(masters)}" + ("" if len(masters) == 800 else
                                                "   [!] expected 800"))
    master_by_stem = {p.stem: p for p in masters}
    grades = U.load_grades(L["grading"])
    print(f"  grades read for {sum(s in grades for s in master_by_stem)} masters")
    flags, flag_src = U.load_flags(L["grading"])
    print(f"  noise-analysis flags: {len(flags)} masters flagged"
          + (f" (from {flag_src})" if flag_src else " (noise_profile.csv not found)"))
    les = U.discover_lesion_files(L["ddr"])
    if les is None:
        raise SystemExit("ERROR: no lesion_segmentation folder found in "
                         f"{L['ddr']}. The MA masks are required.")
    print(f"  lesion folder: {les['base']}")
    for t in C.LESION_TYPES:
        print(f"    {t}: {len(les['masks'][t])} mask files")
    print(f"    lesion images: {len(les['images'])}")
    natives = U.discover_natives(L["grading"])
    print(f"  native images (train/valid/test): {len(natives)}")
    ma_stems = set(les["masks"]["MA"])
    lesion_masters = sorted(s for s in master_by_stem if s in ma_stems)
    print(f"  masters with an MA mask (EVAL candidates): {len(lesion_masters)}")
    if not lesion_masters:
        print("  examples of master stems:", list(master_by_stem)[:5])
        print("  examples of MA mask stems:", list(ma_stems)[:5])
        raise SystemExit("ERROR: no master has an MA mask with the same file stem.")
    if args.quick:
        lesion_masters = lesion_masters[:6]

    # 2. EVAL contexts -----------------------------------------------------------
    ctx_dir = out / "cache"
    ctx_dir.mkdir(exist_ok=True)
    tasks, cached = [], []
    for s in lesion_masters:
        lp = {t: les["masks"][t][s]["path"] for t in C.LESION_TYPES if s in les["masks"][t]}
        src = les["images"].get(s, {}).get("path") or natives.get(s)
        if src is None:
            print(f"  [!] {s}: no lesion image and no native image found, skipped")
            continue
        info_p = ctx_dir / f"{s}.info.json"
        if info_p.is_file() and (ctx_dir / f"{s}.npz").is_file() and not args.redo:
            cached.append(U.load_json(info_p))
            continue
        tasks.append({"stem": s, "master_path": str(master_by_stem[s]),
                      "mask_dir": str(L["mask_dir"]) if L["mask_dir"] else None,
                      "lesion_paths": lp, "src_image": src,
                      "out_npz": str(ctx_dir / f"{s}.npz")})
    print(f"\n  building EVAL contexts: {len(tasks)} to build, {len(cached)} cached, "
          f"{workers} workers")
    for r in U.run_pool(U.eval_context_task, tasks, workers, "context"):
        if r.get("ok"):
            t = next(x for x in tasks if x["stem"] == r["stem"])
            rec = {"info": r["info"], "ma_rows": r["ma_rows"], "src_image": t["src_image"],
                   "master_path": t["master_path"]}
            U.atomic_save_json(ctx_dir / f"{r['stem']}.info.json", rec)
            cached.append(rec)
    eval_rows, ma_rows, rejected = [], [], []
    for rec in sorted(cached, key=lambda r: r["info"]["stem"]):
        info = dict(rec["info"])
        s = info["stem"]
        info.update({"grade": grades.get(s, ""), "flag": flags.get(s, ""),
                     "lesion_split": les["masks"]["MA"][s]["split"],
                     "master_path": rec["master_path"], "src_image": rec["src_image"],
                     "ctx_path": str(ctx_dir / f"{s}.npz"),
                     "reg_W": json.dumps(np.asarray(info.pop("reg_W", [])).tolist())
                     if "reg_W" in info else ""})
        ok = info["reg_ncc"] >= C.REG_NCC_MIN and info["n_ma_eligible"] >= 1
        info["in_eval"] = int(ok)
        if not ok:
            rejected.append({"stem": s, "reason": (f"registration NCC {info['reg_ncc']:.3f}"
                                                   if info["reg_ncc"] < C.REG_NCC_MIN
                                                   else "no measurable MA")})
        eval_rows.append(info)
        for m in rec["ma_rows"]:
            m = dict(m)
            m["in_eval"] = int(ok)
            ma_rows.append(m)
    eval_stems = [r["stem"] for r in eval_rows if r["in_eval"]]
    print(f"  EVAL images: {len(eval_stems)}  (rejected {len(rejected)})")
    for rj in rejected:
        print(f"    rejected {rj['stem']}: {rj['reason']}")

    # 3. TUNE / TRAIN --------------------------------------------------------------
    others = sorted(s for s in master_by_stem if s not in ma_stems)
    rng = np.random.default_rng(C.SEED)
    n_tune = args.n_tune or C.N_TUNE
    by_grade = {}
    for s in others:
        by_grade.setdefault(grades.get(s, -1), []).append(s)
    real_grades = [g for g in by_grade if g >= 0] or list(by_grade)
    per = max(1, n_tune // max(1, len(real_grades)))
    tune = []
    for g in sorted(real_grades):
        lst = list(by_grade[g])
        rng.shuffle(lst)
        tune += lst[:per]
    rest = [s for s in others if s not in tune]
    rng.shuffle(rest)
    tune = sorted((tune + rest)[:n_tune])
    train = sorted(s for s in others if s not in tune)
    print(f"  TUNE: {len(tune)}   TRAIN (optional DnCNN): {len(train)}")
    tt = []
    for s in tune:
        npz = ctx_dir / f"tune_{s}.npz"
        if npz.is_file() and not args.redo:
            continue
        tt.append({"stem": s, "master_path": str(master_by_stem[s]),
                   "mask_dir": str(L["mask_dir"]) if L["mask_dir"] else None,
                   "out_npz": str(npz)})
    tune_info = []
    for r in U.run_pool(U.tune_context_task, tt, workers, "tune-context"):
        tune_info.append(r)
    tune_rows = []
    for s in tune:
        z = np.load(ctx_dir / f"tune_{s}.npz")
        tune_rows.append({"stem": s, "grade": grades.get(s, ""), "flag": flags.get(s, ""),
                          "n_crops": int(len(z["crops"])), "crop_size": int(z["crop_size"]),
                          "master_path": str(master_by_stem[s]),
                          "ctx_path": str(ctx_dir / f"tune_{s}.npz")})

    # 4. native noise profile ---------------------------------------------------------
    noise_rows = []
    if not args.skip_noise_profile:
        sel = masters[:60] if args.quick else masters
        nt = [{"master_path": str(p), "mask_dir": str(L["mask_dir"]) if L["mask_dir"] else None}
              for p in sel]
        print(f"\n  native noise profile of {len(nt)} masters")
        for r in U.run_pool(U.noise_profile_task, nt, workers, "noise"):
            r["grade"] = grades.get(r["stem"], "")
            r["subset"] = ("eval" if r["stem"] in eval_stems else "tune" if r["stem"] in tune
                           else "train" if r["stem"] in train else "lesion-rejected")
            noise_rows.append(r)
        noise_rows.sort(key=lambda r: r["stem"])
        U.atomic_save_csv(out / "native_noise.csv", noise_rows)

    # 5. save -------------------------------------------------------------------------------
    U.atomic_save_json(out / "subsets.json", {
        "eval": eval_stems, "tune": tune, "train": train, "rejected": rejected,
        "lesion_masters": lesion_masters, "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "data_root": str(L["root"]), "quick": args.quick, "cfg": U.config_hash()})
    cols = ["stem", "in_eval", "grade", "lesion_split", "flag", "reg_ncc", "reg_method",
            "reg_f_native_per_master", "reg_anisotropy", "reg_shear", "n_ma_mapped",
            "n_ma_eligible", "lesion_types", "flat_px", "thin_px", "thin_ring_px", "vessel_frac",
            "neg_points", "fov_source", "master_path", "src_image", "ctx_path", "reg_W"]
    U.atomic_save_csv(out / "eval_images.csv", eval_rows, cols)
    U.atomic_save_csv(out / "ma_table.csv", ma_rows)
    U.atomic_save_csv(out / "tune_images.csv", tune_rows)

    # 6. summary --------------------------------------------------------------------------------
    ev = [r for r in eval_rows if r["in_eval"]]
    em = [m for m in ma_rows if m["in_eval"] and int(m["eligible"])]
    c0 = [float(m["C0_green"]) for m in em if m["C0_green"] != "" and m["C0_green"] is not None]
    nm = {r["stem"]: r for r in noise_rows}
    cnr0 = [float(m["C0_green"]) / nm[m["stem"]]["sigma_imm_G"] for m in em
            if m["stem"] in nm and U.to_float(nm[m["stem"]].get("sigma_imm_G")) > 0
            and math.isfinite(U.to_float(m["C0_green"]))]
    L_ = []
    P = L_.append
    P("=" * 78)
    P(f"DATA SUMMARY ({time.strftime('%Y-%m-%d %H:%M')}, {U.VERSION})")
    P("=" * 78)
    P(f"data root            : {L['root']}")
    P(f"masters              : {len(masters)}")
    P(f"lesion masks         : " + ", ".join(f"{t} {len(les['masks'][t])}" for t in C.LESION_TYPES))
    P(f"masters with MA mask : {len(lesion_masters)}{'  (QUICK MODE)' if args.quick else ''}")
    P(f"EVAL images          : {len(ev)}   rejected {len(rejected)}")
    P(f"TUNE / TRAIN         : {len(tune)} / {len(train)}")
    gs = lambda S: {g: sum(1 for s in S if grades.get(s, -1) == g)
                    for g in sorted(set(grades.get(s, -1) for s in S))}
    P(f"grades EVAL {gs(eval_stems)}  TUNE {gs(tune)}  TRAIN {gs(train)}")
    P(f"flagged (noise analysis) in EVAL: {sum(1 for r in ev if r['flag'])}  "
      f"TUNE: {sum(1 for r in tune_rows if r['flag'])}")
    P("")
    P("REGISTRATION (lesion image -> master)")
    ncc = [r["reg_ncc"] for r in eval_rows]
    if ncc:
        P(f"  NCC min {min(ncc):.4f}  p5 {pct(ncc, 5):.4f}  median {pct(ncc, 50):.4f}   "
          f"(accepted >= {C.REG_NCC_MIN})")
    f_ = [r["reg_f_native_per_master"] for r in ev]
    if f_:
        P(f"  native px per master px (f): median {pct(f_, 50):.2f}  "
          f"range {min(f_):.2f}-{max(f_):.2f}")
    else:
        P("  [!] no image passed registration: look at qc_registration.png and the log")
    P(f"  methods: { {m: sum(1 for r in eval_rows if r['reg_method'] == m) for m in set(r['reg_method'] for r in eval_rows)} }")
    P("")
    P("MICROANEURYSMS (eligible: centroid in interior, ring >= 12 px)")
    P(f"  mapped components   : {sum(int(r['n_ma_mapped']) for r in ev)}")
    P(f"  eligible MAs        : {len(em)} on {sum(1 for r in ev if int(r['n_ma_eligible']) > 0)} "
      f"images   [acceptance: {C.ANCHOR_MA_COUNT} on {C.ANCHOR_MA_IMAGES}]")
    P(f"  area px  median {pct([int(m['area_px']) for m in em], 50):.0f}  "
      f"IQR {pct([int(m['area_px']) for m in em], 25):.0f}-{pct([int(m['area_px']) for m in em], 75):.0f}")
    P(f"  contrast C0 (green) median {pct(c0, 50):.2f} grey  [acceptance: {C.ANCHOR_MA_CONTRAST}]"
      f"   darker than ring: {100 * np.mean([c > 0 for c in c0]):.1f}%")
    P(f"  contrast >= {C.MA_MIN_CONTRAST_FOR_RATIO} grey (used in ratios): "
      f"{sum(1 for c in c0 if c >= C.MA_MIN_CONTRAST_FOR_RATIO)}")
    if cnr0:
        P(f"  per-pixel CNR0 = C0 / Immerkaer(G): median {pct(cnr0, 50):.2f}  [acceptance 7.69]")
    P(f"  near a vessel (<= {C.MA_NEAR_VESSEL_PX} px): "
      f"{100 * np.mean([int(m['near_vessel']) for m in em]) if em else 0:.1f}%")
    anchor_ok = (abs(pct(c0, 50) - C.ANCHOR_MA_CONTRAST) <= 0.5) if c0 else False
    P(f"  ANCHOR A1 (median C0 within 0.5 grey of 7.6): {'OK' if anchor_ok else 'CHECK'}"
      + ("" if anchor_ok else "  -> look at qc_ma_patches.png and qc_registration.png"))
    if noise_rows:
        P("")
        P("NATIVE NOISE OF THE MASTERS (flat retina; Table 2)")
        for k in ("sigma_imm_Y", "sigma_imm_G", "sigma_imm_L", "sigma_hf_lt1px", "chroma_ratio"):
            v = [U.to_float(r.get(k)) for r in noise_rows]
            m_, lo, hi = U.boot_median_ci(v)
            P(f"  {k:16s} median {m_:.3f} [{lo:.3f}, {hi:.3f}]  p95 {pct(v, 95):.3f}  "
              f"max {np.nanmax(v):.3f}  n={sum(np.isfinite(v))}")
        P(f"  [acceptance: Immerkaer Y median {C.ANCHOR_IMMERKAER_Y}]")
    P("")
    P(f"time {time.time() - t0:.0f} s")
    txt = "\n".join(L_) + "\n"
    U.atomic_write_text(out / "data_summary.txt", txt)
    print("\n" + txt)
    try:
        qc_figures(out, ev, ma_rows, ctx_dir, les, natives)
        print("  QC figures written: qc_ma_patches.png, qc_registration.png, qc_regions.png")
    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"  [!] QC figures failed: {e}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
