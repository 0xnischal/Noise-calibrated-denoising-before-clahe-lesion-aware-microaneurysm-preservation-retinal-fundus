import argparse
import math
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import cv2

import ioegc_utils as U
import ioegc_config as C

RESULTS = []


def check(name, cond, detail=""):
    RESULTS.append((name, bool(cond), detail))
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}   {detail}", flush=True)


def _reg(shape, m=8):
    r = np.ones(shape, bool)
    r[:m], r[-m:], r[:, :m], r[:, -m:] = False, False, False, False
    return r


def t_noise_estimators():
    rng = np.random.default_rng(1)
    n6 = rng.normal(0, 6, (512, 512)).astype(np.float32)
    reg = _reg(n6.shape, 20)
    v = U.immerkaer(n6 + 100, reg)
    check("A5  Immerkaer reads sigma=6 on white noise (+-3%)", abs(v / 6 - 1) < 0.03, f"read {v:.3f}")
    n4 = rng.normal(0, 4, (512, 512)).astype(np.float32)
    v = U.paired_sigma(n4, reg)
    check("A2  paired-noise sigma of the identity = sigma_add (+-3%)", abs(v / 4 - 1) < 0.03,
          f"read {v:.3f} for 4")
    g = cv2.GaussianBlur(n4, (0, 0), 1.0, borderType=cv2.BORDER_REFLECT)
    f = float(g[reg].std() / n4[reg].std())
    check("A3  Gaussian s=1 white-noise std factor = 1/(2 sqrt(pi)) = 0.282 (+-3%)",
          abs(f / 0.2821 - 1) < 0.03, f"{f:.4f}")
    v = U.paired_sigma(g, reg)
    check("     paired_sigma keeps spatially correlated (smoothed) noise (+-6%)",
          abs(v / float(g[reg].std()) - 1) < 0.06, f"{v:.3f} vs std {float(g[reg].std()):.3f}")


def t_clahe():
    rng = np.random.default_rng(2)
    for c in (1.0, 2.0, 3.0):
        x = np.clip(np.rint(100 + rng.normal(0, 1, (512, 512))), 0, 255).astype(np.float32)
        y = U.clahe_channel(x, c, None)
        reg = _reg(x.shape, 40)
        gain = float(y[reg].std() / x[reg].std())
        check(f"A4  CLAHE flat-field noise gain = clip+1 (clip {c:g}, +-10%)",
              abs(gain / (c + 1) - 1) < 0.10, f"gain {gain:.2f}")
    # Proposition: lesion deeper than the noise peak -> CNR gain < 1
    x = (120 + rng.normal(0, 1, (512, 512))).astype(np.float32)
    yy, xx = np.mgrid[0:512, 0:512]
    les = np.zeros((512, 512), bool)
    for cy in range(40, 480, 48):
        for cx in range(40, 480, 48):
            les |= (yy - cy) ** 2 + (xx - cx) ** 2 <= 9
    x[les] -= 8
    x = np.clip(np.rint(x), 0, 255).astype(np.float32)
    y = U.clahe_channel(x, 2.0, None)
    ring = (cv2.dilate(les.astype(np.uint8), U.ellipse(15)) > 0) & ~(
        cv2.dilate(les.astype(np.uint8), U.ellipse(7)) > 0)
    far = ~(cv2.dilate(les.astype(np.uint8), U.ellipse(31)) > 0) & _reg(x.shape, 20)
    c_in = x[ring].mean() - x[les].mean()
    c_out = y[ring].mean() - y[les].mean()
    g_c, g_n = c_out / c_in, y[far].std() / x[far].std()
    check("     Proposition (eq. 1): CLAHE CNR gain < 1 for a lesion 8 grey deep (sigma 1)",
          g_c / g_n < 1.0, f"contrast x{g_c:.2f}, noise x{g_n:.2f}, CNR x{g_c / g_n:.2f}")


def t_colour_and_filler():
    rng = np.random.default_rng(3)
    rgb = np.stack([rng.uniform(60, 230, (128, 128)), rng.uniform(20, 140, (128, 128)),
                    rng.uniform(0, 70, (128, 128))], -1).astype(np.float32)
    L, a, b = U.rgb_to_lab(rgb)
    back = U.lab_to_rgb(L, a, b)
    err = float(np.abs(back - rgb).max())
    check("     Lab round trip error < 0.5 grey", err < 0.5, f"max {err:.3f}")
    fov = np.zeros((200, 220), bool)
    yy, xx = np.mgrid[0:200, 0:220]
    fov[(yy - 100) ** 2 + (xx - 110) ** 2 < 90 ** 2] = True
    img = np.where(fov, 77.0, 0.0).astype(np.float32)
    fl = U.FovFiller(fov)
    f = fl.fill(img)
    g = cv2.GaussianBlur(f, (0, 0), 3.0, borderType=cv2.BORDER_REFLECT)
    check("     FOV filling: a constant FOV stays constant after a Gaussian blur",
          float(np.abs(g[fov] - 77).max()) < 1e-3 and float(np.abs(f[~fov] - 77).max()) < 1e-3)


def t_circle():
    H, W = 600, 640
    m = np.zeros((H, W), np.uint8)
    cv2.circle(m, (int(round(320.3 * 16)), int(round(296.7 * 16))), int(250 * 16), 1, -1,
               lineType=cv2.LINE_AA, shift=4)
    m[:70] = 0
    m[530:] = 0
    cx, cy, r = U.fit_circle(m > 0)
    err = max(abs(cx - 320.3), abs(cy - 296.7), abs(r - 250))
    check("     circle fit with two padding chords: centre and radius within 0.6 px",
          err < 0.6, f"({cx:.2f}, {cy:.2f}, r {r:.2f})")


def t_auc_and_bm3d():
    rng = np.random.default_rng(4)
    a = U.auc_mw(rng.normal(0, 1, 3000), rng.normal(0, 1, 3000))
    check("A8  AUC of two samples of one distribution = 0.50 (+-0.03)", abs(a - 0.5) < 0.03,
          f"{a:.3f}")
    check("     AUC of separated samples = 1.0", U.auc_mw(np.ones(10) * 5, np.zeros(10)) == 1.0)
    yy, xx = np.mgrid[0:128, 0:128]
    x = (120 + 20 * np.sin(xx / 9.0) + 10 * np.cos(yy / 7.0)).astype(np.float32)
    x = x + rng.normal(0, 0.5, x.shape).astype(np.float32)
    y = U._bm3d(x, 0.05)
    p = U.psnr_region(y, x, np.ones_like(x, bool))
    check("A7  BM3D at sigma 0.05 is near-identity (PSNR > 45 dB)", p > 45, f"{p:.1f} dB")


def t_insertion():
    rng = np.random.default_rng(5)
    I0 = np.dstack([np.full((200, 200), 160.0), np.full((200, 200), 85.0),
                    np.full((200, 200), 35.0)]).astype(np.float32)
    I0 += rng.normal(0, 1, (200, 200, 1)).astype(np.float32)
    flat = np.ones((200, 200), bool)
    sg, items = U.insertion_field(flat.shape, flat, rng, [3.0], 10, 8.0)
    Xs = np.clip(I0 + sg[..., None] * np.asarray(C.MA_RGB_WEIGHTS, np.float32), 0, 255)
    Gs = U.lab_to_rgb(*U.rgb_to_lab(Xs))[..., 1]
    Gn = U.lab_to_rgb(*U.rgb_to_lab(I0))[..., 1]
    gs = []
    for it in items:
        y0, y1, x0, x1 = it["win"]
        s = sg[y0:y1, x0:x1]
        w = s < -0.08
        gs.append(float(((Gs - Gn)[y0:y1, x0:x1][w] * s[w]).sum() / (s[w] ** 2).sum()))
    check("A6  synthetic MA insertion through the identity: g = 1.00 (+-0.02)",
          abs(np.median(gs) - 1) < 0.02, f"median g {np.median(gs):.3f}, n={len(gs)}")


def t_registration():
    rng = np.random.default_rng(6)
    nat, masks, ma_true = U.synth_native(1100, 1300, rng, n_ma=25)
    master, mfov, Wt = U.phase1_master(nat, 512)
    t0 = time.time()
    reg = U.register_native_to_master(nat, master, mfov)
    W = reg["W"]
    lin = float(np.abs(W[:, :2] - Wt[:, :2]).max() / abs(Wt[0, 0]))
    pc = np.array([256.0, 256.0, 1.0])
    terr = float(np.abs(W @ pc - Wt @ pc).max())
    check("     registration: linear part within 1%, centre within 1 native px",
          lin < 0.01 and terr < 1.0,
          f"lin {lin * 100:.2f}%, centre err {terr:.2f} px, method {reg['method']}, "
          f"{time.time() - t0:.1f}s")
    check("     registration NCC > 0.97", reg["ncc"] > 0.97, f"{reg['ncc']:.4f}")
    cov = U.map_mask_to_master(masks["MA"], W, reg["s"], master.shape[:2])
    n, lab, st, cents = cv2.connectedComponentsWithStats((cov >= 0.25).astype(np.uint8), 8)
    Ainv = cv2.invertAffineTransform(Wt)
    interior = U.interior_of(mfov)
    hits, tot = 0, 0
    for y, x, _ in ma_true:
        p = Ainv @ np.array([x, y, 1.0])
        if not interior[int(round(p[1])), int(round(p[0]))]:
            continue
        tot += 1
        d = np.hypot(cents[1:, 0] - p[0], cents[1:, 1] - p[1]) if n > 1 else np.array([99.0])
        hits += int(d.min() < 1.0)
    check("     mapped MA masks: >= 90% of true MAs found within 1 master px",
          tot > 0 and hits / tot >= 0.9, f"{hits}/{tot}")


def t_integration():
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        U.make_mock_dataset(td, n_lesion=2, n_other=0, master_size=384, native_hw=(820, 980))
        grading = td / C.DDR_DIRNAME / C.GRADING_DIRNAME
        les = U.discover_lesion_files(td / C.DDR_DIRNAME)
        masters = U.list_images(grading / C.MASTERS_REL)
        check("     mock tree: lesion masks and images discovered",
              len(les["masks"]["MA"]) == 2 and len(les["images"]) == 2 and len(masters) == 2)
        specs = [U._spec("B0", "Noisy input", "L", ("none", {}), None),
                 U._spec("B1", "CLAHE", "L", ("none", {}), 2.0),
                 U._spec("B5", "Gauss+CLAHE", "L", ("gauss", {"sigma": 1.0}), 2.0),
                 U._spec("B8", "BM3D+CLAHE", "L", ("bm3d", {"lam": 1.0}), 2.0),
                 U._spec("B3", "Wiener+CLAHE G", "G", ("wiener", {}), 2.0)]
        rows = []
        for mp_ in masters:
            s = mp_.stem
            lp = {t: les["masks"][t][s]["path"] for t in C.LESION_TYPES if s in les["masks"][t]}
            npz = td / f"{s}.npz"
            r = U.build_eval_context(s, str(mp_), grading / C.FOV_MASK_REL_CANDIDATES[0], lp,
                                     les["images"][s]["path"], str(npz))
            check(f"     context {s}: registration NCC > 0.97, MAs found",
                  r["info"]["reg_ncc"] > 0.97 and r["info"]["n_ma_eligible"] >= 5,
                  f"ncc {r['info']['reg_ncc']:.4f}, eligible MAs {r['info']['n_ma_eligible']}")
            darker = np.mean([m["C0_green"] > 0 for m in r["ma_rows"] if m["eligible"]])
            check(f"     context {s}: >= 90% of mapped MAs darker than their ring",
                  darker >= 0.9, f"{darker * 100:.0f}%")
            task = {"exp": "selftest", "ctx_path": str(npz), "master_path": str(mp_),
                    "specs": specs, "levels": [0, 4], "out_dir": str(td / "res"), "cfg": "t"}
            U.evaluate_image(task)
            rows += U.read_csv_rows(td / "res" / f"{s}.csv")

        def get(pid, lev, stage, key):
            v = [U.to_float(r[key]) for r in rows if r["pid"] == pid and int(r["level"]) == lev
                 and r["stage"] == stage]
            return float(np.nanmedian(v)) if v else math.nan

        check("     integration: identity (B0) has noise gain 1.00 at sigma 4",
              abs(get("B0", 4, "dn", "G_N") - 1) < 0.02, f"{get('B0', 4, 'dn', 'G_N'):.3f}")
        check("     integration: identity (B0) MA retention ~1 at sigma 4",
              abs(get("B0", 4, "dn", "R_MA") - 1) < 0.15, f"{get('B0', 4, 'dn', 'R_MA'):.3f}")
        check("     integration: CLAHE amplifies native grain (Immerkaer gain > 1.4)",
              get("B1", 0, "full", "imm_gain") > 1.4, f"{get('B1', 0, 'full', 'imm_gain'):.2f}")
        check("     integration: CLAHE does not raise MA CNR much at sigma 4 (< 1.15)",
              get("B1", 4, "full", "CNR_gain") < 1.15, f"{get('B1', 4, 'full', 'CNR_gain'):.2f}")
        check("     integration: Gaussian s1 reduces noise to < 0.45 at sigma 4",
              get("B5", 4, "dn", "G_N") < 0.45, f"{get('B5', 4, 'dn', 'G_N'):.3f}")
        check("     integration: BM3D reduces noise to < 0.5 at sigma 4",
              get("B8", 4, "dn", "G_N") < 0.5, f"{get('B8', 4, 'dn', 'G_N'):.3f}")
        check("     integration: BM3D at native noise keeps MA contrast (> 0.9)",
              get("B8", 0, "dn", "R_MA") > 0.9, f"{get('B8', 0, 'dn', 'R_MA'):.3f}")
        keys = ["R_MA", "CNR_gain", "L_SSIM", "dE00", "CII", "EME", "PSNR_ref"]
        bad = [k for k in keys if not np.isfinite(get("B8", 4, "full", k))]
        check("     integration: all key metrics finite", not bad, f"missing {bad}" if bad else "")


def main():
    ap = argparse.ArgumentParser(description="IOEGC-19 self-test")
    ap.add_argument("--fast", action="store_true", help="skip the integration test")
    ap.add_argument("--make-mock", default="", help="build a fake DDR tree here and exit")
    ap.add_argument("--mock-lesion", type=int, default=6)
    ap.add_argument("--mock-other", type=int, default=26)
    ap.add_argument("--mock-size", type=int, default=512)
    args = ap.parse_args()
    if args.make_mock:
        root = Path(args.make_mock)
        info = U.make_mock_dataset(root, args.mock_lesion, args.mock_other, args.mock_size)
        print(f"mock DDR tree written to {root}: {info}")
        print(f"dry run:  IOEGC_DATA_ROOT={root} IOEGC_OUT={root}/outputs "
              f"python 1_prepare_data.py --n-tune 6")
        return 0
    out = U.start_stage("0_selftest")
    t0 = time.time()
    try:
        import bm3d  # noqa: F401
        check("     bm3d package importable", True)
    except ImportError:
        check("     bm3d package importable  (pip install bm3d)", False)
    for fn in (t_noise_estimators, t_clahe, t_colour_and_filler, t_circle, t_auc_and_bm3d,
               t_insertion, t_registration):
        try:
            fn()
        except Exception as e:
            check(f"     {fn.__name__} raised", False, repr(e))
    if not args.fast:
        try:
            t_integration()
        except Exception as e:
            import traceback
            traceback.print_exc()
            check("     integration test raised", False, repr(e))
    n_fail = sum(1 for _, ok, _ in RESULTS if not ok)
    lines = [f"{'PASS' if ok else 'FAIL'}  {n}  {d}" for n, ok, d in RESULTS]
    lines.append(f"\n{len(RESULTS) - n_fail}/{len(RESULTS)} passed in {time.time() - t0:.0f} s")
    lines.append("ALL CHECKS PASSED" if n_fail == 0 else "SOME CHECKS FAILED - do not run 1_ yet")
    U.atomic_write_text(out / "selftest_report.txt", "\n".join(lines) + "\n")
    print("=" * 78)
    print(f"  {lines[-2].strip()}   {lines[-1]}")
    print("=" * 78)
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
