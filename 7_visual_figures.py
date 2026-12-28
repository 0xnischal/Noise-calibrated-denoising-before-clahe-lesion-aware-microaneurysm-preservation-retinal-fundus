import argparse
import math
import sys
import time

import cv2
import numpy as np

import ioegc_utils as U
import ioegc_config as C

TITLE = {"I0": "Clean $I_0$", "X": "Noisy input", "REF": "CLAHE($I_0$)\n(ideal)",
         "B1": "B1: CLAHE\nonly", "B2": "B2: CLAHE\n(green)", "B3": "B3: Wiener\n+CLAHE (G)",
         "B4": "B4: median\n+CLAHE", "B5": "B5: Gaussian\n+CLAHE", "B6": "B6: bilateral\n+CLAHE",
         "B7": "B7: NLM\n+CLAHE", "B8": "B8: BM3D\n+CLAHE", "P": "P: NC-CLAHE\n(proposed)",
         "P_blend": "BM3D blend\n+CLAHE", "P_nlm": "NLM tuned\n+CLAHE", "D2": "D2: DnCNN\n+CLAHE"}
NO_THETA = {"sigma_hat": 1.0, "wiener_noise": 1.0}


def setup_mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 7, "axes.titlesize": 6, "axes.labelsize": 7,
                         "legend.fontsize": 6, "xtick.labelsize": 6, "ytick.labelsize": 6})
    return plt


def savefig(fig, out, name, dpi=600):
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}", dpi=dpi, bbox_inches="tight", pad_inches=0.02)


# ------------------------------------------------------------------ example choice
def pick_examples(ev_rows, n, crop, stems=None):
    """Per image: the crop (fully inside the interior) holding the most eligible MAs
    with C0 >= 1 grey. Returns the best n images (distinct)."""
    cands = []
    for r in ev_rows:
        if stems and r["stem"] not in stems:
            continue
        z = np.load(r["ctx_path"])
        cy, cx, c0 = z["ma_cy"], z["ma_cx"], z["ma_C0"]
        if len(cy) == 0:
            continue
        interior = z["interior"]
        H, W = interior.shape
        half, best = crop // 2, None
        ok = c0 >= C.MA_MIN_CONTRAST_FOR_RATIO
        for i in np.flatnonzero(ok):
            y0 = int(min(max(round(cy[i]) - half, 0), H - crop))
            x0 = int(min(max(round(cx[i]) - half, 0), W - crop))
            if interior[y0:y0 + crop, x0:x0 + crop].mean() < 0.98:
                continue
            ins = ok & (cy >= y0 + 4) & (cy < y0 + crop - 4) & (cx >= x0 + 4) & (cx < x0 + crop - 4)
            score = (int(ins.sum()), float(np.median(c0[ins])))
            if best is None or score > best[0]:
                best = (score, y0, x0)
        if best is not None:
            cands.append({"stem": r["stem"], "row": r, "score": best[0][0],
                          "C0_med": best[0][1], "y0": best[1], "x0": best[2]})
    cands.sort(key=lambda d: (-d["score"], -d["C0_med"]))
    if stems:
        order = {s: i for i, s in enumerate(stems)}
        cands.sort(key=lambda d: order.get(d["stem"], 99))
    return cands[:n]


def box_around(y0, x0, size, big, H, W):
    cy, cx = y0 + size // 2, x0 + size // 2
    by = int(min(max(cy - big // 2, 0), H - big))
    bx = int(min(max(cx - big // 2, 0), W - big))
    return by, bx


# ------------------------------------------------------------------ running pipelines
def run_example(ex, specs, levels, crop, big, thumb, deep):
    row = ex["row"]
    ctx = U.Ctx(row["ctx_path"], row["master_path"])
    I0 = ctx.rgb
    H, W = ctx.H, ctx.W
    y0, x0 = ex["y0"], ex["x0"]
    by, bx = box_around(y0, x0, crop, big, H, W)
    cs = (slice(y0, y0 + crop), slice(x0, x0 + crop))
    bs = (slice(by, by + big), slice(bx, bx + big))
    tw = (thumb, int(round(thumb * H / W)))
    C0 = U.ma_contrasts(I0[..., 1], ctx)
    elig = C0 >= C.MA_MIN_CONTRAST_FOR_RATIO
    in_crop = elig & (ctx.ma_cy >= y0) & (ctx.ma_cy < y0 + crop) & (ctx.ma_cx >= x0) & (
        ctx.ma_cx < x0 + crop)
    ref_spec = U._spec("REF", "CLAHE(I0)", "L", ("none", {}), C.CLAHE_CLIP_MAIN)
    _, ref = U.run_pipeline(ref_spec, I0, ctx, NO_THETA, {})
    refC = U.ma_contrasts(ref[..., 1], ctx)
    res = {"ctx": ctx, "box": (y0, x0, crop), "big": (by, bx, big), "in_crop": in_crop,
           "C0": C0, "refC": refC, "levels": {}}
    for level in levels:
        t0 = time.time()
        X = I0 if level == 0 else U.add_common_noise(
            I0, U.noise_field(ctx.stem, level, I0.shape[:2]), ctx.fov)
        cache = {}
        theta = U.estimate_theta(X, ctx, cache)
        cache0 = {("lab",): U.rgb_to_lab(I0)} if level > 0 else None
        crops, thumbs, resid, stats = {}, {}, {}, {}
        for name, img in (("I0", I0), ("X", X), ("REF", ref)):
            crops[name] = img[cs].copy()
            thumbs[name] = cv2.resize(img, tw, interpolation=cv2.INTER_AREA)
        if level > 0:
            resid["X"] = (X[..., 1] - I0[..., 1])[bs].copy()
        for s in specs:
            dn, out = U.run_pipeline(s, X, ctx, theta, cache, deep)
            Y = out if out is not None else dn
            crops[s["pid"]] = Y[cs].copy()
            thumbs[s["pid"]] = cv2.resize(Y, tw, interpolation=cv2.INTER_AREA)
            Cm = U.ma_contrasts(Y[..., 1], ctx)
            st = {"R_MA_img": U._rmean(Cm, refC, elig), "R_MA_crop": U._rmean(Cm, refC, in_crop),
                  "G_C_crop": U._rmean(Cm, C0, in_crop)}
            if level > 0:
                dn0, out0 = U.run_pipeline(s, I0, ctx, theta, cache0, deep)
                Y0 = out0 if out0 is not None else dn0
                d = Y[..., 1] - Y0[..., 1]
                resid[s["pid"]] = d[bs].copy()
                st["sigma_out_img"] = U.paired_sigma(d, ctx.flat)
                st["sigma_in_img"] = U.paired_sigma(X[..., 1] - I0[..., 1], ctx.flat)
                st["G_N_img"] = st["sigma_out_img"] / st["sigma_in_img"]
            stats[s["pid"]] = st
        res["levels"][level] = {"crops": crops, "thumbs": thumbs, "resid": resid,
                                "stats": stats, "theta": theta}
        print(f"  {ctx.stem} sigma {level}: {time.time() - t0:.0f} s", flush=True)
    # ma positions/radii inside the crop (for the circles)
    res["circles"] = [(float(ctx.ma_cy[i] - y0), float(ctx.ma_cx[i] - x0),
                       math.sqrt(float(ctx.ma_area[i]) / math.pi) + 3.0)
                      for i in np.flatnonzero(in_crop)]
    return res


# ------------------------------------------------------------------ figures
def fig_pipeline(plt, out, lam):
    from matplotlib.patches import FancyBboxPatch
    fig, ax = plt.subplots(figsize=(7.2, 2.0))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    fs = 6.0

    def box(x, y, w, h, text, fc, ls="-", bold=False):
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h,
                                    boxstyle="round,pad=0.004,rounding_size=0.012",
                                    fc=fc, ec="k", lw=0.7, ls=ls))
        ax.text(x, y, text, ha="center", va="center", fontsize=fs,
                fontweight="bold" if bold else "normal", linespacing=1.25)

    def arr(p, q, ls="-", conn="arc3"):
        ax.annotate("", xy=q, xytext=p, arrowprops=dict(arrowstyle="-|>", lw=0.7, ls=ls,
                                                        color="k", shrinkA=0, shrinkB=0,
                                                        connectionstyle=conn))
    w, h, y = 0.122, 0.26, 0.45
    xs = [0.067 + i * 0.1443 for i in range(7)]
    lab = ["Fundus image\n(RGB, 1024$^2$ px)", "FOV mask +\nnearest-FOV fill",
           "RGB $\\rightarrow$ CIELAB", "BM3D on $L^*$\n$\\sigma=\\lambda^*\\hat\\sigma$",
           f"CLAHE on $L^*$\nclip {C.CLAHE_CLIP_MAIN:g}, {C.CLAHE_TILES}$\\times${C.CLAHE_TILES} tiles",
           "CIELAB $\\rightarrow$ RGB\n+ FOV mask", "Enhanced\nimage"]
    fcs = ["#EEEEEE", "#DCE9F5", "#DCE9F5", "#F9D5D3", "#F9D5D3", "#DCE9F5", "#EEEEEE"]
    for i, (x, t, fc) in enumerate(zip(xs, lab, fcs)):
        box(x, y, w, h, t, fc, bold=i in (3, 4))
    for i in range(6):
        arr((xs[i] + w / 2, y), (xs[i + 1] - w / 2, y))
    # noise estimate (above BM3D), fed by L*
    yt, ht, wt = 0.84, 0.22, 0.2
    box(xs[3], yt, wt, ht, "$\\hat\\sigma$: Immerkaer noise estimate\non flat retina ($L^*$)",
        "#FFF6D5")
    arr((xs[2], y + h / 2), (xs[3] - wt / 2, yt), conn="angle,angleA=90,angleB=180,rad=0")
    arr((xs[3], yt - ht / 2), (xs[3], y + h / 2))
    # tuning (above CLAHE / Lab->RGB), dashed = set once offline
    lam_s = f"{lam:g}" if lam is not None else "tuned"
    xq = (xs[4] + xs[5]) / 2 + 0.02
    box(xq, yt, 0.25, ht, f"$\\lambda^*$ = {lam_s}, set once (Exp. C):\nmax MA CNR gain with "
                          f"MA contrast\nretention $\\geq$ {C.RETENTION_FLOOR:g} (synthetic MAs)",
        "white", ls="--")
    arr((xq - 0.125, yt - 0.06), (xs[3] + w / 2 - 0.01, y + h / 2), ls="--")
    # chroma bypass
    yb = 0.1
    ax.plot([xs[2], xs[2]], [y - h / 2, yb], "k", lw=0.7)
    ax.plot([xs[2], xs[5]], [yb, yb], "k", lw=0.7)
    arr((xs[5], yb), (xs[5], y - h / 2))
    ax.text((xs[2] + xs[5]) / 2, yb + 0.03, "$a^*, b^*$ unchanged (colour preserved)",
            ha="center", fontsize=fs)
    savefig(fig, out, "fig1_pipeline")
    plt.close(fig)


def _circles(ax, circles, color="yellow", lw=0.45):
    from matplotlib.patches import Circle
    for cy, cx, r in circles:
        ax.add_patch(Circle((cx - 0.5, cy - 0.5), r, fill=False, ec=color, lw=lw, alpha=0.9))


def fig_crops(plt, out, results, level, cols, name, green=False):
    rows = [r for r in results if level in r["levels"]]
    if not rows:
        return
    ncol = len(cols)
    fig, axs = plt.subplots(len(rows), ncol, figsize=(7.2, 7.2 / ncol * len(rows) + 0.35),
                            squeeze=False)
    for i, r in enumerate(rows):
        L = r["levels"][level]
        if green:
            stack = np.concatenate([L["crops"][c][..., 1].ravel() for c in cols if c in L["crops"]])
            lo, hi = np.percentile(stack, [1, 99])
        for j, c in enumerate(cols):
            ax = axs[i, j]
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_linewidth(0.3)
            if c not in L["crops"]:
                ax.axis("off")
                continue
            img = L["crops"][c]
            if green:
                ax.imshow(img[..., 1], cmap="gray", vmin=lo, vmax=hi, interpolation="nearest")
            else:
                ax.imshow(np.clip(img, 0, 255).astype(np.uint8), interpolation="nearest")
            _circles(ax, r["circles"])
            if i == 0:
                ax.set_title(TITLE.get(c, c), fontsize=5.6, pad=2)
            st = L["stats"].get(c)
            if st and math.isfinite(st.get("R_MA_crop", math.nan)):
                ax.text(0.03, 0.03, f"{st['R_MA_crop']:.2f}", transform=ax.transAxes,
                        fontsize=5, color="w", va="bottom",
                        bbox=dict(fc="k", ec="none", alpha=0.55, pad=0.6))
        axs[i, 0].set_ylabel(f"{r['ctx'].stem[:14]}", fontsize=5)
    fig.subplots_adjust(wspace=0.03, hspace=0.03)
    savefig(fig, out, name)
    plt.close(fig)


def fig_residuals(plt, out, results, level, pids, name):
    rows = [r for r in results if level in r["levels"] and r["levels"][level]["resid"]]
    if not rows:
        return
    cols = ["X"] + [p for p in pids if p in rows[0]["levels"][level]["resid"]]
    fig, axs = plt.subplots(len(rows), len(cols), figsize=(7.2, 7.2 / len(cols) * len(rows) + 0.4),
                            squeeze=False)
    for i, r in enumerate(rows):
        R = r["levels"][level]["resid"]
        st = r["levels"][level]["stats"]
        v = max(np.percentile(np.abs(R[c]), 99) for c in cols if c in R) or 1.0
        for j, c in enumerate(cols):
            ax = axs[i, j]
            ax.set_xticks([])
            ax.set_yticks([])
            if c not in R:
                ax.axis("off")
                continue
            im = ax.imshow(R[c], cmap="RdBu_r", vmin=-v, vmax=v, interpolation="nearest")
            if i == 0:
                ax.set_title("added noise\n(input)" if c == "X" else TITLE.get(c, c),
                             fontsize=5.6, pad=2)
            txt = (f"$\\sigma$={U.rstd(R[c]):.1f}" if c == "X" else
                   f"$G_N$={st[c].get('G_N_img', float('nan')):.2f}")
            ax.text(0.03, 0.03, txt, transform=ax.transAxes, fontsize=5, va="bottom",
                    bbox=dict(fc="w", ec="none", alpha=0.7, pad=0.6))
        axs[i, 0].set_ylabel(f"{r['ctx'].stem[:14]}", fontsize=5)
    fig.subplots_adjust(wspace=0.03, hspace=0.03)
    cb = fig.colorbar(im, ax=axs.ravel().tolist(), fraction=0.015, pad=0.01)
    cb.ax.tick_params(labelsize=5)
    cb.set_label("output(noisy) $-$ output(clean), grey levels", fontsize=5)
    savefig(fig, out, name)
    plt.close(fig)


def fig_fullview(plt, out, r, level, pids, name):
    from matplotlib.patches import Rectangle
    L = r["levels"][level]
    cols = ["I0", "X"] + [p for p in pids if p in L["thumbs"]]
    fig, axs = plt.subplots(1, len(cols), figsize=(7.2, 7.2 / len(cols) + 0.3), squeeze=False)
    sc = L["thumbs"]["I0"].shape[1] / r["ctx"].W
    y0, x0, s = r["box"]
    for j, c in enumerate(cols):
        ax = axs[0, j]
        ax.imshow(np.clip(L["thumbs"][c], 0, 255).astype(np.uint8))
        ax.add_patch(Rectangle((x0 * sc, y0 * sc), s * sc, s * sc, fill=False, ec="yellow",
                               lw=0.6))
        ax.set_title(TITLE.get(c, c).replace("\n", " "), fontsize=5.6, pad=2)
        ax.axis("off")
    fig.subplots_adjust(wspace=0.02)
    savefig(fig, out, name, dpi=400)
    plt.close(fig)


# ------------------------------------------------------------------ CLAHE transfer function
def clahe_luts(u8, clip, grid):
    """Per-tile CLAHE look-up tables exactly as OpenCV computes them
    (imgproc/src/clahe.cpp): clip, redistribute, residual step, cumulative sum."""
    H, W = u8.shape
    if H % grid or W % grid:
        u8 = cv2.copyMakeBorder(u8, 0, (grid - H % grid) % grid, 0, (grid - W % grid) % grid,
                                cv2.BORDER_REFLECT_101)
    th, tw = u8.shape[0] // grid, u8.shape[1] // grid
    area = th * tw
    lim = max(int(clip * area / 256), 1)
    luts = np.zeros((grid, grid, 256), np.float64)
    for ty in range(grid):
        for tx in range(grid):
            h = np.bincount(u8[ty * th:(ty + 1) * th, tx * tw:(tx + 1) * tw].ravel(),
                            minlength=256).astype(np.int64)
            ex = int(np.maximum(h - lim, 0).sum())
            h = np.minimum(h, lim)
            h += ex // 256
            resid = ex - (ex // 256) * 256
            if resid:
                step = max(256 // resid, 1)
                for i in range(0, 256, step):
                    if resid <= 0:
                        break
                    h[i] += 1
                    resid -= 1
            luts[ty, tx] = np.rint(np.cumsum(h) * (255.0 / area))
    return luts, th, tw


def mapping_at(luts, th, tw, y, x):
    """Bilinear blend of the 4 nearest tile LUTs at pixel (y, x) (OpenCV rule)."""
    g = luts.shape[0]
    tyf, txf = y / th - 0.5, x / tw - 0.5
    ty1, tx1 = math.floor(tyf), math.floor(txf)
    ya, xa = tyf - ty1, txf - tx1
    ty2, tx2 = min(ty1 + 1, g - 1), min(tx1 + 1, g - 1)
    ty1, tx1 = max(ty1, 0), max(tx1, 0)
    return ((luts[ty1, tx1] * (1 - xa) + luts[ty1, tx2] * xa) * (1 - ya)
            + (luts[ty2, tx1] * (1 - xa) + luts[ty2, tx2] * xa) * ya)


def fig_transfer(plt, out, r, notes):
    ctx = r["ctx"]
    ids = np.flatnonzero(r["in_crop"])
    if len(ids) == 0:
        return
    k = ids[np.argsort(r["C0"][ids])[len(ids) // 2]]
    L = ctx.filler.fill(U.rgb_to_lab(ctx.rgb)[0])
    u8 = np.clip(np.rint(L), 0, 255).astype(np.uint8)
    luts, th, tw = clahe_luts(u8, C.CLAHE_CLIP_MAIN, C.CLAHE_TILES)
    cv_out = U.clahe_channel(L, C.CLAHE_CLIP_MAIN, ctx.filler)
    pix = ctx.ma_idx[ctx.ma_off[k]:ctx.ma_off[k + 1]]
    ring = ctx.ring_idx[ctx.ring_off[k]:ctx.ring_off[k + 1]]
    W = ctx.W
    err = max(abs(mapping_at(luts, th, tw, p // W, p % W)[u8.ravel()[p]] - cv_out.ravel()[p])
              for p in np.concatenate([pix, ring]))
    T = mapping_at(luts, th, tw, float(ctx.ma_cy[k]), float(ctx.ma_cx[k]))
    lv = u8.ravel()
    v_ma = float(lv[pix].mean())
    v_bg = float(np.median(lv[ring]))
    vv = np.arange(256)
    Tf = np.interp(np.linspace(0, 255, 2551), vv, T)
    q = lambda v: float(np.interp(v, vv, T))
    kk = 3.0
    s_bg = (q(v_bg + kk) - q(v_bg - kk)) / (2 * kk)
    s_ma = (q(v_bg) - q(v_ma)) / max(v_bg - v_ma, 1e-6)
    c_in = v_bg - v_ma
    c_out = q(v_bg) - q(v_ma)
    fig, ax = plt.subplots(figsize=(3.5, 2.4))
    lo, hi = max(0, v_ma - 25), min(255, v_bg + 25)
    xs = np.linspace(0, 255, 2551)
    m = (xs >= lo) & (xs <= hi)
    ax.plot(xs[m], Tf[m], "k", lw=1.2, label="CLAHE mapping $T(v)$ at the MA")
    ax.axvspan(v_ma, v_bg, color="#F28E2B", alpha=0.25, lw=0, label="MA $\\rightarrow$ ring range")
    t = np.array([lo, hi])
    ax.plot(t, q(v_bg) + s_bg * (t - v_bg), "--", color="#4E79A7", lw=0.9,
            label=f"slope at background = {s_bg:.2f}")
    ax.plot([v_ma, v_bg], [q(v_ma), q(v_bg)], "o-", color="#E15759", ms=3, lw=0.9,
            label=f"mean slope over MA range = {s_ma:.2f}")
    ax2 = ax.twinx()
    y0, x0 = int(ctx.ma_cy[k]), int(ctx.ma_cx[k])
    win = u8[max(0, y0 - th // 2):y0 + th // 2, max(0, x0 - tw // 2):x0 + tw // 2]
    fw = ctx.fov[max(0, y0 - th // 2):y0 + th // 2, max(0, x0 - tw // 2):x0 + tw // 2]
    hh = np.bincount(win[fw].ravel(), minlength=256)
    a, b = int(lo), int(hi)
    ax2.fill_between(vv[a:b + 1], hh[a:b + 1], color="0.85", lw=0, zorder=0)
    ax2.set_yticks([])
    ax2.set_ylim(0, hh[a:b + 1].max() * 2.2 + 1)
    ax.set_zorder(ax2.get_zorder() + 1)
    ax.patch.set_visible(False)
    ax.set_xlabel("input $L^*$ (grey levels; grey area = local histogram)")
    ax.set_ylabel("CLAHE output")
    ax.set_title(f"contrast gain {c_out / max(c_in, 1e-6):.2f}, noise gain {s_bg:.2f} "
                 f"$\\rightarrow$ CNR gain {s_ma / s_bg if s_bg > 0 else float('nan'):.2f}",
                 fontsize=6.5)
    ax.legend(frameon=False, fontsize=5.5, loc="upper left")
    fig.tight_layout()
    savefig(fig, out, "fig_clahe_transfer")
    plt.close(fig)
    notes += ["", "CLAHE TRANSFER FUNCTION (fig_clahe_transfer)",
              f"  image {ctx.stem}, MA #{k} at (y={ctx.ma_cy[k]:.0f}, x={ctx.ma_cx[k]:.0f}), "
              f"area {int(ctx.ma_area[k])} px",
              f"  L*: MA mean {v_ma:.1f}, ring median {v_bg:.1f}, contrast {c_in:.2f} -> "
              f"{c_out:.2f} after CLAHE (gain {c_out / max(c_in, 1e-6):.2f})",
              f"  slope at background {s_bg:.3f} (= small-noise gain); mean slope over the MA "
              f"range {s_ma:.3f}; CNR gain {s_ma / s_bg if s_bg > 0 else float('nan'):.3f}",
              f"  check of the re-implemented mapping against OpenCV on this MA and its ring: "
              f"max |difference| = {err:.2f} grey (<= 1 expected from rounding)"]


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description="qualitative figures")
    ap.add_argument("--n-examples", type=int, default=2)
    ap.add_argument("--stems", default="")
    ap.add_argument("--methods", default="B1,B3,B5,B6,B8,P")
    ap.add_argument("--crop", type=int, default=96)
    ap.add_argument("--with-dncnn", action="store_true")
    ap.add_argument("--dncnn-ckpt", default="")
    ap.add_argument("--level", type=float, default=float(C.TUNE_LEVEL))
    args = ap.parse_args()
    out = U.start_stage("7_figures")
    (out / "tiles").mkdir(exist_ok=True)
    t0 = time.time()
    plt = setup_mpl()
    fz = C.OUT_DIR / "2_tuning" / "frozen_params.json"
    frozen = U.load_json(fz) if fz.is_file() else None
    lam = float(frozen["lambda_star"]) if frozen else None
    fig_pipeline(plt, out, lam)
    print("  fig1_pipeline written")
    if frozen is None:
        print("  [!] frozen_params.json missing: run 2_tune_parameters.py; only Fig 1 made")
        return 0
    if bool(frozen.get("bm3d_fast", False)) != bool(C.BM3D_FAST):
        print(f"  [!] BM3D mode differs from the tuning run (tuning fast="
              f"{frozen.get('bm3d_fast')}); set IOEGC_BM3D_FAST the same way as for 2_ and 5_")
    level = int(args.level) if float(args.level).is_integer() else args.level
    ev = [r for r in U.read_csv_rows(C.OUT_DIR / "1_data" / "eval_images.csv")
          if r["in_eval"] == "1"]
    stems = [s.strip() for s in args.stems.split(",") if s.strip()]
    exs = pick_examples(ev, args.n_examples, args.crop, stems or None)
    if not exs:
        raise SystemExit("ERROR: no EVAL image with a usable MA crop")
    want = [m.strip() for m in args.methods.split(",") if m.strip()]
    deep = None
    if args.with_dncnn:
        ck = args.dncnn_ckpt or str(C.OUT_DIR / "4_dncnn" / "best.pt")
        try:
            deep = U.dncnn_load(ck)
            want.append("D2")
        except Exception as e:
            print(f"  [!] D2 not available ({e})")
    allspecs = {s["pid"]: s for s in U.pipeline_specs(frozen, True, deep is not None)}
    specs = [allspecs[p] for p in want if p in allspecs]
    print(f"  examples: {[(e['stem'], e['score']) for e in exs]}; methods {[s['pid'] for s in specs]}")
    results = []
    for e in exs:
        results.append(run_example(e, specs, [level, 0], args.crop, 2 * args.crop, 320, deep))
    cols = ["I0", "X", "REF"] + [s["pid"] for s in specs]
    fig_crops(plt, out, results, level, cols, f"fig3_crops_sigma{level}")
    fig_crops(plt, out, results, level, cols, f"fig3_crops_sigma{level}_green", green=True)
    fig_crops(plt, out, results, 0, ["I0", "REF"] + [s["pid"] for s in specs],
              "fig3_crops_native")
    fig_residuals(plt, out, results, level, [s["pid"] for s in specs], "fig_noise_residuals")
    fig_fullview(plt, out, results[0], level, [p for p in ("B1", "P") if p in allspecs],
                 "fig_fullview")
    notes = ["=" * 78, f"FIGURE NOTES ({time.strftime('%Y-%m-%d %H:%M')}, {U.VERSION})", "=" * 78,
             f"noise level shown: sigma_add = {level} (same seeds as Experiment B); crops "
             f"{args.crop}x{args.crop} px of the {results[0]['ctx'].H}x{results[0]['ctx'].W} "
             "master; yellow circles = DDR MA "
             "annotations (centroid, radius sqrt(area/pi)+3 px)",
             "number in each crop panel = MA contrast retention in that crop "
             "(mean MA contrast / that of CLAHE(I0) on the clean image)", ""]
    for r in results:
        ctx = r["ctx"]
        y0, x0, s = r["box"]
        notes.append(f"EXAMPLE {ctx.stem}: crop y {y0}:{y0 + s}, x {x0}:{x0 + s}; "
                     f"{int(r['in_crop'].sum())} MAs in the crop; median MA contrast "
                     f"{float(np.median(r['C0'][r['in_crop']])):.2f} grey")
        for lev in (level, 0):
            L = r["levels"][lev]
            notes.append(f"  sigma_add {lev}: sigma_hat {L['theta']['sigma_hat']:.2f}")
            for p, st in L["stats"].items():
                notes.append("    {:8s} ".format(p) + "  ".join(
                    f"{k} {v:.3f}" for k, v in st.items() if isinstance(v, float)
                    and math.isfinite(v)))
            for c, img in L["crops"].items():
                big = cv2.resize(np.clip(img, 0, 255).astype(np.uint8), None, fx=4, fy=4,
                                 interpolation=cv2.INTER_NEAREST)
                U.atomic_imwrite_rgb(out / "tiles" / f"{ctx.stem}_s{lev}_{c}.png", big)
    try:
        fig_transfer(plt, out, results[0], notes)
    except Exception as e:
        import traceback
        traceback.print_exc()
        notes.append(f"[!] fig_clahe_transfer failed: {e}")
    notes += ["", "Files: fig1_pipeline, fig3_crops_sigma*, fig3_crops_sigma*_green, "
                  "fig3_crops_native, fig_noise_residuals, fig_fullview, fig_clahe_transfer "
                  "(.pdf + .png); tiles/*.png = single crops x4 (nearest) for custom layouts",
              f"time {time.time() - t0:.0f} s"]
    txt = "\n".join(notes) + "\n"
    U.atomic_write_text(out / "figure_notes.txt", txt)
    print("\n" + txt)
    return 0


if __name__ == "__main__":
    sys.exit(main())
