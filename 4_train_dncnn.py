import argparse
import math
import os
import sys
import time

import numpy as np
import cv2

import ioegc_utils as U
import ioegc_config as C


def load_images(stems, by_stem, mask_dir, patch, with_flat=False):
    data = []
    for s in stems:
        rgb = U.read_rgb(by_stem[s])
        fov, _ = U.load_master_fov(by_stem[s], rgb, mask_dir)
        flat = (U.regions((rgb * fov[..., None]).astype(np.uint8), fov)["flat"]
                if with_flat else None)
        L = U.rgb_to_lab((rgb * fov[..., None]).astype(np.float32))[0]
        interior = U.interior_of(fov)
        ii = cv2.integral(interior.astype(np.uint8))
        H, W = interior.shape
        ys, xs = np.mgrid[0:H - patch:4, 0:W - patch:4]
        tot = (ii[ys + patch, xs + patch] - ii[ys, xs + patch] - ii[ys + patch, xs] + ii[ys, xs])
        ok = tot == patch * patch
        data.append({"stem": s, "L": np.clip(np.rint(L), 0, 255).astype(np.uint8),
                     "Lf": L, "fov": fov, "interior": interior, "flat": flat,
                     "yx": np.stack([ys[ok], xs[ok]], 1).astype(np.int32)})
    return data


def main():
    ap = argparse.ArgumentParser(description="optional DnCNN training (D2)")
    ap.add_argument("--iters", type=int, default=C.DNCNN["iters"])
    ap.add_argument("--batch", type=int, default=C.DNCNN["batch"])
    ap.add_argument("--max-train-images", type=int, default=C.DNCNN["max_train_images"])
    ap.add_argument("--device", default="")
    ap.add_argument("--fresh", action="store_true")
    args = ap.parse_args()
    out = U.start_stage("4_dncnn")
    try:
        import torch
    except ImportError:
        raise SystemExit("ERROR: torch is not installed (pip install torch); D2 is optional")
    dev = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    if dev == "cpu":
        torch.set_num_threads(max(1, os.cpu_count() or 1))
    print(f"  device {dev}" + (f" ({torch.cuda.get_device_name(0)})" if dev == "cuda" else
                               "   [!] CPU training is slow; consider --iters 3000"))
    D = C.DNCNN
    P = D["patch"]
    subsets = U.load_json(C.OUT_DIR / "1_data" / "subsets.json")
    L_ = U.get_layout()
    by_stem = {p.stem: str(p) for p in U.list_images(L_["masters"])}
    train = [s for s in subsets["train"] if s in by_stem]
    rng = np.random.default_rng(C.SEED)
    rng.shuffle(train)
    nval = min(D["val_images"], max(1, len(train) // 10))
    val_stems, tr_stems = train[:nval], train[nval:nval + args.max_train_images]
    print(f"  TRAIN masters available {len(train)}: training on {len(tr_stems)}, "
          f"validating on {len(val_stems)}")
    if len(tr_stems) < 5:
        raise SystemExit("ERROR: too few TRAIN masters")
    t0 = time.time()
    mask_dir = str(L_["mask_dir"]) if L_["mask_dir"] else None
    data = load_images(tr_stems, by_stem, mask_dir, P)
    data = [d for d in data if len(d["yx"])]
    vdata = load_images(val_stems, by_stem, mask_dir, P, with_flat=True)
    print(f"  loaded in {time.time() - t0:.0f} s")
    # validation crops: flattest 256x256 crop per image, fixed noise
    vcrops = []
    for d in vdata:
        cr = U.choose_crops(d["interior"], d["flat"], 256, 1)
        if not cr:
            continue
        y, x = cr[0]
        clean = d["Lf"][y:y + 256, x:x + 256].astype(np.float32)
        n = U.noise_field(d["stem"], D["val_sigma"], clean.shape, extra=77)
        vcrops.append((clean, clean + n))
    sig_v = D["val_sigma"]
    ref_bm3d = float(np.mean([U.psnr_region(U._bm3d(nz, sig_v), cl, np.ones_like(cl, bool))
                              for cl, nz in vcrops])) if vcrops else math.nan
    ref_noisy = float(np.mean([U.psnr_region(nz, cl, np.ones_like(cl, bool))
                               for cl, nz in vcrops])) if vcrops else math.nan
    print(f"  validation ({len(vcrops)} crops, sigma {sig_v}): noisy {ref_noisy:.2f} dB, "
          f"BM3D(sigma) {ref_bm3d:.2f} dB")

    torch.manual_seed(C.SEED)
    arch = {"depth": D["depth"], "channels": D["channels"]}
    model = U.make_dncnn(**arch).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=D["lr"])
    use_amp = dev == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    start_it, best, log = 0, -1.0, []
    last_p, best_p = out / "last.pt", out / "best.pt"
    if last_p.is_file() and not args.fresh:
        ck = torch.load(last_p, map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        start_it, best, log = ck["it"], ck.get("best", -1.0), ck.get("log", [])
        print(f"  resumed from iteration {start_it} (best val {best:.2f} dB)")

    def save(path, it):
        tmp = str(path) + ".tmp"
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "it": it,
                    "best": best, "log": log, "arch": arch, "seed": C.SEED,
                    "train_stems": tr_stems, "val_stems": val_stems,
                    "sigma_max": D["sigma_max"]}, tmp)
        os.replace(tmp, path)

    def validate():
        model.eval()
        ps = []
        with torch.no_grad():
            for cl, nz in vcrops:
                y = U.dncnn_apply({"model": model, "device": dev}, nz, sig_v)
                ps.append(U.psnr_region(y, cl, np.ones_like(cl, bool)))
        model.train()
        return float(np.mean(ps)) if ps else math.nan

    brng = np.random.default_rng(C.SEED + start_it)
    model.train()
    t1 = time.time()
    run_loss = []
    for it in range(start_it, args.iters):
        lr = D["lr_min"] + 0.5 * (D["lr"] - D["lr_min"]) * (1 + math.cos(math.pi * it / args.iters))
        for g in opt.param_groups:
            g["lr"] = lr
        idx = brng.integers(0, len(data), args.batch)
        batch = np.empty((args.batch, 1, P, P), np.float32)
        for b, k in enumerate(idx):
            d = data[k]
            y, x = d["yx"][brng.integers(0, len(d["yx"]))]
            p = d["L"][y:y + P, x:x + P].astype(np.float32)
            p = np.rot90(p, int(brng.integers(0, 4)))
            if brng.random() < 0.5:
                p = p[:, ::-1]
            batch[b, 0] = p
        sig = brng.uniform(0, D["sigma_max"], (args.batch, 1, 1, 1)).astype(np.float32)
        noisy = batch + brng.standard_normal(batch.shape).astype(np.float32) * sig
        xc = torch.from_numpy(batch / 255.0).to(dev)
        xn = torch.from_numpy(noisy / 255.0).to(dev)
        sm = torch.from_numpy(np.broadcast_to(sig / 255.0, batch.shape).copy()).to(dev)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
            loss = torch.nn.functional.l1_loss(model(xn, sm), xc)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        run_loss.append(float(loss.item()))
        if (it + 1) % 100 == 0 and (it + 1) % D["val_every"] != 0:
            el = time.time() - t1
            rate = (it + 1 - start_it) / max(el, 1e-6)
            print(f"  it {it + 1:6d}  loss {np.mean(run_loss[-100:]):.5f}  {rate:.2f} it/s  "
                  f"eta {(args.iters - it - 1) / max(rate, 1e-9) / 60:.1f} min", flush=True)
        if (it + 1) % D["val_every"] == 0 or it + 1 == args.iters:
            v = validate()
            log.append({"it": it + 1, "loss": float(np.mean(run_loss[-200:])), "lr": lr,
                        "val_psnr": v, "minutes": (time.time() - t1) / 60})
            if v > best:
                best = v
                save(best_p, it + 1)
            print(f"  it {it + 1:6d}  loss {log[-1]['loss']:.5f}  lr {lr:.2e}  val {v:.2f} dB "
                  f"(best {best:.2f}; BM3D {ref_bm3d:.2f})  {log[-1]['minutes']:.1f} min",
                  flush=True)
        if (it + 1) % D["ckpt_every"] == 0 or it + 1 == args.iters:
            save(last_p, it + 1)
    U.atomic_save_csv(out / "train_log.csv", log)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.6))
        ax[0].plot([r["it"] for r in log], [r["loss"] for r in log])
        ax[0].set_xlabel("iteration")
        ax[0].set_ylabel("L1 loss")
        ax[1].plot([r["it"] for r in log], [r["val_psnr"] for r in log], label="DnCNN")
        ax[1].axhline(ref_bm3d, color="k", ls="--", lw=0.8, label="BM3D($\\sigma$)")
        ax[1].axhline(ref_noisy, color="grey", ls=":", lw=0.8, label="noisy")
        ax[1].set_xlabel("iteration")
        ax[1].set_ylabel(f"val PSNR at $\\sigma$={sig_v} (dB)")
        ax[1].legend(fontsize=7, frameon=False)
        fig.tight_layout()
        fig.savefig(out / "fig_training.png", dpi=300)
        plt.close(fig)
    except Exception as e:
        print(f"  [!] figure failed: {e}")
    txt = (f"DnCNN (D2) training summary ({time.strftime('%Y-%m-%d %H:%M')})\n"
           f"device {dev}; arch {arch}; iterations {args.iters}; batch {args.batch}; "
           f"train images {len(tr_stems)}; val crops {len(vcrops)}\n"
           f"validation PSNR at sigma {sig_v}: best DnCNN {best:.2f} dB | BM3D(sigma) "
           f"{ref_bm3d:.2f} dB | noisy {ref_noisy:.2f} dB\n"
           f"checkpoint: {best_p}\nnext: python 5_benchmark_pipelines.py --with-dncnn\n")
    U.atomic_write_text(out / "train_summary.txt", txt)
    print("\n" + txt)
    return 0


if __name__ == "__main__":
    sys.exit(main())
