"""Continue training from the exact W1A2-R3 integer model (same network, same RTL, new ROM contents).

Why: with a refitted head the accuracy does not change, and images from the training pool score as low as
validation images. The binary body underfits, and dog is the class farthest below the teachers.
  1. Start from the integer model: thresholds are turned back into batch normalization, signs into weights.
  2. Two teachers give soft targets for every augmented image. Dog and cat images are drawn more often. The
     soft targets keep the class balance, so this spends capacity on cat/dog without a bias towards dog.
  3. No weight decay on binary weights. A moving average of the weights runs for the whole training.
Only the training pool is used for training. The epoch is chosen on validation. The 4,000 test images are not read.

  python python/r3/finetune.py --kit data/r3_kit            # CUDA, resumes by itself
  python python/r3/finetune.py --kit data/r3_kit --check    # conversion check only
  python python/r3/finetune.py --config python/r3/configs/ft_ep104.json          # settings of the released model
  python python/r3/finetune.py --config python/r3/configs/extra_edm_real.json    # with more training images
The kit holds teachers/ and data/ of the W1A2 3A run (configs/README.md). It is not part of this repository.
"""
import argparse, copy, json, os, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
ap = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
ap.add_argument("--kit", type=Path, required=True)
ap.add_argument("--npz", type=Path, default=ROOT / "data/r3/canonical_m1_q4_ema_polish.npz")
ap.add_argument("--split", type=Path, default=ROOT / "data/splits/split_indices.npz", help="validation indices of the CIFAR-10 training images")
ap.add_argument("--out", type=Path, default=ROOT / "reports/r3/finetune")
ap.add_argument("--epochs", type=int, default=120)
ap.add_argument("--polish", type=int, default=20, help="last epochs without cutout and cutmix")
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--latent", type=float, default=0.35, help="start value of |w| of the binary weights")
ap.add_argument("--per-class", type=int, nargs=4, default=[22000, 28000, 17000, 17000], help="images per epoch outside CIFAR-10")
ap.add_argument("--sdogs", type=float, default=0.25, help="share of Stanford Dogs in the dog images")
ap.add_argument("--extra", type=Path, nargs="*", default=[], help="outputs of extra_data.py and real_data.py, without _x.npy")
ap.add_argument("--extra-per-class", type=int, default=25000, help="images per class and epoch, shared equally by the sets of --extra")
ap.add_argument("--ema", type=float, default=0.998)
ap.add_argument("--temp", type=float, default=3.0)
ap.add_argument("--alpha", type=float, default=0.85, help="weight of the soft targets")
ap.add_argument("--bs", type=int, default=256)
ap.add_argument("--eval-every", type=int, default=4)
ap.add_argument("--seed", type=int, default=2029)
ap.add_argument("--check", action="store_true")
ap.add_argument("--limit", type=int, default=0, help="batches per epoch, for a short trial")
ap.add_argument("--config", type=Path, help="JSON file with values for the options above, see configs/")
pre = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
pre.add_argument("--config", type=Path)
conf = pre.parse_known_args()[0].config
if conf:                                                            # options on the command line win
    conf = json.loads(conf.read_text())
    unknown = set(conf) - {x.dest for x in ap._actions}
    assert not unknown, f"unknown options in the config file: {unknown}"
    for x in ap._actions:
        if x.dest in conf and x.type is Path:
            v = conf[x.dest]
            conf[x.dest] = [ROOT / p for p in v] if isinstance(v, list) else ROOT / v
            x.required = False
    ap.set_defaults(**conf)
a = ap.parse_args()
a.kit = a.kit.expanduser().resolve()
os.environ["W1A2_KIT"] = str(a.kit)
sys.path[:0] = [str(ROOT / "python/r3"), str(a.kit), str(a.kit / "source")]
import train_w1a2_m1_stem4_head8 as m1      # noqa: E402
base = m1.base
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NAMES = ("cat", "dog", "deer", "horse")


def slope(theta, off, lo, hi):
    """Thresholds C,S,3 -> a, b with level = round(a * y + b + skip): least squares on t = (k + 0.5 - s - b) / a."""
    c, s, _ = theta.shape
    g = (np.arange(3)[None] - np.arange(s)[:, None]).astype(np.float64)
    A, B = np.zeros(c), np.zeros(c)
    for i in range(c):
        t = theta[i].astype(np.float64)
        ok = (t > lo) & (t < hi)
        v, k = (t - off[i] - 0.5)[ok], g[ok]
        if len(np.unique(k)) < 2:                                   # constant channel
            lev = (t <= lo).sum(1)[0]
            A[i], B[i] = 1e-4, lev + (0.45 if lev == 0 else 0.0) * -1
            continue
        p, q = np.polyfit(k, v, 1)                                  # v = p * (k - s) + q
        A[i] = 1 / max(p, 1e-3)
        B[i] = 0.5 - q * A[i]
    return A, B


@torch.no_grad()
def from_integer(P, calib):
    """W1A2ResNetM1 that equals the integer model P up to the rounding of its thresholds."""
    net = m1.W1A2ResNetM1(tuple(P["widths"]), tuple(P["blocks"]), head_drop=0.0)
    net.set_quantize_weights(True)
    par = []
    w = P["stem_w_odd_int4"].astype(np.float32)
    net.stem.w.copy_(torch.from_numpy(w / 15 * 0.3))
    A, B = slope(P["stem_theta_int32"], np.zeros(len(w)), -51841, 51841)
    par.append((net.stem.bn, A * 128 / (3 * 0.3 / 15), A, B))      # y = y_int * scale / 128
    for b, blk in enumerate(net.blocks):
        for n, m in (("c1", blk.conv1), ("c2", blk.conv2), ("sc", blk.sc)):
            if m is None:
                continue
            bit = P[f"b{b}_{n}_w_bit"]
            m.w.copy_(torch.from_numpy((bit.astype(np.float32) * 2 - 1) * a.latent))
            A, B = slope(P[f"b{b}_{n}_theta"].astype(np.int64), 3 * P[f"b{b}_{n}_n_neg"].astype(np.int64), 0, 3 * bit[0].size + 1)
            par.append((m.bn, A, A, B))                             # y = y_int / 3
    for bn, G, _, B in par:                                         # mean 0, variance 1: output = G * y + B / 3
        bn.running_mean.zero_(); bn.running_var.fill_(1 - bn.eps)
        bn.weight.copy_(torch.from_numpy(G)); bn.bias.copy_(torch.from_numpy(B / 3))
    net.head.w.copy_(torch.from_numpy(P["head_w_int8"].astype(np.float32)) / 127)
    net.head.bias.copy_(torch.from_numpy(P["head_bias_int32"].astype(np.float32)) / 127 * net.head.scale / 3)
    net.to(dev).eval()
    acc = {}
    def hook(bn, x):
        y = x[0].double()
        s = acc.setdefault(bn, [0, 0, 0])
        s[0] += y.numel() // y.shape[1]; s[1] = s[1] + y.sum((0, 2, 3)); s[2] = s[2] + (y * y).sum((0, 2, 3))
    hs = [bn.register_forward_pre_hook(hook) for bn, *_ in par]
    for i in range(0, len(calib), 256):
        net(calib[i:i + 256].to(dev))
    for h in hs:
        h.remove()
    for bn, G, _, B in par:                                         # same function with the real mean and variance
        n, s1, s2 = acc[bn]
        mu = s1 / n; var = s2 / n - mu * mu
        G = torch.from_numpy(G).to(dev)
        bn.running_mean.copy_(mu); bn.running_var.copy_(var)
        bn.weight.copy_(G * (var + bn.eps).sqrt()); bn.bias.copy_(torch.from_numpy(B / 3).to(dev) + G * mu)
    return net


@torch.no_grad()
def integer_scores(net, sets):
    """Exact integer scores of the four hardware views: {name: [4 x N,4]}."""
    can = net.export_canonical_params(frac_bits=4)
    return can, {k: [m1.eval_m1(net, v, y, dev, canon_params=can)[2] for v in views(x)] for k, (x, y) in sets.items()}


def views(x):
    f = x.flip(3)
    return [x, f, base.shift_x_edge(f, -1), base.shift_x_edge(x, 1)]


def report(sc, sets):
    r = {}
    for k, (_, y) in sets.items():
        for n in (1, 4):
            acc, pc = base.score_metrics(sum(sc[k][:n]), y)
            r[f"{k}_{n}v"], r[f"{k}_{n}v_pc"] = round(acc, 2), [round(pc[c], 1) for c in NAMES]
    r["min4"] = min(r["ood_4v_pc"]); r["comb"] = round((r["cif_4v"] + r["ood_4v"]) / 2, 3)
    return r


def line(tag, r):
    f = lambda k: f"{r[k]:.2f} [{' '.join(f'{v:.1f}' for v in r[k + '_pc'])}]"
    print(f"{tag} 1 view: cifar {r['cif_1v']:.2f} ood {r['ood_1v']:.2f} | 4 views: cifar {f('cif_4v')} ood {f('ood_4v')} | comb {r['comb']:.2f}", flush=True)


def main():
    d = a.kit / "data"
    xc, yc, vxc, vyc, _, _, xo, yo, xd, yd, vxo, vyo = base.load_splits_3a(
        d / "four_classes.npz", a.split, d / "cinic10_imagenet_4cls.npz", d / "oxford_pet_catdog_32.npz",
        d / "stl10_4cls_32.npz", d / "stanford_dogs_clean_32.npz" if (d / "stanford_dogs_clean_32.npz").exists() else None)
    sets = {"cif": (vxc, vyc), "ood": (vxo, vyo)}
    P = dict(np.load(a.npz))
    torch.manual_seed(a.seed)
    pool = torch.cat([xc[torch.randperm(len(xc))[:1000]], xo[torch.randperm(len(xo))[:3000]]])
    net = from_integer(P, pool)
    _, sc = integer_scores(net, sets)
    r0 = report({k: [torch.from_numpy(s) for s in P[f"val_{k}_scores_4v_stack"]] for k in sets}, sets)
    line("integer model   ", r0)
    line("after conversion", report(sc, sets))
    same = np.mean([(sc[k][0].argmax(1).numpy() == P[f"val_{k}_scores_4v_stack"][0].argmax(1)).mean() for k in sets])
    print(f"same label as the integer model: {100 * same:.2f}%", flush=True)
    assert same > 0.94, "conversion failed"
    if a.check:
        return
    if dev.type == "cpu" and not a.limit:
        sys.exit("no CUDA GPU found")

    a.out.mkdir(parents=True, exist_ok=True)
    T = [base.council_mod.load_teacher(a.kit / "teachers" / n, dev) for n in ("teacher_r18_w64_95k.pt", "teacher2_resnet34_w64_95k_pet.pt")]
    xc, yc, xo, yo = xc.to(dev), yc.to(dev), xo.to(dev), yo.to(dev)
    if xd is not None:
        xd, yd = xd.to(dev), yd.to(dev)
    cls = [torch.nonzero(yo == c).squeeze(1) for c in range(4)]
    g = torch.Generator(device=dev).manual_seed(a.seed)
    ema = copy.deepcopy(net).eval()
    body = [m.w for m in net.modules() if isinstance(m, base.W1ConvBN2b)]
    ids = {id(p) for p in body}
    opt = torch.optim.AdamW([{"params": body, "weight_decay": 0.0},
                             {"params": [p for p in net.parameters() if id(p) not in ids], "weight_decay": 1e-4}], lr=a.lr)
    ex = [np.load(f"{p}_x.npy", mmap_mode="r") for p in a.extra]
    ey = [np.load(f"{p}_y.npy") for p in a.extra]
    share = a.extra_per_class // max(len(ex), 1)
    assert all(np.bincount(y, minlength=4).min() > 0 for y in ey), "an extra set has no image of one class"
    for p, y in zip(a.extra, ey):
        print(f"extra images {p.name}: {np.bincount(y, minlength=4).tolist()} per class, {share} of each per epoch", flush=True)
    nout = sum(a.per_class) + 4 * share * len(ex)
    steps = a.limit or -(-(2 * len(xc) + nout) // a.bs)
    total, hist, start, best = a.epochs * steps, [], 1, r0["comb"]
    last = a.out / "latest.pt"
    if last.exists():
        ck = torch.load(last, map_location=dev, weights_only=False)
        net.load_state_dict(ck["net"]); ema.load_state_dict(ck["ema"]); opt.load_state_dict(ck["opt"])
        g.set_state(ck["g"].cpu()); start, hist, best = ck["ep"] + 1, ck["hist"], ck["best"]
        print(f"resumed after epoch {ck['ep']}", flush=True)

    def extra_data(ep):
        """Other extra images in every epoch. The files stay on the disk, only this selection is read."""
        r, x, y = np.random.default_rng((a.seed, ep)), [], []
        for m, k in zip(ex, ey):
            i = [np.flatnonzero(k == c) for c in range(4)]
            # a class with too few images is used completely, the rest are repeats
            i = np.sort(np.concatenate([r.choice(v, share, replace=False) if len(v) >= share else
                                        np.concatenate([v, r.choice(v, share - len(v))]) for v in i]))
            x.append(np.asarray(m[i])); y.append(k[i])
        return torch.from_numpy(np.concatenate(x)).to(dev), torch.from_numpy(np.concatenate(y)).to(dev)

    def epoch_data(ep):
        x, y = [xc, xc], [yc, yc]
        for c, n in enumerate(a.per_class):
            nd = int(n * a.sdogs) if c == 1 and xd is not None else 0
            i = base.sample_n(cls[c], n - nd, g)
            x.append(xo[i]); y.append(yo[i])
            if nd:
                j = base.sample_n(torch.arange(len(xd), device=dev), nd, g)
                x.append(xd[j]); y.append(yd[j])
        real = sum(map(len, x))
        if ex:
            xe, ye2 = extra_data(ep)
            x.append(xe); y.append(ye2)
        return torch.cat(x), torch.cat(y), real

    for ep in range(start, a.epochs + 1):
        t0, clean, tot = time.time(), ep > a.epochs - a.polish, 0.0
        x, y, real = epoch_data(ep)
        perm = torch.randperm(len(x), generator=g, device=dev)
        net.train()
        for it in range(steps):
            s = (ep - 1) * steps + it
            lr = a.lr * min(1.0, (s + 1) / steps) * 0.5 * (1 + np.cos(np.pi * s / total)) + 5e-6
            for q in opt.param_groups:
                q["lr"] = lr
            i = perm[it * a.bs:(it + 1) * a.bs]
            xb, yb = base.augment_det(x[i], g), y[i]
            ya, yb2, lam = yb, yb, 1.0
            if not clean:
                if torch.rand(1, generator=g, device=dev).item() < 0.25:
                    xb, ya, yb2, lam = base.cutmix_det(xb, yb, g)
                else:
                    xb = base.cutout_det(xb, 8, g)
            with torch.no_grad(), torch.autocast(dev.type, torch.bfloat16):
                xf = xb.float() / 255
                t = (sum(m(xf) for m in T) / len(T)).float()
            o = net(xb)
            kl = F.kl_div(F.log_softmax(o / a.temp, 1), F.softmax(t / a.temp, 1), reduction="batchmean") * a.temp ** 2
            ce = lam * F.cross_entropy(o, ya) + (1 - lam) * F.cross_entropy(o, yb2)
            loss = a.alpha * kl + (1 - a.alpha) * ce
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            with torch.no_grad():
                dec = min(a.ema, (s + 1) / (s + 10))
                torch._foreach_lerp_(list(ema.parameters()), list(net.parameters()), 1 - dec)
            tot += float(loss.detach())
            if a.limit and it % 20 == 19:
                print(f"  step {it + 1} loss {tot / (it + 1):.4f} {(it + 1) * a.bs / (time.time() - t0):.0f} img/s", flush=True)
        rec = dict(ep=ep, loss=round(tot / steps, 4), lr=round(lr, 6))
        if ep % a.eval_every == 0 or clean or ep == a.epochs:
            e = copy.deepcopy(ema)
            base.recalibrate_bn(e, x[perm[perm < real][:24 * a.bs]], dev, g, n_batches=24, bs=a.bs)   # real images only
            can, sc = integer_scores(e, sets)
            r = report(sc, sets); rec.update(r)
            line(f"ep {ep:3d}/{a.epochs} loss {rec['loss']:.4f} {time.time() - t0:5.0f}s", r)
            if r["comb"] > best:
                best = r["comb"]
                gold = {f"val_{k}_scores_4v_stack": np.stack([v.numpy().astype(np.int32) for v in sc[k]]) for k in sets}
                e.save_canonical_npz(can, a.out / "best.npz", golden=gold)
                (a.out / "best.json").write_text(json.dumps(rec, indent=1) + "\n")
                print("  better than the start model: saved best.npz", flush=True)
        else:
            print(f"ep {ep:3d}/{a.epochs} loss {rec['loss']:.4f} {time.time() - t0:5.0f}s", flush=True)
        hist.append(rec)
        base.atomic_save(dict(net=net.state_dict(), ema=ema.state_dict(), opt=opt.state_dict(), g=g.get_state(), ep=ep, hist=hist, best=best), last)
        (a.out / "history.json").write_text(json.dumps(hist, indent=1) + "\n")
    line("start ", r0)
    print(f"FINETUNE_DONE best comb {best:.2f} (start {r0['comb']:.2f})", flush=True)


if __name__ == "__main__":
    main()
