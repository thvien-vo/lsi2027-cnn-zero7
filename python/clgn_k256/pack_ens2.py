"""Pack two k=256 Hash-Wire CLGN checkpoints into BRAM-programmed ROMs and verification fixtures.

Generates power-of-2 single-port op-only ROMs for XC7S25 (43.5 / 45 BRAM total, 0 DSP):
  - rtl/mem/l02p_ens2/tree_b{0,1,2,3}.mem  (27,136 trees x 28b = 23.5 BRAM)
  - rtl/mem/l02p_ens2/head_b{0,1,2}.mem    (114,688 head gates x 4b = 14.0 BRAM)
  - rtl/mem/l02p_ens2/lgnp_cfg.vh          (hash seeds, CNTW=13, PAR=1)
  - rtl/mem/l02p_ens2/lgnp_enc.v           (shared YCoCg-R + dual learned-threshold encoder)
  - tb/fixtures/clgn_k256_ens2/{pixels.hex, expected.hex, spi_bytes.hex} (optional, if --data-npz given)
"""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]

sys.path.insert(0, str(SCRIPT_DIR))
import l02_lgn as lg  # noqa: E402
import l02_wire as wire  # noqa: E402
import l02_golden as golden  # noqa: E402


def export_ckpt_to_dict(ckpt_path: Path):
    ckpt_path = Path(ckpt_path)
    if not ckpt_path.is_file():
        raise SystemExit(f'Missing {ckpt_path}. See models/clgn/README.md or pass --ckpt0 and --ckpt1.')
    manifest = json.loads((REPO_ROOT / 'models/clgn/checkpoints.json').read_text(encoding='utf8'))
    for name, entry in manifest.items():
        if ckpt_path.resolve() == (REPO_ROOT / name).resolve():
            if hashlib.sha256(ckpt_path.read_bytes()).hexdigest() != entry['sha256']:
                raise SystemExit(f'Checkpoint SHA-256 mismatch for {name}. See models/clgn/README.md.')
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ck["cfg"]
    assert cfg.get("wire") == "hash", f"Expected --wire hash checkpoint: {ckpt_path}"
    assert cfg.get("pad"), f"Expected --pad checkpoint: {ckpt_path}"
    assert tuple(cfg["ks"]) == (256, 1024, 4096, 8192), cfg["ks"]
    assert tuple(cfg["head"]) == (32768, 16384, 8192), cfg["head"]
    model = lg.LGN.from_cfg(cfg)
    model.load_state(ck["state"])
    model.act_dtype = torch.float32
    model.hard_dtype = torch.float32
    model.eval()
    thr = model.learn_thr.int_thr() if model.learn_thr is not None else model.thr
    gfn = model.gfn
    net = {
        "cfg": cfg,
        "thr": thr,
        "g": model.g,
        "color": model.color,
        "pad": model.pad,
        "wire": "hash",
        "seed": int(cfg["seed"]),
        "convs": [],
        "head": [],
    }
    for conv in model.convs:
        ch, pos = conv.leaves()
        net["convs"].append({
            "c_in": conv.c_in, "k": conv.k,
            "ch": ch.tolist(), "pos": pos.tolist(),
            "op": gfn.ids(conv.z).tolist(),
        })
    for layer in model.head:
        a, b = layer.wires()
        net["head"].append({
            "a": a.tolist(), "b": b.tolist(),
            "op": gfn.ids(layer.z).reshape(-1).tolist(),
        })
    return model, net, ck


def extract_ops(net):
    tree_words = []
    for cv in net["convs"]:
        for op in cv["op"]:
            w = 0
            for j in range(7):
                w |= (int(op[j]) & 0xF) << (4 * j)
            tree_words.append(w)
    head_words = []
    for hl in net["head"]:
        for op in hl["op"]:
            head_words.append(int(op) & 0xF)
    assert len(tree_words) == 13568, len(tree_words)
    assert len(head_words) == 57344, len(head_words)
    return tree_words, head_words


def write_mem_hex(path: Path, words, hex_digits: int):
    path.write_text("\n".join(f"{w:0{hex_digits}x}" for w in words) + "\n", encoding="utf-8")


def gen_dual_enc_verilog(thr0, thr1) -> str:
    lines = [
        "// Auto-generated dual YCoCg-R thermometer encoder (Model 0 + Model 1 learned thresholds).",
        "module lgnp_enc2 (",
        "    input  wire [23:0] in_data,",
        "    output wire [20:0] enc0,",
        "    output wire [20:0] enc1",
        ");",
        "    wire [9:0] co2_w = ({2'b0, in_data[7:0]} + 10'd256 - {2'b0, in_data[23:16]}) >> 1;",
        "    wire [9:0] ct_w  = {2'b0, in_data[23:16]} + co2_w - 10'd128;",
        "    wire [9:0] cg2_w = ({2'b0, in_data[15:8]} + 10'd256 - ct_w) >> 1;",
        "    wire [9:0] cy_w  = ct_w + cg2_w - 10'd128;",
    ]
    for m_idx, thr in enumerate([thr0, thr1]):
        idx = 0
        for ch_i, cname in enumerate(["cy_w[7:0]", "co2_w[7:0]", "cg2_w[7:0]"]):
            for tv in thr[ch_i]:
                lines.append(f"    assign enc{m_idx}[{idx}] = ({cname} >= 8'd{int(tv)});")
                idx += 1
    lines.append("endmodule")
    return "\n".join(lines) + "\n"


def gen_cfg_vh(seed0: int, seed1: int) -> str:
    def seeds_of(seed):
        cs = [wire.seed16(seed, i) for i in range(4)]
        hs = [wire.seed16(seed, 4 + i) for i in range(3)]
        return cs, hs

    cs0, hs0 = seeds_of(seed0)
    cs1, hs1 = seeds_of(seed1)
    return "\n".join([
        "// Auto-generated L02-P Hash-Wire 2-Model Sequential Ensemble config (PAR=1, Ping-Pong RAM)",
        "localparam integer C0     = 21;",
        "localparam integer K1     = 256;",
        "localparam integer K2     = 1024;",
        "localparam integer K3     = 4096;",
        "localparam integer K4     = 8192;",
        "localparam integer NT_ONE = 13568;",
        "localparam integer NT_ALL = 27136;",
        "localparam integer TB2    = 256;",
        "localparam integer TB3    = 1280;",
        "localparam integer TB4    = 5376;",
        "localparam integer HG1    = 32768;",
        "localparam integer HG2    = 16384;",
        "localparam integer HG3    = 8192;",
        "localparam integer NH_ONE = 57344;",
        "localparam integer NH_ALL = 114688;",
        "localparam integer G      = 2048;",
        "localparam integer TW     = 28;",
        "localparam integer HW     = 4;",
        "localparam integer CNTW   = 13;  // max 2 * 2048 = 4096",
        "localparam integer PAR    = 1;",
        f"localparam [15:0] SEED_M0_C0 = 16'h{cs0[0]:04x};",
        f"localparam [15:0] SEED_M0_C1 = 16'h{cs0[1]:04x};",
        f"localparam [15:0] SEED_M0_C2 = 16'h{cs0[2]:04x};",
        f"localparam [15:0] SEED_M0_C3 = 16'h{cs0[3]:04x};",
        f"localparam [15:0] SEED_M0_H0 = 16'h{hs0[0]:04x};",
        f"localparam [15:0] SEED_M0_H1 = 16'h{hs0[1]:04x};",
        f"localparam [15:0] SEED_M0_H2 = 16'h{hs0[2]:04x};",
        f"localparam [15:0] SEED_M1_C0 = 16'h{cs1[0]:04x};",
        f"localparam [15:0] SEED_M1_C1 = 16'h{cs1[1]:04x};",
        f"localparam [15:0] SEED_M1_C2 = 16'h{cs1[2]:04x};",
        f"localparam [15:0] SEED_M1_C3 = 16'h{cs1[3]:04x};",
        f"localparam [15:0] SEED_M1_H0 = 16'h{hs1[0]:04x};",
        f"localparam [15:0] SEED_M1_H1 = 16'h{hs1[1]:04x};",
        f"localparam [15:0] SEED_M1_H2 = 16'h{hs1[2]:04x};",
    ]) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt0", type=Path, default=REPO_ROOT / "models/clgn/k256_ens2/model0_p7_raw_ep36/checkpoint.pt")
    ap.add_argument("--ckpt1", type=Path, default=REPO_ROOT / "models/clgn/k256_ens2/model1_k256_light_ep71/checkpoint.pt")
    ap.add_argument("--mem-dir", type=Path, default=REPO_ROOT / "rtl/mem/l02p_ens2")
    ap.add_argument("--vec-dir", type=Path, default=REPO_ROOT / "tb/fixtures/clgn_k256_ens2")
    ap.add_argument("--data-npz", type=Path, default=None, help="Optional four_classes.npz to regenerate validation vectors")
    ap.add_argument("--split-npz", type=Path, default=REPO_ROOT / "models/clgn/b0_ep181/split_indices.npz")
    ap.add_argument("--n-vec", type=int, default=8)
    args = ap.parse_args()

    args.mem_dir.mkdir(parents=True, exist_ok=True)
    print(f"Loading Model 0: {args.ckpt0}")
    m0, net0, _ = export_ckpt_to_dict(args.ckpt0)
    print(f"Loading Model 1: {args.ckpt1}")
    m1, net1, _ = export_ckpt_to_dict(args.ckpt1)

    t0, h0 = extract_ops(net0)
    t1, h1 = extract_ops(net1)
    t_all = t0 + t1
    h_all = h0 + h1

    write_mem_hex(args.mem_dir / "tree_b0.mem", t_all[0:16384], 7)
    write_mem_hex(args.mem_dir / "tree_b1.mem", t_all[16384:24576], 7)
    write_mem_hex(args.mem_dir / "tree_b2.mem", t_all[24576:26624], 7)
    write_mem_hex(args.mem_dir / "tree_b3.mem", t_all[26624:27136], 7)
    write_mem_hex(args.mem_dir / "head_b0.mem", h_all[0:65536], 1)
    write_mem_hex(args.mem_dir / "head_b1.mem", h_all[65536:98304], 1)
    write_mem_hex(args.mem_dir / "head_b2.mem", h_all[98304:114688], 1)

    (args.mem_dir / "lgnp_cfg.vh").write_text(gen_cfg_vh(net0["seed"], net1["seed"]), encoding="utf-8")
    (args.mem_dir / "lgnp_enc.v").write_text(gen_dual_enc_verilog(net0["thr"], net1["thr"]), encoding="utf-8")
    print(f"Wrote 7 .mem ROMs + lgnp_cfg.vh + lgnp_enc.v -> {args.mem_dir}")

    if args.data_npz is not None:
        args.vec_dir.mkdir(parents=True, exist_ok=True)
        with np.load(args.data_npz) as d:
            x_all = d["train_all_x"]
            y_all = d["train_all_y"]
        if x_all.ndim == 4 and x_all.shape[-1] == 3:
            x_all = np.transpose(x_all, (0, 3, 1, 2)).copy()
        vi = np.load(args.split_npz)["validation_indices"][:args.n_vec]
        xv, yv = x_all[vi], y_all[vi]
        with torch.no_grad():
            pt_c0 = torch.round(m0(torch.from_numpy(xv), hard=True)).long().numpy()
            pt_c1 = torch.round(m1(torch.from_numpy(xv), hard=True)).long().numpy()
        _, g_c0 = golden.infer(xv, net0)
        _, g_c1 = golden.infer(xv, net1)
        g_c0, g_c1 = g_c0.astype(np.int64), g_c1.astype(np.int64)
        assert np.array_equal(pt_c0, g_c0) and np.array_equal(pt_c1, g_c1)
        pix_lines, spi_lines, exp_lines = [], [], []
        for i in range(args.n_vec):
            img = xv[i]
            ens_c = [int(g_c0[i, c] + g_c1[i, c]) for c in range(4)]
            ens_lbl = int(np.argmax(ens_c))
            for r in range(32):
                for col in range(32):
                    R, Gv, B = int(img[0, r, col]), int(img[1, r, col]), int(img[2, r, col])
                    pix_lines.append(f"{(B << 16) | (Gv << 8) | R:06x}")
                    spi_lines.extend([f"{R:02x}", f"{Gv:02x}", f"{B:02x}"])
            exp_lines.append(f"{ens_lbl:x} {ens_c[0]:04x} {ens_c[1]:04x} {ens_c[2]:04x} {ens_c[3]:04x}")
        (args.vec_dir / "pixels.hex").write_text("\n".join(pix_lines) + "\n", encoding="ascii")
        (args.vec_dir / "spi_bytes.hex").write_text("\n".join(spi_lines) + "\n", encoding="ascii")
        (args.vec_dir / "expected.hex").write_text("\n".join(exp_lines) + "\n", encoding="ascii")
        print(f"GOLDEN_PYTORCH_MATCH: {args.n_vec}/{args.n_vec} bit-exact -> {args.vec_dir}")
    print("ENS2_PACK_VERIFIED_PASS")


if __name__ == "__main__":
    main()
