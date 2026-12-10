"""Portable CLGN entry point. Run from the repository root; no training by default."""
from pathlib import Path
import argparse, hashlib, json, sys
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'python'))
DEFAULT_MODEL = ROOT/'rtl/mem/l02/lgn.json'
DEFAULT_IMAGES = ROOT/'tb/fixtures/clgn/images.npz'


def main():
    if len(sys.argv) > 1 and sys.argv[1] == 'train':
        from clgn.train import main as train
        sys.argv = [sys.argv[0]] + sys.argv[2:]
        return train()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', choices=['describe','golden','generate','verify','export'])
    p.add_argument('--model', type=Path, default=DEFAULT_MODEL)
    p.add_argument('--images', type=Path, default=DEFAULT_IMAGES)
    p.add_argument('--checkpoint', type=Path)
    p.add_argument('--out', type=Path)
    a = p.parse_args()
    if a.command == 'export':
        assert a.checkpoint and a.out, 'export requires --checkpoint and --out'
        assert not a.out.exists(), 'Preserving existing export'
        import torch
        from clgn.model import CLGN, Config
        ck = torch.load(a.checkpoint, map_location='cpu', weights_only=False)
        m = CLGN(Config(**ck['cfg'])); m.load_state_dict(ck['state'])
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(m.export(), separators=(',',':')), encoding='utf-8')
        print('EXPORTED', a.out)
        return
    from clgn.golden import validate, infer
    net = json.loads(a.model.read_text(encoding='utf-8')); validate(net)
    if a.command == 'describe':
        print(json.dumps(dict(model_sha256=hashlib.sha256(a.model.read_bytes()).hexdigest(),
                              config=net['cfg'], classes=net['class_names'],
                              group_size=net['group_size'], count_width=net['group_size'].bit_length()), indent=2))
    elif a.command == 'golden':
        import numpy as np
        labels, counts, _ = infer(np.load(a.images)['images'], net)
        report = dict(model_sha256=hashlib.sha256(a.model.read_bytes()).hexdigest(),
                      labels=labels.tolist(), counts=counts.tolist(), images=len(labels),
                      scope='fixture correctness only; not test accuracy')
        if a.out:
            a.out.parent.mkdir(parents=True, exist_ok=True)
            a.out.write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
        print(json.dumps(report))
    elif a.command == 'generate':
        from clgn.gen_rtl import generate
        out = a.out or ROOT/'reports/L02/generated/clgn_core.v'
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(generate(net), encoding='utf-8', newline='\n')
        meta = dict(model_sha256=hashlib.sha256(a.model.read_bytes()).hexdigest(),
                    rtl_sha256=hashlib.sha256(out.read_bytes()).hexdigest(),
                    count_width=net['group_size'].bit_length())
        out.with_suffix('.meta.json').write_text(json.dumps(meta, indent=2)+'\n', encoding='utf-8')
        print('GENERATED', out, json.dumps(meta))
    elif a.command == 'verify':
        from clgn.verify import main as verify
        ck = a.checkpoint or ROOT/'models/clgn/b0_ep181/checkpoint.pt'
        if not ck.is_file():
            p.error(f'Missing {ck}. See models/clgn/README.md or pass --checkpoint PATH.')
        if not a.checkpoint:
            expected = json.loads((ROOT/'models/clgn/checkpoints.json').read_text(encoding='utf8'))
            if hashlib.sha256(ck.read_bytes()).hexdigest() != expected[ck.relative_to(ROOT).as_posix()]['sha256']:
                p.error('Baseline checkpoint SHA-256 mismatch. See models/clgn/README.md.')
        verify(a.model, ck, a.images, a.out or ROOT/'reports/L02/model_checks.json')


if __name__ == '__main__': main()
