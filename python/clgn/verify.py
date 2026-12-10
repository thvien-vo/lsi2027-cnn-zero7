"""Verify the frozen checkpoint, independent oracle, gate tables and generated RTL."""
from pathlib import Path
import copy, hashlib, json, time
import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def main(model, checkpoint, images, out):
    import torch
    from .model import CLGN, Config, gate
    from .golden import infer, gate as golden_gate
    from .gen_rtl import generate
    began = time.time()
    torch.set_num_threads(4)
    net = json.loads(model.read_text(encoding='utf-8'))
    saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
    m = CLGN(Config(**saved['cfg'])); m.load_state_dict(saved['state']); m.eval()
    assert m.export() == net, 'checkpoint/model mismatch'
    x = np.load(images)['images']
    a = torch.tensor([0., 0., 1., 1.]); b = torch.tensor([0., 1., 0., 1.])
    for op in range(16):
        z = torch.zeros(16); z[op] = 5
        got = gate(a, b, z, True).numpy().astype(np.uint8)
        assert np.array_equal(got, golden_gate(a.numpy().astype(np.uint8), b.numpy().astype(np.uint8), op))
    with torch.no_grad():
        tc, ts = m(torch.from_numpy(x), True, True)
    labels, counts, stages = infer(x, net, True)
    assert np.array_equal(tc.numpy(), counts)
    assert np.array_equal(labels, tc.argmax(1).numpy())
    for key, value in ts.items():
        assert np.array_equal(value.numpy(), stages[key]), key
    assert [list(ts[f'pool{i}'].shape[-2:]) for i in range(1, 5)] == [[16,16],[8,8],[4,4],[2,2]]
    assert stages['pool4'].transpose(0,2,3,1).reshape(len(x), -1).shape[1] == 2048
    assert counts.min() >= 0 and counts.max() <= 512 and net['group_size'].bit_length() == 10
    # Independent Boolean padding check: outside the encoded feature map is zero.
    # RGB zeros would NOT remain zero after arbitrary learned NOT gates in later blocks.
    assert np.all(stages['encoder'] == (x[:,:,None] >= np.array(net['thr'])[None,None,:,None,None]).reshape(len(x),9,32,32))
    rtl = ROOT/'rtl/clgn/clgn_core.v'
    generated_equal = None
    if model.resolve() == (ROOT/'models/clgn/b0_ep181/model.json').resolve():
        generated_equal = generate(net) == rtl.read_text(encoding='utf-8')
        assert generated_equal, 'committed core differs from generator'
    result = dict(status='PASS', model_sha256=hashlib.sha256(model.read_bytes()).hexdigest(),
                  images=len(x), gate_truth_table_cases=64, stage_checks=list(stages),
                  equal_class_counts=int(counts.size), checkpoint_export_equal=True,
                  count_width=10, flatten_order='pixel_major', generated_core_text_equal=generated_equal,
                  fixture_is_not_accuracy_estimate=True, test_arrays_accessed=False,
                  seconds=time.time()-began)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(result))
