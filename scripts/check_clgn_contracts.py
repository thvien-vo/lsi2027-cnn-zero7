"""RTL checks for max count, argmax ties and RGB threshold packing; no trained-model edits."""
from pathlib import Path
import copy, json, subprocess, sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'python'))
from clgn.golden import infer


def main():
    source=ROOT/'models/clgn/b0_ep181/model.json'
    net=json.loads(source.read_text(encoding='utf-8'))
    fixture=np.load(ROOT/'tb/fixtures/clgn/images.npz')['images'][:1]
    root=ROOT/'reports/clgn/contracts';root.mkdir(parents=True,exist_ok=True)
    scenarios=[('zero_tie',[],[0,0,0,0],0),('max_class3',[3],[0,0,0,512],3),
               ('max_tie12',[1,2],[0,512,512,0],1)]
    rows=[]
    for name,active,expected,label in scenarios:
        variant=copy.deepcopy(net);ops=variant['head'][-1]['op'];ops[:]=[0]*len(ops)
        for c in active:ops[c*512:(c+1)*512]=[15]*512
        lab,cnt,_=infer(fixture,variant)
        assert cnt.tolist()==[expected] and lab.tolist()==[label]
        model=root/(name+'.json');model.write_text(json.dumps(variant,separators=(',',':')),encoding='utf-8')
        output=root/name
        subprocess.run([sys.executable,str(ROOT/'scripts/run_clgn_core.py'),'--model',str(model),
                        '--limit','1','--out',str(output)],check=True,cwd=ROOT)
        result=json.loads((output/'result.json').read_text())
        assert result['status']=='PASS'
        rows.append(dict(name=name,expected_counts=expected,expected_label=label,images=1,modes=2))
    result=dict(status='PASS',canonical_model_unchanged=json.loads(source.read_text())==net,
                scope='synthetic diagnostic models; not accuracy candidates',scenarios=rows)
    assert result['canonical_model_unchanged']
    (root/'result.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result))


if __name__=='__main__':main()
