"""L02 independent NumPy golden for the canonical four-block CLGN JSON."""
from pathlib import Path
import argparse,json,sys
from clgn.golden import infer as _infer,gate,validate
ROOT=Path(__file__).resolve().parents[1]
JSON=ROOT/'rtl/mem/l02/lgn.json'
def load(path=JSON):return json.loads(Path(path).read_text(encoding='utf-8'))
def infer(img,net,layers=False):
    labels,counts,stages=_infer(img,net,layers)
    return (labels,counts,stages) if layers else (labels,counts)
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--json',type=Path,default=JSON)
    p.add_argument('--images',type=Path,default=ROOT/'tb/fixtures/clgn/images.npz')
    a=p.parse_args()
    from clgn.cli import main as cli
    sys.argv=[sys.argv[0],'golden','--model',str(a.json),'--images',str(a.images)]
    cli()
if __name__=='__main__':main()
