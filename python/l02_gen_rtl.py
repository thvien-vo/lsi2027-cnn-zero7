"""L02 JSON -> four-block CLGN RTL; defaults to a generated report copy."""
from pathlib import Path
import argparse,sys
from clgn.gen_rtl import generate
ROOT=Path(__file__).resolve().parents[1]
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--json',type=Path,default=ROOT/'rtl/mem/l02/lgn.json')
    p.add_argument('--out',type=Path,default=ROOT/'reports/L02/generated/clgn_core.v')
    a=p.parse_args()
    from clgn.cli import main as cli
    sys.argv=[sys.argv[0],'generate','--model',str(a.json),'--out',str(a.out)]
    cli()
if __name__=='__main__':main()
