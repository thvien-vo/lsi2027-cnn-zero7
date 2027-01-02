#!/usr/bin/env python3
"""Compare the thresholds of W1A2-R3 and W1A2-R4 from the ROM files and layer tables alone.

  python scripts/r4/check_thresholds.py

For every channel, every skip value and every possible accumulator value the 2-bit activation must be the
same, and the layer tables must agree in the skip input, the words, the channels and the weight base. The
first layer is not included, its thresholds are the same file in both designs.
"""
import re
import sys
from pathlib import Path
R = Path(__file__).resolve().parents[2]
rd=lambda p:[int(x,16) for x in p.read_text().split()]
r3=sum((rd(R/f"rtl/mem/r3/t{b}.mem") for b in range(3)),[]); r4=sum((rd(R/f"rtl/mem/r4/t{b}.mem") for b in range(2)),[])
# R3 layer table: nk-1, cout-1, skip flag, threshold base; R4 run_cfg: last word, channels-1, skip, threshold base, weight base
t3=(R/"rtl/r3/r3_layers.vh").read_text(); t4=(R/"rtl/r4/r4_layers.vh").read_text()
L3=re.findall(r"cfg = \{1'b(\d), 1'b(\d), 1'b(\d), 1'b(\d), 3'd(\d+), 2'd(\d), 2'd(\d), 5'd(\d+), 8'd(\d+), 2'd\d, 2'd\d, 2'd\d, 14'd(\d+), 12'd(\d+)\};  // (\w+)",t3)
L4=re.findall(r"run_cfg = \{1'b(\d), 1'b(\d), 1'b(\d), 5'd(\d+), 5'd(\d+), 7'd(\d+), 14'd(\d+), 11'd(\d+)\};  // (\w+)",t4)
assert len(L3)==len(L4)==16
n=bad=0; maxsum=0
for a,b in zip(L3,L4):
    assert a[11]==b[8] and a[2]==b[1] and a[7]==b[3] and a[8]==b[5] and a[9]==b[6], (a,b)   # skip, words, channels, weight base
    if a[0]=='1': continue
    skip=int(a[2]); nk=int(a[7])+1; top=216*nk; b3=int(a[10]); b4=int(b[7])
    for c in range(int(a[8])+1):
        if skip:
            e,o=r4[b4+2*c],r4[b4+2*c+1]; S=o>>3&511
            T=[(e&4095)<<3|e>>30&7,(e>>12&4095)<<3|e>>33&7,(o>>24&4095)<<3|o&7]
        else:
            w=r4[b4+c]; S=0; T=[(w>>12*k&4095)<<3 for k in range(3)]
        for s in range(4 if skip else 1):
            w=r3[b3+(4*c+s if skip else c)]; th=[w>>12*k&4095 for k in range(3)]
            assert th==sorted(th)
            for acc in range(top+1):
                v=8*acc+s*S; maxsum=max(maxsum,v); assert v<65536 and acc<8192
                n+=1; bad+=sum(acc>=x for x in th)!=sum(v>=x for x in T)
h=all(r4[1920+c]==r3[2944+(c+1)%128] for c in range(128))
print(f"cases {n}, different activations {bad}, largest 8*acc+s*S {maxsum} (< 65536), head weights equal {h}")
sys.exit(bad or not h)
