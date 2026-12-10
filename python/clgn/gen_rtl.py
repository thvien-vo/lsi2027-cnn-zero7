"""JSON -> static CLGN RTL. Four padded blocks and three registered gate heads.

One frame in flight, held output until ready. No model change or folding knob.
"""
from pathlib import Path
import argparse,json,hashlib,math
from .golden import validate

ROOT=Path(__file__).resolve().parents[2]
EXPR=["1'b0",'({a}&{b})','({a}&~({b}))','{a}','(~({a})&{b})','{b}',
      '({a}^{b})','({a}|{b})','~({a}|{b})','~({a}^{b})','~({b})',
      '({a}|~({b}))','~({a})','(~({a})|{b})','~({a}&{b})',"1'b1"]

def gate(op,a,b):return EXPR[op].format(a=a,b=b)

def tree(l,k,win):
    a=[f'{win}[{p*l["cin"]+c}]' for c,p in zip(l['ch'][k],l['pos'][k])];ops=l['op'][k]
    b=[gate(ops[j],a[2*j],a[2*j+1]) for j in range(4)]
    c=[gate(ops[4+j],b[2*j],b[2*j+1]) for j in range(2)]
    return gate(ops[6],*c)

def generate(net):
    validate(net);nc=net['cfg']['classes'];gs=net['group_size'];cw=gs.bit_length();lw=max(1,(nc-1).bit_length())
    L=[];w=L.append
    w('// Generated static circuit. Zero-padding is applied to feature BIT PLANES.')
    w('module clgn_core(input wire clk_sys,rst,input wire in_valid,output wire in_ready,')
    w(f' input wire [23:0] in_data,output reg out_valid,input wire out_ready,output reg [{lw-1}:0] out_label,output reg [{nc*cw-1}:0] out_count);')
    w('reg [10:0] input_pixels; reg frame_wait;')
    w('always @(posedge clk_sys)begin if(rst)begin input_pixels<=0;frame_wait<=0;end else begin')
    w(' if(in_valid&&in_ready)begin if(input_pixels==1023)begin input_pixels<=0;frame_wait<=1;end else input_pixels<=input_pixels+1\'b1;end')
    w(' if(out_valid&&out_ready)frame_wait<=0;end end')
    cin=3*len(net['thr']);w(f'wire [{cin-1}:0] enc;')
    for c in range(3):
        for j,th in enumerate(net['thr']):w(f'assign enc[{c*len(net["thr"])+j}]=(in_data[{c*8}+:8]>=8\'d{th});')
    sv='(in_valid&&!frame_wait)';sd='enc';sr='front_ready';hw=32
    w('wire front_ready,p2_ready,p3_ready,p4_ready,flatten_ready; assign in_ready=front_ready&&!frame_wait&&!rst;')
    for i,l in enumerate(net['convs'],1):
        k=l['k'];nxt=f'p{i+1}_ready' if i<4 else 'flatten_ready'
        w(f'wire pad{i}_v,pad{i}_r,win{i}_v,win{i}_r,t{i}_r,p{i}_v;')
        w(f'wire [{cin-1}:0] pad{i}_d; wire [{9*cin-1}:0] win{i}_d;wire [{k-1}:0] t{i}_w,p{i}_d;')
        w(f'clgn_pad1 #(.W({hw}),.H({hw}),.DW({cin})) pad{i}(clk_sys,rst,{sv},{sr},{sd},pad{i}_v,pad{i}_r,pad{i}_d);')
        w(f'clgn_window3x3 #(.W({hw+2}),.H({hw+2}),.DW({cin})) win{i}(clk_sys,rst,pad{i}_v,pad{i}_r,pad{i}_d,win{i}_v,win{i}_r,win{i}_d);')
        for j in range(k):w(f'assign t{i}_w[{j}]={tree(l,j,f"win{i}_d")};')
        w(f'reg [{k-1}:0] t{i}_q;reg t{i}_v;assign win{i}_r=!t{i}_v||t{i}_r;')
        w(f'always @(posedge clk_sys)begin if(rst)t{i}_v<=0;else if(win{i}_r)begin t{i}_v<=win{i}_v;if(win{i}_v)t{i}_q<=t{i}_w;end end')
        w(f'clgn_orpool2 #(.W({hw}),.H({hw}),.C({k})) pool{i}(clk_sys,rst,t{i}_v,t{i}_r,t{i}_q,p{i}_v,{nxt},p{i}_d);')
        sv=f'p{i}_v';sd=f'p{i}_d';sr=nxt;cin=k;hw//=2
    nf=4*cin;w(f'reg [{nf-1}:0] f_q;reg [1:0] fp;reg fv;assign flatten_ready=!fv;')
    w('always @(posedge clk_sys)begin if(rst)begin fp<=0;fv<=0;end else begin fv<=0;')
    w(f'if(p4_v&&flatten_ready)begin f_q[fp*{cin}+:{cin}]<=p4_d;fp<=fp+1\'b1;if(fp==3)fv<=1;end end end')
    prev='f_q';pv='fv'
    for hi,l in enumerate(net['head'],1):
        n=len(l['op']);w(f'wire [{n-1}:0] h{hi}_w;reg [{n-1}:0] h{hi}_q;reg h{hi}_v;')
        for j,(a,b,op) in enumerate(zip(l['a'],l['b'],l['op'])):w(f'assign h{hi}_w[{j}]={gate(op,f"{prev}[{a}]",f"{prev}[{b}]")};')
        w(f'always @(posedge clk_sys)begin h{hi}_q<=h{hi}_w;h{hi}_v<=rst?1\'b0:{pv};end')
        prev=f'h{hi}_q';pv=f'h{hi}_v'
    # Chunk partials and every level of their reduction are registered. This
    # prevents a long sum + argmax path as group size increases.
    chunks=math.ceil(gs/16);pw=5
    w(f'reg [{nc*chunks*pw-1}:0] sums_w,sums_q;reg sums_v;integer c,j,b;')
    w('always @* begin sums_w=0;')
    w(f'for(c=0;c<{nc};c=c+1)for(j=0;j<{chunks};j=j+1)for(b=0;b<16;b=b+1)')
    w(f'if(j*16+b<{gs})sums_w[(c*{chunks}+j)*5+:5]=sums_w[(c*{chunks}+j)*5+:5]+{{4\'b0,{prev}[c*{gs}+j*16+b]}};end')
    w(f'always @(posedge clk_sys)begin sums_q<=sums_w;sums_v<=rst?1\'b0:{pv};end')
    w(f'wire [{nc*cw-1}:0] counts_w;')
    for c in range(nc):
        terms=[]
        for j in range(chunks):
            name=f'sum_{c}_0_{j}';w(f'wire [{cw-1}:0] {name}=sums_q[{(c*chunks+j)*pw}+:5];');terms.append(name)
        depth=1
        while len(terms)>1:
            new=[]
            for j in range(0,len(terms),2):
                name=f'sum_{c}_{depth}_{j//2}';rhs=terms[j] if j+1==len(terms) else f'{terms[j]}+{terms[j+1]}'
                bits=min(cw,pw+depth)
                w(f'reg [{bits-1}:0] {name};always @(posedge clk_sys){name}<={rhs};');new.append(name)
            terms=new;depth+=1
        w(f'assign counts_w[{c*cw}+:{cw}]={terms[0]};')
    prior='sums_v'
    for level in range(1,depth):
        name=f'sum_valid_{level}';w(f'reg {name};always @(posedge clk_sys){name}<=rst?1\'b0:{prior};');prior=name
    terms=[]
    for c in range(nc):
        name=f'max_0_{c}';w(f'wire [{cw-1}:0] {name}=counts_w[{c*cw}+:{cw}];')
        label=f'label_0_{c}';w(f'wire [{lw-1}:0] {label}={lw}\'d{c};');terms.append((name,label))
    level=1
    while len(terms)>1:
        new=[]
        for j in range(0,len(terms),2):
            a,la=terms[j];name=f'max_{level}_{j//2}';label=f'label_{level}_{j//2}'
            if j+1<len(terms):
                b,lb=terms[j+1];sel=f'sel_{level}_{j//2}';w(f'wire {sel}=({b}>{a});')
                w(f'wire [{cw-1}:0] {name}={sel}?{b}:{a};wire [{lw-1}:0] {label}={sel}?{lb}:{la};')
            else:w(f'wire [{cw-1}:0] {name}={a};wire [{lw-1}:0] {label}={la};')
            new.append((name,label))
        terms=new;level+=1
    w(f'wire [{lw-1}:0] label_w={terms[0][1]};')
    w('always @(posedge clk_sys)begin if(rst)out_valid<=0;else begin if(out_valid&&out_ready)out_valid<=0;')
    w(f'if({prior})begin out_valid<=1;out_count<=counts_w;out_label<=label_w;end end end')
    w('endmodule')
    return '\n'.join(L)+'\n'

def main():
    ap=argparse.ArgumentParser();ap.add_argument('model');ap.add_argument('--out',default='reports/clgn/generated/clgn_core.v')
    args=ap.parse_args();p=Path(args.model);net=json.loads(p.read_text());out=Path(args.out);out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(generate(net), encoding='utf-8', newline='\n');meta=dict(model_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
        count_width=net['group_size'].bit_length(),label_width=(net['cfg']['classes']-1).bit_length(),
        note='Static per-layer banks reused over positions; one image in flight; elastic padded streams')
    out.with_suffix('.meta.json').write_text(json.dumps(meta,indent=2));print('RTL_GENERATED',out,meta)

if __name__=='__main__':main()
