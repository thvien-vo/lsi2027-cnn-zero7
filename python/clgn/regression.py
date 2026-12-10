"""Generate independent stage vectors, simulate stalls/reset, require mutation detection."""
from pathlib import Path
import argparse,json,os,subprocess,re,time,hashlib,shutil
import numpy as np
from .golden import infer
from .gen_rtl import generate

ROOT=Path(__file__).resolve().parents[2]
IV=os.environ.get('IVERILOG') or shutil.which('iverilog')
VVP=os.environ.get('VVP') or shutil.which('vvp')

def pack(rows,path):
    a=np.asarray(rows,dtype=np.uint8).reshape(len(rows),-1)
    with path.open('w') as f:
        for row in a:
            v=int.from_bytes(np.packbits(row,bitorder='little').tobytes(),'little')
            f.write(f'{v:0{(a.shape[1]+3)//4}x}\n')

def simulate(directory,core,out):
    env=os.environ.copy();env['PATH']=str(Path(IV).parent)+os.pathsep+env['PATH']
    sources=[ROOT/'rtl/clgn/pad1.v',ROOT/'rtl/clgn/window3x3.v',ROOT/'rtl/clgn/orpool2.v',core,directory/'tb.sv']
    p=subprocess.run([IV,'-g2012','-s','tb','-o',str(out)]+list(map(str,sources)),capture_output=True,text=True,env=env,cwd=directory,timeout=180)
    if p.returncode:raise RuntimeError(p.stdout+p.stderr)
    return subprocess.run([VVP,str(out)],capture_output=True,text=True,env=env,cwd=directory,timeout=180)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--model',default=str(ROOT/'models/clgn/b0_ep181/model.json'))
    ap.add_argument('--images',default=str(ROOT/'tb/fixtures/clgn/images.npz'));ap.add_argument('--out',default=str(ROOT/'reports/clgn/rtl'))
    ap.add_argument('--core',help='Verify an existing generated RTL version instead of regenerating it')
    ap.add_argument('--limit',type=int);ap.add_argument('--mutation',action='store_true');args=ap.parse_args();start=time.time()
    assert IV and VVP, 'Put iverilog/vvp on PATH or set IVERILOG and VVP'
    model=Path(args.model).resolve();net=json.loads(model.read_text());images=np.load(args.images)['images']
    if args.limit is not None:
        assert 0 < args.limit <= len(images)
        images=images[:args.limit]
    directory=Path(args.out).resolve();directory.mkdir(parents=True,exist_ok=True)
    labels,counts,stages=infer(images,net,True);n=len(images);nc=net['cfg']['classes'];cw=net['group_size'].bit_length();lw=(nc-1).bit_length()
    core=directory/'clgn_core.v';core.write_text(Path(args.core).read_text() if args.core else generate(net))
    with (directory/'images.hex').open('w') as f:
        for r,g,b in images.transpose(0,2,3,1).reshape(-1,3):f.write(f'{int(r)|(int(g)<<8)|(int(b)<<16):06x}\n')
    with (directory/'results.hex').open('w') as f:
        for lab,cnt in zip(labels,counts):
            v=int(lab)<<(nc*cw)
            for j,c in enumerate(cnt):v|=int(c)<<(j*cw)
            f.write(f'{v:0{(nc*cw+lw+3)//4}x}\n')
    declarations=[];checks=[];reset=[];finish=[];hold=[]
    for i,l in enumerate(net['convs'],1):
        pr=f'dut.p{i+1}_ready' if i<4 else 'dut.flatten_ready'
        for tag,valid,ready,data,bits in [
            (f'pad{i}',f'dut.pad{i}_v',f'dut.pad{i}_r',f'dut.pad{i}_d',l['cin']),
            (f'win{i}',f'dut.win{i}_v',f'dut.win{i}_r',f'dut.win{i}_d',9*l['cin']),
            (f'tree{i}',f'dut.t{i}_v',f'dut.t{i}_r',f'dut.t{i}_q',l['k']),
            (f'pool{i}',f'dut.p{i}_v',pr,f'dut.p{i}_d',l['k'])]:
            declarations.append(f'reg held_{tag};reg [{bits-1}:0] held_data_{tag};')
            reset.append(f'held_{tag}=0;')
            hold.append(f'if(held_{tag}&&(!{valid}||{data}!==held_data_{tag}))$fatal(1,"{tag} unstable under stall");held_{tag}={valid}&&!{ready};held_data_{tag}={data};')
    for key,v in stages.items():
        if key=='encoder':
            rows=v.transpose(0,2,3,1).reshape(-1,v.shape[1])
            valid='in_valid&&in_ready';data='dut.enc'
        elif key.startswith(('conv','pool')):
            rows=v.transpose(0,2,3,1).reshape(-1,v.shape[1]);i=int(key[-1])
            valid=f'dut.t{i}_v&&dut.t{i}_r' if key.startswith('conv') else f'dut.p{i}_v&&dut.'+(f'p{i+1}_ready' if i<4 else 'flatten_ready')
            data=f'dut.t{i}_q' if key.startswith('conv') else f'dut.p{i}_d'
        else:
            rows=v;i=int(key[-1]);valid=f'dut.h{i}_v';data=f'dut.h{i}_q'
        bits=rows.shape[1];num=len(rows);pack(rows,directory/(key+'.hex'))
        declarations.append(f'reg [{bits-1}:0] exp_{key}[0:{num-1}];integer n_{key}; initial $readmemh("{key}.hex",exp_{key});')
        checks.append(f'if({valid})begin if(n_{key}>={num})$fatal(1,"extra {key}"); if({data}!==exp_{key}[n_{key}])$fatal(1,"stage {key} index %0d",n_{key});n_{key}=n_{key}+1;end')
        reset.append(f'n_{key}=0;');finish.append(f'if(n_{key}!={num})$fatal(1,"missing {key} %0d",n_{key});')
    tb=f'''module tb;
reg clk=0;always #5 clk=~clk;
reg rst=1,in_valid=0,out_ready=0;reg [23:0] in_data=0;
wire in_ready,out_valid;wire [{lw-1}:0] out_label;wire [{nc*cw-1}:0] out_count;
clgn_core dut(clk,rst,in_valid,in_ready,in_data,out_valid,out_ready,out_label,out_count);
reg [23:0] pixels[0:{n*1024-1}];reg [{nc*cw+lw-1}:0] expected[0:{n-1}];
initial begin $readmemh("images.hex",pixels);$readmemh("results.hex",expected);end
{chr(10).join(declarations)}
integer got=0,cycle=0,last_cycle=0,first_cycle=0,mode,sent,i;reg checking=0,accepted=0;
integer input_seen=0;integer first_input[0:{n-1}];
reg [31:0] lfsr=32'h5a172027;reg held=0;reg [{nc*cw+lw-1}:0] held_data;
always @(posedge clk)begin
 if(rst)begin got=0;cycle=0;held=0;last_cycle=0;first_cycle=0;input_seen=0;{''.join(reset)}end
 else if(checking)begin
  cycle=cycle+1;
  if(in_valid&&in_ready)begin if(input_seen%1024==0)first_input[input_seen/1024]=cycle;input_seen=input_seen+1;end
  if(cycle>{n*9000+10000})$fatal(1,"timeout got=%0d sent=%0d",got,sent);
  if(held&&(!out_valid||{{out_label,out_count}}!==held_data))$fatal(1,"output changed under stall");
  held=out_valid&&!out_ready;held_data={{out_label,out_count}};
  {chr(10).join(hold)}
  {chr(10).join(checks)}
  if(out_valid&&out_ready)begin
   if(got>={n})$fatal(1,"extra result");
   if({{out_label,out_count}}!==expected[got])$fatal(1,"result %0d got=%h expected=%h",got,{{out_label,out_count}},expected[got]);
   if(got==0)first_cycle=cycle;
   $display("RESULT mode=%0d image=%0d cycle=%0d period=%0d first_input=%0d latency=%0d",mode,got,cycle,cycle-last_cycle,first_input[got],cycle-first_input[got]);
   last_cycle=cycle;got=got+1;
  end
 end
end
initial begin
 for(mode=0;mode<2;mode=mode+1)begin
  checking=0;rst=1;in_valid=0;out_ready=0;repeat(5)@(posedge clk);@(negedge clk);rst=0;
  // Abort an incomplete image; reset must discard its state in every stage.
  for(i=0;i<700;i=i+1)begin
   @(negedge clk);in_valid=1;in_data=pixels[i];
   @(posedge clk);while(!in_ready)@(posedge clk);
  end
  @(negedge clk);rst=1;in_valid=0;repeat(4)@(posedge clk);@(negedge clk);rst=0;
  // Also discard a complete result held under backpressure, then start clean.
  for(i=0;i<1024;i=i+1)begin
   @(negedge clk);in_valid=1;in_data=pixels[i];
   @(posedge clk);while(!in_ready)@(posedge clk);
  end
  @(negedge clk);in_valid=0;wait(out_valid===1'b1);@(negedge clk);held_data={{out_label,out_count}};
  repeat(10)begin @(posedge clk);if(!out_valid||{{out_label,out_count}}!==held_data)$fatal(1,"pending output unstable before reset");end
  @(negedge clk);rst=1;repeat(4)@(posedge clk);@(negedge clk);rst=0;checking=1;sent=0;accepted=1;
  while(got<{n})begin
   @(negedge clk);
   lfsr={{lfsr[30:0],lfsr[31]^lfsr[21]^lfsr[1]^lfsr[0]}};
   out_ready=(mode==0)||((cycle%997>400)&&(lfsr[2:0]!=0));
   if(!in_valid||accepted)begin
    in_valid=(sent<{n*1024})&&((mode==0)||(lfsr[5:3]!=0));
    if(sent<{n*1024})in_data=pixels[sent];
   end
   @(posedge clk);accepted=in_valid&&in_ready;if(accepted)sent=sent+1;
  end
  @(negedge clk);in_valid=0;out_ready=1;repeat(15)@(posedge clk);@(negedge clk);
  if(sent!={n*1024})$fatal(1,"input count %0d",sent);
  if(input_seen!={n*1024})$fatal(1,"monitor input count %0d",input_seen);
  {''.join(finish)}
  $display("CLGN_PASS mode=%0d images=%0d first=%0d last=%0d",mode,got,first_cycle,last_cycle);
 end
 $finish;
end
endmodule
'''
    (directory/'tb.sv').write_text(tb)
    p=simulate(directory,core,directory/'simulation.vvp');(directory/'simulation.log').write_text(p.stdout+p.stderr)
    if p.returncode:raise RuntimeError(p.stdout+p.stderr)
    mutation=None
    if args.mutation:
        text=core.read_text();text=re.sub(r'assign t1_w\[0\]=(.*);',r'assign t1_w[0]=~(\1);',text,count=1)
        mutated=directory/'mutated.v';mutated.write_text(text)
        q=simulate(directory,mutated,directory/'mutation.vvp');(directory/'mutation.log').write_text(q.stdout+q.stderr)
        assert q.returncode!=0 and 'stage conv1' in q.stdout,'mutation not detected'
        mutation=True
    result=dict(status='PASS',model_sha256=hashlib.sha256(model.read_bytes()).hexdigest(),images=n,modes=2,
                core_sha256=hashlib.sha256(core.read_bytes()).hexdigest(),
                checks=list(stages),direct_encoder_handshake_check=True,reset_mid_frame=True,aborted_frame_pixels=700,
                output_stall_stability=True,internal_stall_stability=True,reset_pending_output=True,mutation_detected=mutation,
                seconds=time.time()-start,cycle_results=[s for s in p.stdout.splitlines() if s.startswith(('RESULT','CLGN_PASS'))])
    (directory/'result.json').write_text(json.dumps(result,indent=2))
    print(json.dumps({k:v for k,v in result.items() if k!='cycle_results'}),flush=True)
    print('\n'.join(s for s in p.stdout.splitlines() if s.startswith('CLGN_PASS')),flush=True)

if __name__=='__main__':main()
