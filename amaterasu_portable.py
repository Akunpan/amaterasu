# -*- coding: utf-8 -*-
from __future__ import annotations
import os,sys,re,json,time,shutil,struct,tarfile,argparse,threading,subprocess,urllib.request
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path

ROOT_DIR=Path(__file__).resolve().parent;CORE_DIR=ROOT_DIR/"core";WORKSPACE_DIR=ROOT_DIR/"workspace"
SRC_DIR,OBJ_DIR,BIN_DIR,MODELS_DIR,HF_CACHE_DIR,USER_DATA_DIR=(WORKSPACE_DIR/x for x in("src","obj","bin","models","hf_cache","userdata"))
MANIFEST_FILE=WORKSPACE_DIR/"installed_by_amaterasu.json"
sys.dont_write_bytecode=True;os.environ.update({"HF_HOME":str(HF_CACHE_DIR),"HUGGINGFACE_HUB_CACHE":str(HF_CACHE_DIR/"hub"),"TORCH_HOME":str(WORKSPACE_DIR/"torch_cache"),"CUDA_CACHE_PATH":str(WORKSPACE_DIR/"cuda_cache"),"PIP_CACHE_DIR":str(WORKSPACE_DIR/"pip_cache"),"TRITON_CACHE_DIR":str(WORKSPACE_DIR/"triton_cache"),"XDG_CACHE_HOME":str(WORKSPACE_DIR/"xdg_cache"),"HF_HUB_DISABLE_SYMLINKS_WARNING":"1","PYTHONDONTWRITEBYTECODE":"1","PYTHONUTF8":"1"})
try:
 sys.stdout.reconfigure(encoding="utf-8",errors="replace");sys.stderr.reconfigure(encoding="utf-8",errors="replace")
except Exception:pass

def ensure_dirs():
 for d in(WORKSPACE_DIR,SRC_DIR,OBJ_DIR,BIN_DIR,MODELS_DIR,HF_CACHE_DIR,USER_DATA_DIR):d.mkdir(parents=True,exist_ok=True)

WINGET_PACKAGES=[("Kitware.CMake",None),("Ninja-build.Ninja",None),("Microsoft.VisualStudio.2022.BuildTools","--passive --wait --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended"),("Nvidia.CUDA",None)]

def cmd_setup(_args):
 ensure_dirs();newly=json.loads(MANIFEST_FILE.read_text(encoding="utf-8")).get("winget_installed_by_us",[])if MANIFEST_FILE.exists()else[]
 for pid,ov in WINGET_PACKAGES:
  if pid.lower()in subprocess.run(["winget","list","--id",pid,"-e"],capture_output=True,text=True,errors="replace").stdout.lower():continue
  subprocess.run(["winget","install","--id",pid,"-e","--accept-package-agreements","--accept-source-agreements"]+(["--override",ov]if ov else[]),check=False)
  if pid not in newly:newly.append(pid)
 MANIFEST_FILE.write_text(json.dumps({"winget_installed_by_us":newly},indent=2,ensure_ascii=False),encoding="utf-8")
 subprocess.run([sys.executable,"-m","pip","install","-U","safetensors","huggingface_hub"],check=False)

def find_vcvars64()->str|None:
 vw=Path(os.environ.get("ProgramFiles(x86)",r"C:\Program Files (x86)"))/"Microsoft Visual Studio"/"Installer"/"vswhere.exe"
 if vw.exists():
  b=subprocess.run([str(vw),"-latest","-products","*","-requires","Microsoft.VisualStudio.Component.VC.Tools.x86.x64","-property","installationPath"],capture_output=True,text=True).stdout.strip()
  if b and(Path(b)/"VC"/"Auxiliary"/"Build"/"vcvars64.bat").exists():return str(Path(b)/"VC"/"Auxiliary"/"Build"/"vcvars64.bat")
 for ed in("BuildTools","Community","Professional","Enterprise"):
  c=Path(r"C:\Program Files (x86)\Microsoft Visual Studio\2022")/ed/"VC"/"Auxiliary"/"Build"/"vcvars64.bat"
  if c.exists():return str(c)
 return None

def find_nvcc()->str:
 w=shutil.which("nvcc")
 if w and(Path(w).resolve().parent.parent/"include"/"cuda_runtime.h").exists():return str(Path(w).resolve())
 cp=os.environ.get("CUDA_PATH","")
 if cp and(Path(cp)/"bin"/"nvcc.exe").exists():return str(Path(cp)/"bin"/"nvcc.exe")
 ns=sorted(Path(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA").glob("v*/bin/nvcc.exe"),reverse=True)
 if ns:return str(ns[0])
 raise FileNotFoundError("nvcc.exe が見つかりません。")

def find_ninja()->str:
 if shutil.which("ninja"):return"ninja"
 ns=sorted(Path(os.environ.get("LOCALAPPDATA",""),"Microsoft","WinGet","Packages").glob("Ninja-build.Ninja*/ninja.exe"),reverse=True)
 if ns:return str(ns[0])
 raise FileNotFoundError("ninja.exe が見つかりません。")

def cmd_build(args):
 ensure_dirs()
 try:subprocess.run(["taskkill","/IM","amaterasu.exe","/F"],capture_output=True,timeout=2)
 except Exception:pass
 if not CORE_DIR.exists():sys.exit(f"❌ core/ が見つかりません: {CORE_DIR}")
 if getattr(args,"clean",False)and OBJ_DIR.exists():shutil.rmtree(OBJ_DIR,ignore_errors=True)
 OBJ_DIR.mkdir(parents=True,exist_ok=True)
 vc,nv,nj=find_vcvars64(),find_nvcc(),find_ninja()
 if not vc:sys.exit("❌ vcvars64.bat が見つかりません。")
 cuda_root=Path(nv).resolve().parent.parent;cuda_inc=cuda_root/"include";cuda_lib=cuda_root/"lib"/"x64"
 exe,dll=BIN_DIR/"amaterasu.exe",BIN_DIR/"amaterasu.dll";exe_only=bool(getattr(args,"exe_only",False))
 def nesc(p):return str(p).replace("\\","/").replace(":","$:")
 core_hdrs=[CORE_DIR/"common.cuh",CORE_DIR/"kernels_gemm.h"]
 eng_hdrs=core_hdrs+[CORE_DIR/"engine.h",CORE_DIR/"loop_entropy_guard.hpp"]
 cu_units=[
  ("kernels_t175",CORE_DIR/"kernels_t175.cu",core_hdrs),
  ("kernels_i4_f8",CORE_DIR/"kernels_i4_f8.cu",core_hdrs),
  ("kernels_i3",CORE_DIR/"kernels_i3.cu",core_hdrs),
  ("kernels_t2",CORE_DIR/"kernels_t2.cu",core_hdrs),
  ("bench_quant",CORE_DIR/"bench_quant.cu",eng_hdrs),
  ("engine_bb",CORE_DIR/"engine_bb.cu",eng_hdrs+[CORE_DIR/"kernels_attn_dn.cuh",CORE_DIR/"kernels_loop.cuh"]),
  ("engine_spec",CORE_DIR/"engine_spec.cu",eng_hdrs+[CORE_DIR/"kernels_spec.cuh"]),
  ("kernels_lora",CORE_DIR/"kernels_lora.cu",core_hdrs),
 ]
 cpp_units=[
  ("engine_io",CORE_DIR/"engine_io.cpp",eng_hdrs),
  ("bench",CORE_DIR/"bench.cpp",eng_hdrs),
  ("main_cli",CORE_DIR/"main_cli.cpp",eng_hdrs),
  ("dll_api",CORE_DIR/"dll_api.cpp",eng_hdrs),
 ]
 ninja_lines=[
  f'nvcc = {nv}',
  f'nj_core = {str(CORE_DIR)}',
  f'cuda_inc = {str(cuda_inc)}',
  f'cuda_lib = {str(cuda_lib)}',
  'rule nvcc_obj',
  '  command = "$nvcc" -O3 -arch=sm_89 -std=c++20 -Xptxas=-v -Xcompiler="/O2 /Oi /utf-8 /MT" -I"$nj_core" -c "$in" -o "$out"',
  '  description = NVCC $out',
  'rule cl_obj',
  '  command = cl /nologo /O2 /Oi /utf-8 /MT /std:c++20 /EHsc /I"$nj_core" /I"$cuda_inc" /c "$in" /Fo"$out"',
  '  description = CL $out',
  'rule link_bin',
  '  command = link /nologo /OUT:"$out" $flags $in /LIBPATH:"$cuda_lib" cudart_static.lib ws2_32.lib advapi32.lib',
  '  description = LINK $out',
 ]
 shared_objs=[]
 for nm,src,deps in cu_units:
  obj=OBJ_DIR/f"{nm}.obj";shared_objs.append(nesc(obj))
  ninja_lines.append(f"build {nesc(obj)}: nvcc_obj {nesc(src)} | {' '.join(nesc(d)for d in deps)}")
 obj_map={}
 for nm,src,deps in cpp_units:
  obj=OBJ_DIR/f"{nm}.obj";obj_map[nm]=nesc(obj)
  if nm not in("main_cli","dll_api"):shared_objs.append(nesc(obj))
  ninja_lines.append(f"build {nesc(obj)}: cl_obj {nesc(src)} | {' '.join(nesc(d)for d in deps)}")
 exe_objs=" ".join(shared_objs+[obj_map["main_cli"]])
 dll_objs=" ".join(shared_objs+[obj_map["dll_api"]])
 ninja_lines.append(f"build {nesc(exe)}: link_bin {exe_objs}\n  flags =")
 targets=[nesc(exe)]
 if not exe_only:
  imp=str(OBJ_DIR/"amaterasu_dll.lib").replace("\\","/")
  ninja_lines.append(f'build {nesc(dll)}: link_bin {dll_objs} | {nesc(exe)}\n  flags = /DLL /IMPLIB:"{imp}"')
  targets.append(nesc(dll))
 ninja_lines.append(f"default {' '.join(targets)}")
 nf=OBJ_DIR/"build.ninja";nf.write_text("\n".join(ninja_lines)+"\n",encoding="utf-8")
 bat=OBJ_DIR/"run_ninja.bat"
 bat.write_text(f'@echo off\ncall "{vc}" >nul\n"{nj}" -f "{nf}"\n',encoding="utf-8")
 t0=time.perf_counter()
 print(f"🔨 v6.0 並列分割ビルド開始 ({'exe-only' if exe_only else 'exe + dll'} | Ninja)...")
 rc=subprocess.run(["cmd.exe","/c",str(bat)]).returncode
 dt=time.perf_counter()-t0
 if rc!=0:sys.exit("❌ ビルド失敗")
 print(f"\n✅ v6.0 並列ビルド大成功！ ({dt:.1f}s) -> {exe}")

def align_up(v:int,a:int=128)->int:return(v+a-1)&~(a-1)

def make_rht1024_matrix(device):
 import torch;H=torch.tensor([[1.,1.],[1.,-1.]],device=device,dtype=torch.float32)
 for _ in range(9):H=torch.kron(H,torch.tensor([[1.,1.],[1.,-1.]],device=device,dtype=torch.float32))
 return H*(1024.**-.5)

def apply_rht1024_to_weight(wf,H1024):
 import torch;N,K=wf.shape;ks=torch.arange(K,device=wf.device,dtype=torch.int64);h=(ks*0x9E3779B1)&0xFFFFFFFF;h=h^(h>>16)
 return((wf*torch.where((h&1)==1,-1.,1.).to(torch.float32).unsqueeze(0)).view(N,K//1024,1024)@H1024).view(N,K)

def _fp8_quant(t,min_sc:float=1e-6):
 import torch;wf=t.to(torch.float32);am=wf.abs().amax(dim=-1,keepdim=True);sc=torch.where(am>0,(am/448.).clamp(min=min_sc),torch.ones_like(am)).to(torch.float16)
 wq=torch.where(am>0,(wf/sc.to(torch.float32)).clamp(-448.,448.),torch.zeros_like(wf)).to(torch.float8_e4m3fn)
 return wq.contiguous().view(torch.uint8).cpu().numpy().tobytes(),sc.squeeze(-1).contiguous().cpu().numpy().tobytes()

def _make_wa(out_f,p_off:int):
 cur=[p_off]
 def wa(b:bytes):
  if not b:return 0,0
  pad=align_up(cur[0],128)-cur[0]
  if pad:out_f.write(b"\x00"*pad);cur[0]+=pad
  off=cur[0]-p_off;out_f.write(b);cur[0]+=len(b);return off,len(b)
 return wa,cur

def _bpe_bd()->dict[str,int]:
 bs=list(range(33,127))+list(range(161,173))+list(range(174,256));cs=bs[:];n=0
 for b in range(256):
  if b not in bs:bs.append(b);cs.append(256+n);n+=1
 return{chr(c):b for b,c in zip(bs,cs)}

def _prepend_sys(msgs:list[dict],txt:str)->None:
 if msgs and msgs[0].get("role")=="system":msgs[0]["content"]=str(msgs[0].get("content",""))+txt
 else:msgs.insert(0,{"role":"system","content":txt.strip()})

def quant_tensor(t,low:str,fp8_k:tuple,fp16_k:tuple,H1024,dev:str):
 import torch;sh=list(t.shape)
 if"a_log"in low:return 3,sh,t.to(torch.float32).contiguous().cpu().numpy().tobytes(),b""
 if len(sh)!=2 or any(x in low for x in fp16_k)or(sh[1]%128!=0):return 0,sh,t.to(torch.float16).contiguous().cpu().numpy().tobytes(),b""
 if any(x in low for x in fp8_k)or(sh[1]%1024!=0):return(1,sh,*_fp8_quant(t))
 N,K=sh;shf=torch.arange(0,32,8,device=dev,dtype=torch.int32)
 p_parts,s_parts=[],[]
 for r0 in range(0,N,16384):
  tr=t[r0:r0+16384].to(dev,torch.float32);nr=tr.shape[0]
  wg=apply_rht1024_to_weight(tr,H1024).view(nr,K//64,64);am=wg.abs().amax(dim=-1,keepdim=True).clamp(min=1e-6);del tr
  be=torch.full((nr,K//64,1),float("inf"),device=dev,dtype=torch.float32);bs=am/7.
  for r in(1.,.96,.92,.88,.84,.80,.76):cs=(am*r)/7.;err=((wg-torch.round(wg/cs).clamp(-8,7)*cs)**2).sum(dim=-1,keepdim=True);b=err<be;be,bs=torch.where(b,err,be),torch.where(b,cs,bs)
  sc16=bs.to(torch.float16);q=(torch.round(wg/sc16.to(torch.float32)).clamp(-8,7).to(torch.int32)+8).view(nr,K//8,8);del wg,am,be,bs,err,b
  pu32=(torch.sum(q[...,0::2]<<shf,dim=-1,dtype=torch.int32)|torch.sum(q[...,1::2]<<(shf+4),dim=-1,dtype=torch.int32)).to(torch.uint32).contiguous()
  p_parts.append(pu32.cpu().numpy());s_parts.append(sc16.squeeze(-1).contiguous().cpu().numpy());del q,pu32,sc16
 import numpy as np
 return 4,sh,np.concatenate(p_parts,axis=0).tobytes(),np.concatenate(s_parts,axis=0).tobytes()

def quant_tensor_i3(t,H1024,dev:str):
 import torch;sh=list(t.shape);N,K=sh;shf=torch.arange(0,32,8,device=dev,dtype=torch.int32)
 p_parts,s_parts=[],[]
 for r0 in range(0,N,16384):
  tr=t[r0:r0+16384].to(dev,torch.float32);nr=tr.shape[0]
  wg=apply_rht1024_to_weight(tr,H1024).view(nr,K//64,64);am=wg.abs().amax(dim=-1,keepdim=True).clamp(min=1e-6);del tr
  be=torch.full((nr,K//64,1),float("inf"),device=dev,dtype=torch.float32);bs=am/3.5
  for r in(1.,.94,.88,.82,.76,.70,.64):cs=(am*r)/3.5;err=((wg-torch.round(wg/cs).clamp(-4,3)*cs)**2).sum(dim=-1,keepdim=True);b=err<be;be,bs=torch.where(b,err,be),torch.where(b,cs,bs)
  sc16=bs.to(torch.float16);q=(torch.round(wg/sc16.to(torch.float32)).clamp(-4,3).to(torch.int32)+4).view(nr,K//64,4,16);del wg,am,be,bs,err,b
  e0,o0,e1,o1=q[...,0:8:2],q[...,1:8:2],q[...,8:16:2],q[...,9:16:2]
  lo_b=(e0&3)|((o0&3)<<2)|((e1&3)<<4)|((o1&3)<<6)
  lo_u32=torch.sum(lo_b<<shf,dim=-1,dtype=torch.int32).view(nr,(K//64)*4)
  hi_b=torch.sum(((e0>>2)|((o0>>2)<<1)|((e1>>2)<<2)|((o1>>2)<<3))<<shf,dim=-1,dtype=torch.int32)
  hi_u32=(hi_b[...,0::2]|(hi_b[...,1::2]<<4)).view(nr,(K//64)*2)
  p_parts.append(torch.cat([lo_u32,hi_u32],dim=-1).to(torch.uint32).contiguous().cpu().numpy())
  s_parts.append(sc16.squeeze(-1).contiguous().cpu().numpy());del q,e0,o0,e1,o1,lo_b,lo_u32,hi_b,hi_u32,sc16
 import numpy as np
 return 8,sh,np.concatenate(p_parts,axis=0).tobytes(),np.concatenate(s_parts,axis=0).tobytes()

def _open_sf(args,norm=False,allow_patterns=None):
 import torch;from safetensors import safe_open;from huggingface_hub import snapshot_download
 kw={"allow_patterns":allow_patterns}if allow_patterns else{}
 md=Path(args.model_dir)if args.model_dir else Path(snapshot_download(repo_id=args.repo,cache_dir=str(HF_CACHE_DIR/"hub"),**kw))
 dev="cuda"if torch.cuda.is_available()else"cpu";nsf={}
 for sf in sorted(md.glob("*.safetensors")):
  with safe_open(str(sf),framework="pt",device="cpu")as f:
   for k in f.keys():
    if norm:
     if any(s in k for s in("visual.","vision_tower")):continue
     nk=k.replace("model.language_model.","model.");nk=nk[15:]if nk.startswith("language_model.")else nk
    else:nk=k
    nsf[nk]=(sf,k)
 def lt(nk):
  sf,ok=nsf[nk]
  with safe_open(str(sf),framework="pt",device=dev)as f:return f.get_tensor(ok)
 return md,dev,nsf,lt

def _pack_tensors(out_f,p_off,jobs,lt,fp8k,fp16k,dev,sids=None,step=35,int3_set=None,extra_vecs=None,gptq_dir=None):
 import torch,numpy as np;out_f.seek(p_off);wa,cur=_make_wa(out_f,p_off);recs,H1024=[],make_rht1024_matrix(dev);gcache=[None,None]
 with torch.no_grad():
  for i,(nm,kd,keys)in enumerate(jobs,1):
   if kd=="subids":dt,sh,db,sb=5,[len(sids)],np.array(sids,dtype=np.int32).tobytes(),b""
   elif kd=="i32_vec":vec=extra_vecs[keys[0]];dt,sh,db,sb=5,[len(vec)],np.array(vec,dtype=np.int32).tobytes(),b""
   elif kd in("hot_lmhead","cold_lmhead"):
    vec=extra_vecs[keys[1]];t_full=lt(keys[0]);t=t_full.index_select(0,torch.tensor(vec,device=t_full.device,dtype=torch.long)).contiguous();del t_full
    cq=extra_vecs.get("cold_quant","int4")if isinstance(extra_vecs,dict)else"int4"
    dt,sh,db,sb=(quant_tensor_i3(t,H1024,dev)if cq=="int3"else quant_tensor(t,"lm_head.cold.weight",(),(),H1024,dev))if kd=="cold_lmhead"else quant_tensor(t,nm.lower(),fp8k,fp16k,H1024,dev);del t
   else:
    t=torch.cat([lt(k)for k in keys],dim=0)if kd=="concat"else(lt(keys[0]).index_select(0,torch.tensor(sids,device=dev,dtype=torch.long))if kd=="subhead"else lt(keys[0]))
    low=nm.lower();t=t.squeeze(1).contiguous()if("conv1d.weight"in low and t.ndim==3 and t.shape[1]==1)else t
    if int3_set and nm in int3_set:
     used_g=False
     if gptq_dir is not None and nm.startswith("model.layers."):
      l_id=int(nm.split(".")[2])
      if gcache[0]!=l_id:
       gp_f=Path(gptq_dir)/f"layer_{l_id:02d}.pt"
       gcache[0],gcache[1]=l_id,(torch.load(gp_f,map_location="cpu",weights_only=False)if gp_f.exists()else{})
      if nm in gcache[1]:
       db,_,sb=gcache[1][nm];dt,sh,used_g=8,list(t.shape),True
     if not used_g:dt,sh,db,sb=quant_tensor_i3(t,H1024,dev)
    else:dt,sh,db,sb=quant_tensor(t,low,fp8k,fp16k,H1024,dev)
    del t
   do,dl=wa(db);so,sl=wa(sb);recs.append((nm.encode("utf-8")[:95],dt,len(sh),(sh+[1,1,1,1])[:4],do,dl,so,sl,0,0))
   if i%step==0 or i==len(jobs):print(f"  [{i}/{len(jobs)}] {nm} -> {cur[0]/(1024**3):.2f} GB")
 return recs,cur[0]-p_off

def _write_recs(f,recs):
 for r in recs:f.write(struct.pack("<96sII4Q6Q",r[0].ljust(96,b"\x00"),r[1],r[2],*r[3],*r[4:]))

def _load_lora_meta(ld:Path,default_r:int=32,weight_suffix:bool=False):
 from safetensors import safe_open
 acfg=json.loads((ld/"adapter_config.json").read_text(encoding="utf-8"))
 r_def=float(acfg.get("r",default_r));a_def=float(acfg.get("lora_alpha",r_def));rsl=bool(acfg.get("use_rslora",False))
 rpat,apat=acfg.get("rank_pattern",{})or{},acfg.get("alpha_pattern",{})or{}
 pairs={}
 for sf in sorted(ld.glob("*.safetensors")):
  with safe_open(str(sf),framework="pt",device="cpu")as f:
   for k in f.keys():
    if".lora_A."in k or".lora_B."in k:
     ab="A"if".lora_A."in k else"B";b=k.split(f".lora_{ab}.")[0]
     if b.startswith("base_model.model."):b=b[17:]
     b=b.replace("model.language_model.","model.")
     if b.startswith("language_model."):b=b[15:]
     pairs.setdefault(b+(".weight"if weight_suffix else""),{})[ab]=(sf,k)
 def gpat(pat,nk,dv):
  b=nk[:-7]if nk.endswith(".weight")else nk
  return next((float(pv)for pk,pv in pat.items()if b==pk or b.endswith("."+pk)),dv)
 return pairs,r_def,a_def,rsl,rpat,apat,gpat

def _attach_lora_merger(lt,lora_spec:str|None,lora_scale:float,dev:str):
 if not lora_spec:return lt,0
 import torch;from safetensors import safe_open;from huggingface_hub import snapshot_download
 ld=Path(lora_spec)if Path(lora_spec).exists()else Path(snapshot_download(repo_id=lora_spec,cache_dir=str(HF_CACHE_DIR/"hub")))
 lmap,r_def,a_def,rsl,rpat,apat,gpat=_load_lora_meta(ld,32,True)
 def lt_merged(nk):
  t=lt(nk);pr=lmap.get(nk)
  if not pr or"A"not in pr or"B"not in pr:return t
  with safe_open(str(pr["A"][0]),framework="pt",device=dev)as fA:A=fA.get_tensor(pr["A"][1]).to(torch.float32)
  with safe_open(str(pr["B"][0]),framework="pt",device=dev)as fB:B=fB.get_tensor(pr["B"][1]).to(torch.float32)
  rv,av=gpat(rpat,nk,r_def),gpat(apat,nk,a_def)
  out=(t.to(torch.float32)+lora_scale*(av/(rv**0.5 if rsl else rv))*(B@A)).to(t.dtype);del A,B,t;return out
 print(f"[LoRA] Loaded {len(lmap)} adapter pairs from {lora_spec} (r={r_def:g}, alpha={a_def:g}, scale={lora_scale:g})")
 return lt_merged,len(lmap)

def cmd_convert(args):
 ensure_dirs();md,dev,nsf,lt=_open_sf(args,True);lt,n_lora=_attach_lora_merger(lt,getattr(args,"lora",None),float(getattr(args,"lora_scale",1.0)),dev)
 suf=(""if args.profile=="safe"else f"-{args.profile}")+("-lora"if n_lora else"")
 out_ama=Path(args.out)if args.out else(MODELS_DIR/f"{args.repo.split('/')[-1].lower()}{suf}.ama")
 rcfg=json.loads((md/"config.json").read_text(encoding="utf-8"));cfg={**rcfg,**rcfg.get("text_config",{})}
 vs=cfg.get("vocab_size",248320);eos=cfg.get("eos_token_id",248044);eos=eos[0]if isinstance(eos,list)else eos;id_to_b=[b""]*vs
 if(md/"tokenizer.json").exists():
  tj=json.loads((md/"tokenizer.json").read_text(encoding="utf-8"));bd=_bpe_bd()
  for ks,tid in tj.get("model",{}).get("vocab",{}).items():
   if 0<=tid<vs:id_to_b[tid]=bytes([bd[c]for c in ks])if all(c in bd for c in ks)else ks.encode("utf-8")
  for ad in tj.get("added_tokens",[]):
   tid=ad.get("id",-1)
   if 0<=tid<vs:id_to_b[tid]=ad.get("content","").encode("utf-8")
 vblob=b"".join(struct.pack("<H",len(b))+b for b in id_to_b);nl=cfg.get("num_hidden_layers",64);jobs,cons=[],set()
 for l in range(nl):
  p=f"model.layers.{l}"
  for k3,tg in(((f"{p}.self_attn.q_proj.weight",f"{p}.self_attn.k_proj.weight",f"{p}.self_attn.v_proj.weight"),f"{p}.self_attn.qkv_proj.weight"),((f"{p}.linear_attn.in_proj_qkv.weight",f"{p}.linear_attn.in_proj_z.weight"),f"{p}.linear_attn.in_proj_qkvz.weight"),((f"{p}.linear_attn.in_proj_a.weight",f"{p}.linear_attn.in_proj_b.weight"),f"{p}.linear_attn.in_proj_ab.weight")):
   if k3[0]in nsf:cons.update(k3);jobs.append((tg,"concat",k3))
 jobs.extend((nk,"single",(nk,))for nk in nsf if nk not in cons and not nk.startswith("mtp."))
 edge_fp8=tuple(f"model.layers.{li}.{suf}"for li in(0,1,nl-2,nl-1)for suf in("linear_attn.in_proj_qkvz","linear_attn.out_proj","self_attn.o_proj"))
 v2_fp8=tuple(f"model.layers.{li}.{suf}"for li in sorted({0,1,2,29,30,57,58,nl-4,nl-3,nl-2,nl-1})if 0<=li<nl for suf in("linear_attn.in_proj_qkvz","linear_attn.out_proj"))
 fp8k=("qkv_proj","o_proj","in_proj_qkvz","out_proj","lm_head","embed_tokens")if args.profile=="safe"else(("qkv_proj","o_proj","in_proj_qkvz","out_proj","down_proj","lm_head","embed_tokens")if args.profile=="ultra"else((("qkv_proj","lm_head","embed_tokens")+edge_fp8)if args.profile=="hybrid"else((("qkv_proj","o_proj","lm_head","embed_tokens")+v2_fp8)if args.profile=="hybrid-v2"else("qkv_proj","lm_head","embed_tokens"))))
 lm_extra=None
 if getattr(args,"lmhead_split",None):
  sp=json.loads(Path(args.lmhead_split).read_text(encoding="utf-8"));hk=int(sp["hot_k"]);perm=sp["perm"];inv=sp["inv"]
  cq=str(getattr(args,"lmhead_cold_quant","int4")or"int4").lower()
  assert len(perm)==vs and hk%128==0 and (vs-hk)%128==0,f"Invalid lmhead split for V={vs}: hot_k={hk}"
  jobs=[j for j in jobs if j[0]!="lm_head.weight"]+[("lm_head.hot.weight","hot_lmhead",("lm_head.weight","hot")),("lm_head.cold.weight","cold_lmhead",("lm_head.weight","cold")),("lm_head.perm","i32_vec",("perm",)),("lm_head.inv","i32_vec",("inv",))]
  lm_extra={"hot":perm[:hk],"cold":perm[hk:],"perm":perm,"inv":inv,"cold_quant":cq};fp8k=fp8k+("lm_head.hot",)
  print(f"⚡ [LMHEAD-ASYM] Hot={hk} FP8 + Cold={vs-hk} RHT-{cq.upper()} ({args.lmhead_split})")
 fp16k=("norm","bias","conv1d","in_proj_ab");hfmt="<8sIIIIIIIIIIQQQQQIIIIIff"
 v_off=align_up(struct.calcsize(hfmt)+len(jobs)*184,4096);p_off=align_up(v_off+len(vblob),4096)
 int3_set=set()
 if getattr(args,"int3_map",None)and int(getattr(args,"int3_k",0))>0:
  sdata=json.loads(Path(args.int3_map).read_text(encoding="utf-8"))
  smats=sorted(sdata["single_matrices"],key=lambda x:x["kl"])[:int(args.int3_k)]
  for m in smats:
   l_idx=int(m["layer"])
   if m["part"]=="gate_up":int3_set.update((f"model.layers.{l_idx}.mlp.gate_proj.weight",f"model.layers.{l_idx}.mlp.up_proj.weight"))
   else:int3_set.add(f"model.layers.{l_idx}.mlp.down_proj.weight")
  print(f"📉 [INT3] Selected {len(smats)}/128 MLP matrix groups ({len(int3_set)} tensors) from {args.int3_map}")
 gptq_dir=getattr(args,"i3_gptq_cache",None)
 if gptq_dir:
  gm_p=Path(gptq_dir)/"meta.json"
  if not gm_p.exists():sys.exit(f"❌ [GPTQ-CACHE] Missing meta.json in {gptq_dir}; regenerate with scripts/build_i3_gptq.py to guarantee LoRA parity")
  gm=json.loads(gm_p.read_text(encoding="utf-8"))
  arg_lora=getattr(args,"lora",None);arg_lora=None if not arg_lora or str(arg_lora).strip().lower()in("","none","null")else str(arg_lora).strip()
  gm_lora=gm.get("lora")or None;arg_sc=float(getattr(args,"lora_scale",1.0))if arg_lora else 1.0;gm_sc=float(gm.get("lora_scale",1.0))if gm_lora else 1.0
  if gm_lora!=arg_lora or abs(gm_sc-arg_sc)>1e-6:sys.exit(f"❌ [GPTQ-CACHE MISMATCH] cache lora={gm_lora!r} (scale={gm_sc}) != convert --lora={arg_lora!r} (scale={arg_sc})")
  print(f"🔒 [GPTQ-CACHE] Verified meta.json parity (lora={gm_lora!r}, scale={gm_sc})")
 print(f"⚙️ v6.0 変換開始 [profile={args.profile}] (Jobs={len(jobs)}) -> {out_ama}")
 with open(out_ama,"wb")as out_f:
  out_f.seek(v_off);out_f.write(vblob);recs,tp=_pack_tensors(out_f,p_off,jobs,lt,fp8k,fp16k,dev,None,35,int3_set or None,lm_extra,gptq_dir)
  am,ltp,fi=0,cfg.get("layer_types",[]),cfg.get("full_attention_interval",4)
  for li in range(min(64,nl)):
   if(ltp[li]=="full_attention")if li<len(ltp)else((li+1)%fi==0):am|=(1<<li)
  hd=cfg.get("head_dim",256);rp=cfg.get("rope_parameters",{})or{};out_f.seek(0)
  out_f.write(struct.pack(hfmt,b"AMA4090\x00",5,cfg.get("hidden_size",5120),cfg.get("intermediate_size",17408),nl,cfg.get("num_attention_heads",24),cfg.get("num_key_value_heads",4),hd,vs,int(eos),len(recs),am,v_off,len(vblob),p_off,tp,int(cfg.get("linear_num_key_heads",16)),int(cfg.get("linear_num_value_heads",48)),int(cfg.get("linear_key_head_dim",128)),int(cfg.get("linear_value_head_dim",128)),int(round(hd*float(rp.get("partial_rotary_factor",cfg.get("partial_rotary_factor",0.25))))),float(rp.get("rope_theta",cfg.get("rope_theta",10000000.0))),float(cfg.get("rms_norm_eps",1e-6))))
  _write_recs(out_f,recs)
 print(f"✅ v6.0 単一 .ama 生成完了: {out_ama} ({tp/(1024**3):.2f} GB)")

def cmd_convert_eagle4(args):
 ensure_dirs();import torch;md,dev,nsf,lt=_open_sf(args,False)
 out_e4=Path(args.out)if args.out else(MODELS_DIR/f"{args.repo.split('/')[-1].lower()}.amae4")
 cfg=json.loads((md/"config.json").read_text(encoding="utf-8"));ec=cfg.get("eagle_config",{})or{};ehc=cfg.get("efficient_lm_head_config",{})or{}
 aux=ec.get("eagle_aux_hidden_state_layer_ids",[3,31,59]);nl=cfg.get("num_hidden_layers",1)
 if"norm.weight"in nsf:
  nw=lt("norm.weight").float();print(f"  [CHECK] EAGLE-4 norm.weight mean={nw.mean().item():.3f} (expect ~1.0 for LlamaRMSNorm)");del nw
 jobs,cons=[],set()
 for l in range(nl):
  p=f"layers.{l}.self_attn";qs=(f"{p}.q_proj.weight",f"{p}.k_proj.weight",f"{p}.v_proj.weight")
  if all(k in nsf for k in qs):cons.update(qs);jobs.append((f"{p}.qkv_proj.weight","concat",qs))
 for nk in sorted(nsf):
  if nk in cons or nk=="embed_tokens.weight":continue
  jobs.append((nk,"single",(nk,)))
 fp8k=("lm_head.weight","efficient_lm_head.weight")
 fp16k=("norm","bias","alf_","res_gate","lora_","ub_","co_","ready_","efficient_lm_head_down_proj")
 hfmt="<8s19IQQff";p_off=align_up(struct.calcsize(hfmt)+len(jobs)*184,4096)
 print(f"🦅 EAGLE-4 プラグイン変換 (.amae4) [layers={nl} SWA={cfg.get('sliding_window',4096)} aux={aux} rank={ehc.get('rank',128)}] -> {out_e4}")
 with open(out_e4,"wb")as out_f:
  recs,tp=_pack_tensors(out_f,p_off,jobs,lt,fp8k,fp16k,dev,None,5)
  rp=cfg.get("rope_parameters",{})or{};out_f.seek(0)
  out_f.write(struct.pack(hfmt,b"AMAE400\x00",1,cfg.get("hidden_size",5120),cfg.get("intermediate_size",16384),nl,cfg.get("num_attention_heads",40),cfg.get("num_key_value_heads",40),cfg.get("head_dim",128),cfg.get("vocab_size",248320),int(cfg.get("sliding_window",4096)),int(ehc.get("rank",128)),int(ehc.get("num_candidates",128)),len(aux),*(list(aux)+[0]*4)[:4],int(bool(cfg.get("fc_norm",True))),int(bool(cfg.get("norm_output",True))),len(recs),p_off,tp,float(rp.get("rope_theta",cfg.get("rope_theta",10000000.0))),float(cfg.get("rms_norm_eps",1e-6))))
  _write_recs(out_f,recs)
 print(f"✅ EAGLE-4 プラグイン (.amae4) 生成完了: {out_e4} ({tp/(1024**3):.2f} GB)")

def cmd_convert_dflash(args):
 ensure_dirs();md,dev,nsf,lt=_open_sf(args,False,["config.json","model.safetensors","*.json"])
 out_df=Path(args.out)if args.out else(MODELS_DIR/f"{args.repo.split('/')[-1].lower()}.amadf")
 cfg=json.loads((md/"config.json").read_text(encoding="utf-8"));dc=cfg.get("dflash_config",{})or{}
 aux=list(dc.get("target_layer_ids",cfg.get("aux_hidden_state_layer_ids",[1,16,31,46,61])))
 nl=int(cfg.get("num_hidden_layers",5));bs=int(args.block_size)if getattr(args,"block_size",None)else int(dc.get("block_size",cfg.get("block_size",16)));mk_id=int(dc.get("mask_token_id",cfg.get("mask_token_id",248070)))
 swa=int(cfg["sliding_window"])if(cfg.get("use_sliding_window",False)and cfg.get("sliding_window"))else 0
 is_cs=1 if cfg.get("is_causal",False)else 0;ck=int(dc.get("conv_kernel_size",0));cg=int(dc.get("conv_group_size",0));sr=int(dc.get("selector_rank",0));sk=int(dc.get("selector_top_k",0))
 is_dspine="selected_prefix_bridge.codebook"in nsf
 if"norm.weight"in nsf:
  nw=lt("norm.weight").float();print(f"  [CHECK] DFlash norm.weight mean={nw.mean().item():.3f} (expect ~1.0 for P1=false)");del nw
 jobs,cons=[],set()
 for l in range(nl):
  p=f"layers.{l}.self_attn";qs=(f"{p}.q_proj.weight",f"{p}.k_proj.weight",f"{p}.v_proj.weight")
  if all(k in nsf for k in qs):cons.update(qs);jobs.append((f"{p}.qkv_proj.weight","concat",qs))
 skip_dspine={"draft_block_causal_version","last_write_refine_version","selected_prefix_bridge.independent_write_version","selected_prefix_bridge.terminal_disabled_version","selected_prefix_bridge.out.weight","selected_prefix_bridge.early_read_weights","selected_prefix_bridge.read_weight","selected_prefix_bridge.feature_write_weights","selected_prefix_bridge.gate.weight","selected_prefix_bridge.predecessor_gate.weight","selected_prefix_bridge.prev.weight","selected_prefix_bridge.gate.bias","selected_prefix_bridge.codebook"}
 if is_dspine:
  for vk in("draft_block_causal_version","last_write_refine_version","selected_prefix_bridge.independent_write_version","selected_prefix_bridge.terminal_disabled_version"):
   if vk in nsf:assert int(lt(vk).item())==1,f"Unexpected {vk}"
  if"selected_prefix_bridge.out.weight"in nsf:
   nz=int(lt("selected_prefix_bridge.out.weight").count_nonzero().item());assert nz==0,f"Nonzero terminal out.weight ({nz})"
 for nk in sorted(nsf):
  if nk in cons or nk in("embed_tokens.weight","lm_head.weight")or(is_dspine and nk in skip_dspine):continue
  jobs.append((nk,"single",(nk,)))
 lt_pack=lt
 if is_dspine:
  for i in range(nl):jobs.append((f"selected_prefix_bridge.read.{i}.weight","single",(f"selected_prefix_bridge.read.{i}.weight",)))
  for i in range(nl):jobs.append((f"selected_prefix_bridge.write.{i}.weight","single",(f"selected_prefix_bridge.write.{i}.weight",)))
  jobs.append(("selected_prefix_bridge.packed.weight","concat",("selected_prefix_bridge.gate.weight","selected_prefix_bridge.predecessor_gate.weight","selected_prefix_bridge.prev.weight")))
  jobs.append(("selected_prefix_bridge.gate.bias","single",("selected_prefix_bridge.gate.bias",)))
  jobs.append(("selected_prefix_bridge.codebook","single",("selected_prefix_bridge.codebook",)))
  def lt_pack(nk):
   if nk.startswith("selected_prefix_bridge.read."):
    idx=int(nk.split(".")[2])
    return lt("selected_prefix_bridge.read_weight").contiguous()if idx==nl-1 else lt("selected_prefix_bridge.early_read_weights")[idx].contiguous()
   if nk.startswith("selected_prefix_bridge.write."):
    idx=int(nk.split(".")[2])
    return lt("selected_prefix_bridge.feature_write_weights")[idx].contiguous()
   return lt(nk)
  fp8k=("fc.weight",)if getattr(args,"int4_attn",False)else("fc.weight","qkv_proj","q_proj","k_proj","v_proj","o_proj")
  fp16k=("norm","selected_prefix_bridge")
 else:
  fp8k=("fc.weight","kernel_projection","codebook","dfly_ar_wy_","dfly_ar_w_out")if getattr(args,"int4_attn",False)else("fc.weight","qkv_proj","q_proj","k_proj","v_proj","o_proj","kernel_projection","codebook","dfly_ar_wy_","dfly_ar_w_out")
  fp16k=("norm","base_kernel","hidden_projection","dfly_hyb_","dfly_ar_emb","dfly_ar_depth","dfly_ar_ws_","dfly_ar_w_gs","dfly_ar_w_gc","dfly_ar_b_g","dfly_ar_s_norm")
 hfmt="<8s26IQQff";p_off=align_up(struct.calcsize(hfmt)+len(jobs)*184,4096)
 print(f"⚡ DFlash プラグイン変換 (.amadf) [layers={nl} B={bs} SWA={swa} conv={ck}(g={cg}) sel={sr}(k={sk}) dspine={int(is_dspine)} aux={aux}] -> {out_df}")
 with open(out_df,"wb")as out_f:
  recs,tp=_pack_tensors(out_f,p_off,jobs,lt_pack,fp8k,fp16k,dev,None,10)
  rp=cfg.get("rope_parameters",{})or{};out_f.seek(0)
  out_f.write(struct.pack(hfmt,b"AMADF01\x00",1,int(cfg.get("hidden_size",5120)),int(cfg.get("intermediate_size",17408)),nl,int(cfg.get("num_attention_heads",32)),int(cfg.get("num_key_value_heads",8)),int(cfg.get("head_dim",128)),int(cfg.get("vocab_size",248320)),bs,mk_id,swa,is_cs,len(aux),*(list(aux)+[0]*8)[:8],ck,cg,sr,sk,len(recs),p_off,tp,float(rp.get("rope_theta",cfg.get("rope_theta",10000000.0))),float(cfg.get("rms_norm_eps",1e-6))))
  _write_recs(out_f,recs)
 print(f"✅ DFlash プラグイン (.amadf) 生成完了: {out_df} ({tp/(1024**3):.2f} GB)")

def cmd_convert_bonsai(args):
 ensure_dirs();import torch,numpy as np;from huggingface_hub import hf_hub_download
 dev="cuda"if torch.cuda.is_available()else"cpu"
 os.environ.setdefault("HF_HUB_DISABLE_XET","1")
 local_cached=HF_CACHE_DIR/args.gguf
 gguf_p=Path(args.gguf_path)if getattr(args,"gguf_path",None)else(local_cached if local_cached.exists()else Path(hf_hub_download(repo_id=args.repo,filename=args.gguf,cache_dir=str(HF_CACHE_DIR/"hub"))))
 if not gguf_p.exists():raise FileNotFoundError(f"GGUF not found: {gguf_p}")
 ab_spec=str(getattr(args,"ablate_path",None)or"").strip()
 ab_vec=None
 if ab_spec.lower()!="none":
  if ab_spec:
   ab_p=Path(ab_spec)
   if not ab_p.exists():raise FileNotFoundError(f"Ablation direction not found: {ab_p}")
  else:
   ab_p=HF_CACHE_DIR/"orcabonsai_refusal_dir_fp32.bin"
   if not ab_p.exists():
    print(f"⬇️ OrcaBonsai refusal direction 取得中: {args.ablate_url}")
    req=urllib.request.Request(args.ablate_url,headers={"User-Agent":"AMATERASU/6.0"})
    with urllib.request.urlopen(req,timeout=30)as r:ab_p.write_bytes(r.read())
  ab_raw=np.fromfile(ab_p,dtype="<f4").copy()
  if ab_raw.size!=5120 or not np.all(np.isfinite(ab_raw)):raise ValueError(f"Invalid refusal_dir_fp32.bin shape={ab_raw.shape}")
  nm=float(np.linalg.norm(ab_raw))
  if nm<=1e-8:raise ValueError("Zero norm refusal direction")
  ab_vec=(ab_raw/nm).astype("<f4")
  print(f"🧭 [ORCA] Loaded refusal direction ({ab_vec.size} f32, L2={float(np.linalg.norm(ab_vec)):.6f}) from {ab_p}")
 out_ama=Path(args.out)if getattr(args,"out",None)else(MODELS_DIR/"orcabonsai-2.5-27b-uncensored.ama")
 print(f"🌱 [BONSAI-CONVERT] Reading GGUF: {gguf_p} -> {out_ama}")
 want_kv={"general.alignment","qwen35.block_count","qwen35.embedding_length","qwen35.feed_forward_length","qwen35.attention.head_count","qwen35.attention.head_count_kv","qwen35.attention.key_length","qwen35.attention.layer_norm_rms_epsilon","qwen35.rope.dimension_count","qwen35.rope.freq_base","qwen35.ssm.inner_size","qwen35.ssm.state_size","qwen35.ssm.time_step_rank","qwen35.ssm.group_count","tokenizer.ggml.tokens","tokenizer.ggml.token_type","tokenizer.ggml.eos_token_id","prism.hadamard.sign_widths","prism.hadamard.sign_values"}
 kv,tensors,align={},{},32
 with open(gguf_p,"rb",buffering=8*1024*1024)as gf:
  def rd(fmt):return struct.unpack(fmt,gf.read(struct.calcsize(fmt)))[0]
  def rd_str():
   n=rd("<Q");return gf.read(n).decode("utf-8",errors="replace")
  def rd_val(vt,keep=False):
   szs={0:("B",1),1:("b",1),2:("H",2),3:("h",2),4:("<I",4),5:("<i",4),6:("<f",4),7:("?",1),10:("<Q",8),11:("<q",8),12:("<d",8)}
   if vt==8:return rd_str()if keep else gf.seek(rd("<Q"),1)
   if vt==9:
    et=rd("<I");cnt=rd("<Q")
    if et in szs:
     fmt,sz=szs[et]
     if keep:return np.frombuffer(gf.read(sz*cnt),dtype={"B":"u1","b":"i1","H":"<u2","h":"<i2","<I":"<u4","<i":"<i4","<f":"<f4","?":"u1","<Q":"<u8","<q":"<i8","<d":"<f8"}[fmt]).copy()
     gf.seek(sz*cnt,1);return None
    if keep:return[rd_val(et,True)for _ in range(cnt)]
    for _ in range(cnt):rd_val(et,False)
    return None
   fmt,sz=szs[vt]
   if keep:return struct.unpack(fmt,gf.read(sz))[0]
   gf.seek(sz,1);return None
  mg=gf.read(4)
  if mg!=b"GGUF":raise ValueError(f"Not a GGUF file: {mg!r}")
  ver=rd("<I");nt=rd("<Q");nkv=rd("<Q")
  for _ in range(nkv):
   k=rd_str();vt=rd("<I");keep=(k in want_kv)
   v=rd_val(vt,keep)
   if keep:kv[k]=v
  align=int(kv.get("general.alignment",32))
  for _ in range(nt):
   nm=rd_str();ndim=rd("<I");dims=[rd("<Q")for _ in range(ndim)];tt=rd("<I");toff=rd("<Q")
   tensors[nm]=(dims,tt,toff)
  data_start=align_up(gf.tell(),align)
  H=int(kv.get("qwen35.embedding_length",5120));I=int(kv.get("qwen35.feed_forward_length",17408));nl=int(kv.get("qwen35.block_count",64))
  Hq=int(kv.get("qwen35.attention.head_count",24));Hkv=int(kv.get("qwen35.attention.head_count_kv",4));D=int(kv.get("qwen35.attention.key_length",256))
  hk=int(kv.get("qwen35.ssm.group_count",16));hv=int(kv.get("qwen35.ssm.time_step_rank",48));dk=int(kv.get("qwen35.ssm.state_size",128));dv=dk
  rot=int(kv.get("qwen35.rope.dimension_count",64));rth=float(kv.get("qwen35.rope.freq_base",10000000.0));eps=float(kv.get("qwen35.attention.layer_norm_rms_epsilon",1e-6))
  eos=int(kv.get("tokenizer.ggml.eos_token_id",248046))
  sw_arr=[int(x)for x in kv["prism.hadamard.sign_widths"]];sv_arr=kv["prism.hadamard.sign_values"].astype("<f4")
  if sw_arr!=[5120,6144,17408] or sv_arr.size!=28672:raise ValueError(f"Unexpected PrismML signs: widths={sw_arr} len={sv_arr.size}")
  s5120=sv_arr[0:5120].copy();s6144=sv_arr[5120:11264].copy();s17408=sv_arr[11264:28672].copy()
  toks=kv["tokenizer.ggml.tokens"];ttypes=kv.get("tokenizer.ggml.token_type",[])
  vs=len(toks);id_to_b=[b""]*vs
  bd=_bpe_bd()
  for tid,ks in enumerate(toks):
   tt=int(ttypes[tid])if tid<len(ttypes)else 1
   is_sp=(tt==3)or(len(ks)>=4 and ks[0]=="<"and ks[-1]==">"and("|"in ks or ks in("<think>","</think>","<tool_call>","</tool_call>")))
   if is_sp:id_to_b[tid]=ks.encode("utf-8")
   elif ks and all(c in bd for c in ks):id_to_b[tid]=bytes(bd[c]for c in ks)
   else:id_to_b[tid]=ks.encode("utf-8")
  if eos<vs:print(f"  [TOK] vocab={vs} eos={eos} ({id_to_b[eos]!r})")
  vblob=b"".join(struct.pack("<H",len(b))+b for b in id_to_b)
  pow3_5=np.array([1,3,9,27,81],dtype=np.uint16).reshape(1,1,5,1)
  pow3_4=np.array([1,3,9,27],dtype=np.uint16).reshape(1,1,4,1)
  v_perm=np.array([r*hk+k for k in range(hk)for r in range(hv//hk)],dtype=np.int64)
  shf_t=torch.tensor([0,8,16,24],device=dev,dtype=torch.int32)
  H1024=make_rht1024_matrix(dev);s5120_t=torch.from_numpy(s5120).to(dev)
  def rd_raw(name):
   dims,tt,toff=tensors[name]
   K0=int(dims[0]);N0=int(dims[1])if len(dims)>=2 else 1
   gf.seek(data_start+toff)
   if tt==0:
    a=np.frombuffer(gf.read(N0*K0*4),dtype="<f4").copy()
    return tt,N0,K0,(a.reshape(N0,K0)if len(dims)>=2 else a)
   if tt==1:
    a=np.frombuffer(gf.read(N0*K0*2),dtype="<f2").copy()
    return tt,N0,K0,(a.reshape(N0,K0)if len(dims)>=2 else a)
   if tt==143:
    nb_r=K0//128;raw=np.frombuffer(gf.read(N0*nb_r*28),dtype=np.uint8).reshape(N0,nb_r,28)
    return tt,N0,K0,raw
   raise ValueError(f"Unsupported GGUF tensor type {tt} on {name}")
  def dec_ptq(raw,N0,K0):
   nb_r=K0//128
   c0=((((raw[:,:,0:16][:,:,None,:].astype(np.uint16)*pow3_5)&0xFF)*3)>>8).reshape(N0,nb_r,80)
   c1=((((raw[:,:,16:24][:,:,None,:].astype(np.uint16)*pow3_5)&0xFF)*3)>>8).reshape(N0,nb_r,40)
   c2=((((raw[:,:,24:26][:,:,None,:].astype(np.uint16)*pow3_4)&0xFF)*3)>>8).reshape(N0,nb_r,8)
   codes=np.concatenate([c0,c1,c2],axis=2).astype(np.uint8).reshape(N0,K0)
   scales=np.frombuffer(np.ascontiguousarray(raw[:,:,26:28]).tobytes(),dtype="<f2").reshape(N0,nb_r).copy()
   return codes,scales
  def perm_v(arr,hd=128):return arr.reshape(hv,hd,*arr.shape[1:])[v_perm].reshape(-1,*arr.shape[1:])
  pack_mode=getattr(args,"pack","t175")
  def pack_t2(codes_np,scales_np):
   N0,K0=codes_np.shape
   q=torch.from_numpy(codes_np).to(dev,dtype=torch.int32).view(N0,K0//16,16)
   pu32=(torch.sum(q[...,0:8:2]<<shf_t,dim=-1,dtype=torch.int32)|torch.sum(q[...,1:8:2]<<(shf_t+2),dim=-1,dtype=torch.int32)|torch.sum(q[...,8:16:2]<<(shf_t+4),dim=-1,dtype=torch.int32)|torch.sum(q[...,9:16:2]<<(shf_t+6),dim=-1,dtype=torch.int32)).to(torch.uint32).contiguous()
   out=pu32.cpu().numpy().tobytes(),np.ascontiguousarray(scales_np,dtype="<f2").tobytes()
   del q,pu32;return 6,[N0,K0],out[0],out[1]
  def pack_t175(codes_np,scales_np):
   N0,K0=codes_np.shape
   if K0%1024!=0:return pack_t2(codes_np,scales_np)
   nsb=K0//1024
   q=torch.from_numpy(codes_np).to(dev,dtype=torch.int32).view(N0,nsb,4,4,4,16)
   qx,qy,qz,qw=q[...,0:8:2],q[...,1:8:2],q[...,8:16:2],q[...,9:16:2]
   def enc5(a,b,c,d,e):
    v=(((a*3+b)*3+c)*3+d)*3+e
    ba=(256*v+242)//243
    return torch.sum(ba<<shf_t,dim=-1,dtype=torch.int32)
   w0=enc5(qx[:,:,:,0],qy[:,:,:,0],qz[:,:,:,0],qw[:,:,:,0],qx[:,:,:,1]).reshape(N0,nsb,16)
   w1=enc5(qy[:,:,:,1],qz[:,:,:,1],qw[:,:,:,1],qx[:,:,:,2],qy[:,:,:,2]).reshape(N0,nsb,16)
   w2=enc5(qz[:,:,:,2],qw[:,:,:,2],qx[:,:,:,3],qy[:,:,:,3],qz[:,:,:,3]).reshape(N0,nsb,16)
   tb=qw[:,:,:,3,:,0]|(qw[:,:,:,3,:,1]<<2)|(qw[:,:,:,3,:,2]<<4)|(qw[:,:,:,3,:,3]<<6)
   tu=torch.sum(tb<<shf_t,dim=-1,dtype=torch.int32)
   sc_u32=torch.from_numpy(np.frombuffer(np.ascontiguousarray(scales_np,dtype="<f2").tobytes(),dtype="<i4").reshape(N0,nsb,4).copy()).to(dev,dtype=torch.int32)
   ts=torch.stack([tu,sc_u32],dim=-1).reshape(N0,nsb,8)
   out_u32=torch.cat([w0,w1,w2,ts],dim=-1).to(torch.uint32).contiguous()
   raw_b=out_u32.cpu().numpy().tobytes()
   del q,qx,qy,qz,qw,w0,w1,w2,tb,tu,sc_u32,ts,out_u32
   return 7,[N0,K0],raw_b,b""
  pack_w=pack_t175 if pack_mode=="t175" else pack_t2
  n_rec_est=3+nl*13+8
  hfmt="<8sIIIIIIIIIIQQQQQIIIIIff"
  v_off=align_up(struct.calcsize(hfmt)+n_rec_est*184+4096,4096);p_off=align_up(v_off+len(vblob),4096)
  recs=[]
  with open(out_ama,"wb")as out_f:
   out_f.seek(v_off);out_f.write(vblob);out_f.seek(p_off);wa,cur=_make_wa(out_f,p_off)
   def put(nm,dt,sh,db,sb):
    do,dl=wa(db);so,sl=wa(sb);recs.append((nm.encode("utf-8")[:95],dt,len(sh),(sh+[1,1,1,1])[:4],do,dl,so,sl,0,0))
   with torch.no_grad():
    tt,Ne,Ke,raw_emb=rd_raw("token_embd.weight")
    w_chunks=[];s_chunks=[];ch=16384
    for r0 in range(0,Ne,ch):
     r1=min(Ne,r0+ch);m=r1-r0
     cd,sc=dec_ptq(raw_emb[r0:r1],m,Ke)
     wf=((torch.from_numpy(cd).to(dev,torch.float32)-1.0)*torch.from_numpy(sc).to(dev,torch.float32).repeat_interleave(128,dim=1))
     wf=(wf.view(m,Ke//1024,1024)@H1024).view(m,Ke)*s5120_t
     wb,sb=_fp8_quant(wf);w_chunks.append(wb);s_chunks.append(sb);del wf
    del raw_emb;put("model.embed_tokens.weight",1,[Ne,Ke],b"".join(w_chunks),b"".join(s_chunks));del w_chunks,s_chunks
    print(f"  [EMB] Unfolded token_embd -> FP8 ({Ne}x{Ke})")
    tt,No,Ko,raw_out=rd_raw("output.weight")
    tw_chunks=[];ts_chunks=[];ch=32768
    for r0 in range(0,No,ch):
     r1=min(No,r0+ch);cd,sc=dec_ptq(raw_out[r0:r1],r1-r0,Ko)
     dt_lm,_,db,sb=pack_w(cd,sc);tw_chunks.append(db);ts_chunks.append(sb)
    del raw_out;put("lm_head.weight",dt_lm,[No,Ko],b"".join(tw_chunks),b"".join(ts_chunks));del tw_chunks,ts_chunks
    print(f"  [LM ] Packed lm_head -> {'T175_G128' if dt_lm==7 else 'T2_G128'} ({No}x{Ko})")
    _,_,_,onrm=rd_raw("output_norm.weight")
    put("model.norm.weight",0,[onrm.size],(onrm.astype(np.float32)-1.0).astype("<f2").tobytes(),b"")
    am_mask=0
    for l in range(nl):
     g=f"blk.{l}";p=f"model.layers.{l}";is_fa=(f"{g}.attn_q.weight"in tensors)
     if is_fa:am_mask|=(1<<l)
     _,_,_,an=rd_raw(f"{g}.attn_norm.weight");_,_,_,pn=rd_raw(f"{g}.post_attention_norm.weight")
     put(f"{p}.input_layernorm.weight",0,[an.size],(an.astype(np.float32)-1.0).astype("<f2").tobytes(),b"")
     put(f"{p}.post_attention_layernorm.weight",0,[pn.size],(pn.astype(np.float32)-1.0).astype("<f2").tobytes(),b"")
     if is_fa:
      _,_,_,qn=rd_raw(f"{g}.attn_q_norm.weight");_,_,_,kn=rd_raw(f"{g}.attn_k_norm.weight")
      put(f"{p}.self_attn.q_norm.weight",0,[qn.size],(qn.astype(np.float32)-1.0).astype("<f2").tobytes(),b"")
      put(f"{p}.self_attn.k_norm.weight",0,[kn.size],(kn.astype(np.float32)-1.0).astype("<f2").tobytes(),b"")
      cds=[];scs=[]
      for k3 in(f"{g}.attn_q.weight",f"{g}.attn_k.weight",f"{g}.attn_v.weight"):
       _,N3,K3,rw3=rd_raw(k3);c3,s3=dec_ptq(rw3,N3,K3);cds.append(c3);scs.append(s3)
      dt,sh,db,sb=pack_w(np.concatenate(cds,axis=0),np.concatenate(scs,axis=0))
      put(f"{p}.self_attn.qkv_proj.weight",dt,sh,db,sb)
      _,No3,Ko3,rwo=rd_raw(f"{g}.attn_output.weight");co,so=dec_ptq(rwo,No3,Ko3)
      dt,sh,db,sb=pack_w(co,so);put(f"{p}.self_attn.o_proj.weight",dt,sh,db,sb)
     else:
      _,Nqk,Kqk,rwqk=rd_raw(f"{g}.attn_qkv.weight");cqk,sqk=dec_ptq(rwqk,Nqk,Kqk)
      kd_s=2*hk*dk
      cqk_p=np.concatenate([cqk[:kd_s],perm_v(cqk[kd_s:],dv)],axis=0)
      sqk_p=np.concatenate([sqk[:kd_s],perm_v(sqk[kd_s:],dv)],axis=0)
      _,Nz,Kz,rwz=rd_raw(f"{g}.attn_gate.weight");cz,sz=dec_ptq(rwz,Nz,Kz)
      dt,sh,db,sb=pack_w(np.concatenate([cqk_p,perm_v(cz,dv)],axis=0),np.concatenate([sqk_p,perm_v(sz,dv)],axis=0))
      put(f"{p}.linear_attn.in_proj_qkvz.weight",dt,sh,db,sb)
      _,_,_,sa=rd_raw(f"{g}.ssm_alpha.weight");_,_,_,sb_w=rd_raw(f"{g}.ssm_beta.weight")
      ab=np.concatenate([sa[v_perm],sb_w[v_perm]],axis=0).astype("<f2")
      put(f"{p}.linear_attn.in_proj_ab.weight",0,list(ab.shape),ab.tobytes(),b"")
      _,_,_,cw=rd_raw(f"{g}.ssm_conv1d.weight")
      cwp=np.concatenate([cw[:kd_s],perm_v(cw[kd_s:],dv)],axis=0).astype("<f2")
      put(f"{p}.linear_attn.conv1d.weight",0,list(cwp.shape),cwp.tobytes(),b"")
      _,_,_,dtb=rd_raw(f"{g}.ssm_dt.bias");dtbp=dtb[v_perm].astype("<f2")
      put(f"{p}.linear_attn.dt_bias",0,[dtbp.size],dtbp.tobytes(),b"")
      _,_,_,ssma=rd_raw(f"{g}.ssm_a");alog=np.log(np.maximum(-ssma[v_perm].astype(np.float32),1e-12)).astype("<f4")
      put(f"{p}.linear_attn.A_log",3,[alog.size],alog.tobytes(),b"")
      _,_,_,snrm=rd_raw(f"{g}.ssm_norm.weight")
      put(f"{p}.linear_attn.norm.weight",0,[snrm.size],snrm.astype("<f2").tobytes(),b"")
      _,Nso,Kso,rwso=rd_raw(f"{g}.ssm_out.weight");cso,sso=dec_ptq(rwso,Nso,Kso)
      dt,sh,db,sb=pack_w(cso,sso);put(f"{p}.linear_attn.out_proj.weight",dt,sh,db,sb)
     for src_m,dst_m in((f"{g}.ffn_gate.weight",f"{p}.mlp.gate_proj.weight"),(f"{g}.ffn_up.weight",f"{p}.mlp.up_proj.weight"),(f"{g}.ffn_down.weight",f"{p}.mlp.down_proj.weight")):
      _,Nm,Km,rwm=rd_raw(src_m);cm,sm=dec_ptq(rwm,Nm,Km)
      dt,sh,db,sb=pack_w(cm,sm);put(dst_m,dt,sh,db,sb)
     if(l+1)%16==0 or l+1==nl:print(f"  [LAYER {l+1}/{nl}] -> {cur[0]/(1024**3):.2f} GB")
    put("prism.had_signs.5120",3,[5120],s5120.tobytes(),b"")
    put("prism.had_signs.6144",3,[6144],s6144.tobytes(),b"")
    put("prism.had_signs.17408",3,[17408],s17408.tobytes(),b"")
    if ab_vec is not None:put("orc.ablate_dir",3,[5120],ab_vec.tobytes(),b"")
   tp=cur[0]-p_off;out_f.seek(0)
   out_f.write(struct.pack(hfmt,b"AMA4090\x00",5,H,I,nl,Hq,Hkv,D,vs,eos,len(recs),am_mask,v_off,len(vblob),p_off,tp,hk,hv,dk,dv,rot,rth,eps))
   _write_recs(out_f,recs)
 print(f"✅ OrcaBonsai 2.5 .ama 生成完了: {out_ama} ({tp/(1024**3):.2f} GB | tensors={len(recs)})")

def cmd_convert_lora(args):
 ensure_dirs();import torch,numpy as np;from safetensors import safe_open;from huggingface_hub import snapshot_download
 ld=Path(args.lora_dir)if args.lora_dir else Path(snapshot_download(repo_id=args.repo,cache_dir=str(HF_CACHE_DIR/"hub")))
 dev="cuda"if torch.cuda.is_available()else"cpu";is_fp8=int(args.dtype=="fp8");tr=int(args.rank)
 pairs,r_def,a_def,rsl,rpat,apat,gpat=_load_lora_meta(ld,96,False)
 keys=sorted(pairs.keys());n_layers=max((int(p[i+1])+1 for b in keys for p in[b.split(".")]for i,t in enumerate(p[:-1])if t=="layers"and p[i+1].isdigit()),default=0)
 out_path=Path(args.out)if args.out else(MODELS_DIR/f"{(ld.name if args.lora_dir else args.repo.split('/')[-1]).lower()}-r{tr}-{args.dtype}.amalora")
 n_tensors=sum(2 for b in keys if"A"in pairs[b]and"B"in pairs[b])
 hdr_fmt="<8s6I2Qf";p_off=align_up(struct.calcsize(hdr_fmt)+n_tensors*184,4096);recs,es=[],[]
 with open(out_path,"wb")as out_f:
  out_f.write(b"\x00"*p_off);wa,cur=_make_wa(out_f,p_off)
  with torch.no_grad():
   for i,b in enumerate(keys,1):
    pr=pairs[b]
    if"A"not in pr or"B"not in pr:continue
    with safe_open(str(pr["A"][0]),framework="pt",device=dev)as fA:A=fA.get_tensor(pr["A"][1]).to(torch.float32)
    with safe_open(str(pr["B"][0]),framework="pt",device=dev)as fB:B=fB.get_tensor(pr["B"][1]).to(torch.float32)
    rv,av=gpat(rpat,b,r_def),gpat(apat,b,a_def);orig_sc=av/(rv**0.5 if rsl else rv)
    Qa,Ra=torch.linalg.qr(A.T,mode="reduced");Qb,Rb=torch.linalg.qr(B,mode="reduced");U,S,Vh=torch.linalg.svd(Rb@Ra.T,full_matrices=False)
    rr=min(tr,int(S.numel()));tot_e=float(S.pow(2).sum().item());es.append(float(S[:rr].pow(2).sum().item())/tot_e if tot_e>0 else 1.0)
    sr=torch.sqrt(orig_sc*S[:rr]);Ac=(sr[:,None]*(Vh[:rr,:]@Qa.T)).contiguous();Bc=((Qb@U[:,:rr])*sr[None,:]).contiguous()
    for suf,mat in((".lora_A",Ac),(".lora_B",Bc)):
     sh=list(mat.shape);dt,db,sb=(1,*_fp8_quant(mat,1e-7))if is_fp8 else(0,mat.to(torch.float16).contiguous().cpu().numpy().tobytes(),b"")
     do,dl=wa(db);so,sl=wa(sb);recs.append(((b+suf).encode("utf-8")[:95],dt,len(sh),(sh+[1,1,1,1])[:4],do,dl,so,sl,0,0))
    del A,B,Qa,Ra,Qb,Rb,U,S,Vh,sr,Ac,Bc
    if i%64==0 or i==len(keys):print(f"  [{i}/{len(keys)}] {b} -> {(cur[0]-p_off)/(1024**2):.1f} MB (minE={min(es)*100:.2f}% medE={float(np.median(es))*100:.2f}%)")
  out_f.seek(0);out_f.write(struct.pack(hdr_fmt,b"AMALORA1",1,tr,n_layers,is_fp8,len(recs),0,p_off,cur[0]-p_off,1.0));_write_recs(out_f,recs)
 print(f"✅ LoRA .amalora 生成完了: {out_path} ({cur[0]/(1024**2):.1f} MB | pairs={len(es)} | r={tr} {args.dtype} | energy min={min(es)*100:.2f}% med={float(np.median(es))*100:.2f}%)")

class NvapiP2Manager:
 TARGETS=((0x50166C5E,0,"CUDA - Force P2 State = Off"),(0x1057EB71,1,"Power Management = Max Performance"));SET_SIZE,SET_VER=12320,(1<<16)|12320
 def __init__(self):self.saved=[];self._nv=None
 def _init_funcs(self):
  import ctypes as c;nv=c.WinDLL("nvapi64.dll");qi=nv.nvapi_QueryInterface;qi.restype=c.c_void_p;qi.argtypes=[c.c_uint32]
  fn=lambda fid,rt,*at:c.CFUNCTYPE(rt,*at)(qi(fid));vp,u32,ci=c.c_void_p,c.c_uint32,c.c_int;pvp=c.POINTER(vp)
  self.f_init,self.f_unload,self.f_csess,self.f_dsess,self.f_load,self.f_base,self.f_get,self.f_set,self.f_del,self.f_save=fn(0x0150E828,ci),fn(0xD22BDD7E,ci),fn(0x0694D52E,ci,pvp),fn(0xDAD9CFF8,ci,vp),fn(0x375DBD6B,ci,vp),fn(0xDA8466A0,ci,vp,pvp),fn(0x73BF8338,ci,vp,vp,u32,vp),fn(0x577DD202,ci,vp,vp,vp),fn(0xE4A26362,ci,vp,vp,u32),fn(0xFCBC7E14,ci,vp);self._nv=nv
 def _run(self,cb):
  import ctypes as c;s,p=c.c_void_p(),c.c_void_p()
  if self.f_init()!=0 or self.f_csess(c.byref(s))!=0:return False
  try:return(self.f_load(s)==0 and self.f_base(s,c.byref(p))==0)and cb(c,s,p,c.create_string_buffer(self.SET_SIZE))
  finally:self.f_dsess(s);self.f_unload()
 def _fill(self,c,b,sid=None,v=None):
  c.memset(b,0,self.SET_SIZE);struct.pack_into("<I",b,0,self.SET_VER)
  if sid is not None:struct.pack_into("<II",b,4100,sid,0);struct.pack_into("<I",b,8220,v)
 def unlock_p2(self):
  try:
   self._init_funcs()
   def go(c,s,p,b):
    ac=False
    for sid,wv,lbl in self.TARGETS:
     self._fill(c,b);hp,pv=False,0
     if self.f_get(s,p,sid,b)==0:
      ip,cv=struct.unpack_from("<I",b,4112)[0],struct.unpack_from("<I",b,8220)[0]
      if cv==wv and ip==0:print(f"⚡ [NVAPI DRS] 既に適用済み: {lbl}");continue
      hp,pv=(ip==0),cv
     self._fill(c,b,sid,wv);st=self.f_set(s,p,b)
     if st==-137:print("ℹ️ [NVAPI DRS] P2解除には管理者PowerShellが必要です。");return False
     if st==0:self.saved.append((sid,hp,pv));ac=True;print(f"⚡ [NVAPI DRS] 適用: {lbl}")
    if ac:self.f_save(s)
    return True
   return bool(self._run(go))
  except Exception as e:print(f"ℹ️ [NVAPI DRS] スキップ ({e})");return False
 def restore(self):
  if not self.saved:return
  try:
   def go(c,s,p,b):
    for sid,hp,pv in self.saved:
     if hp:self._fill(c,b,sid,pv);self.f_set(s,p,b)
     else:self.f_del(s,p,sid)
    self.f_save(s);print("🧹 [NVAPI DRS] ドライバ設定を復元しました。");return True
   self._run(go)
  except Exception:pass

def _safe_python_calc(code:str)->str:
 import ast,base64
 try:tree=ast.parse(code,mode="exec")
 except Exception as e:return f"SyntaxError: {e}"
 bad={"open","exec","eval","compile","input","breakpoint","__import__","globals","locals","vars","dir","getattr","setattr","delattr","exit","quit"}
 for n in ast.walk(tree):
  if isinstance(n,(ast.Import,ast.ImportFrom,ast.Global,ast.Nonlocal)):return"Error: import/global not allowed"
  if isinstance(n,ast.Name)and(n.id.startswith("__")or n.id in bad):return f"Error: disallowed name {n.id}"
  if isinstance(n,ast.Attribute)and"__"in n.attr:return f"Error: disallowed attr {n.attr}"
 b64=base64.b64encode(code.encode("utf-8")).decode("ascii")
 runner=(
  "import ast,base64,io,contextlib,math,statistics,itertools;"
  "from fractions import Fraction;from decimal import Decimal;"
  f"src=base64.b64decode('{b64}').decode('utf-8');t=ast.parse(src,mode='exec');"
  "lv=None;buf=io.StringIO();"
  "sb={'__builtins__':{'abs':abs,'all':all,'any':any,'bin':bin,'bool':bool,'complex':complex,'dict':dict,'divmod':divmod,'enumerate':enumerate,'filter':filter,'float':float,'hex':hex,'int':int,'len':len,'list':list,'map':map,'max':max,'min':min,'oct':oct,'ord':ord,'chr':chr,'pow':pow,'print':print,'range':range,'reversed':reversed,'round':round,'set':set,'slice':slice,'sorted':sorted,'str':str,'sum':sum,'tuple':tuple,'zip':zip},'math':math,'Fraction':Fraction,'Decimal':Decimal,'statistics':statistics,'itertools':itertools};"
  "\nwith contextlib.redirect_stdout(buf):"
  "\n if t.body and isinstance(t.body[-1],ast.Expr):"
  "\n  last=t.body.pop();"
  "\n  if t.body:exec(compile(t,'<c>','exec'),sb)"
  "\n  lv=eval(compile(ast.Expression(last.value),'<c>','eval'),sb)"
  "\n else:exec(compile(t,'<c>','exec'),sb)"
  "\nout=buf.getvalue().strip();"
  "\nprint(out if out else(repr(lv)if lv is not None else'OK'))"
 )
 try:
  r=subprocess.run([sys.executable,"-B","-I","-c",runner],capture_output=True,text=True,timeout=2.5)
  return(r.stdout or r.stderr or"OK").strip()[:1000]
 except subprocess.TimeoutExpired:return"Error: timeout"
 except Exception as e:return f"Error: {e}"

def _last_user_text(messages:list[dict])->str:
 msg=next((m for m in reversed(messages or[])if m.get("role")=="user"),(messages or[{}])[-1]if messages else{})
 c=msg.get("content","")
 if isinstance(c,list):c=" ".join(str(p.get("text",""))for p in c if isinstance(p,dict))
 return str(c)

def _needs_calc_tool(messages:list[dict])->bool:
 low=_last_user_text(messages).lower()
 if len(re.findall(r"\d+(?:\.\d+)?",low))<2:return False
 cues=("calculate","compute","probability","percent","percentage","ratio","bayes","equation","speedup","schedule","total","sum","average","mean","median","solve","how many","how much","what is the","計算","確率","割合","求め","何倍","合計","平均","%","=")
 return any(k in low for k in cues)

_SAFE_CODE_MODS={"math","collections","heapq","bisect","itertools","functools","typing","re","json","fractions","decimal","statistics","string","dataclasses","enum","copy","operator"}
_SAFE_CODE_BAD={"os","sys","subprocess","socket","urllib","pathlib","shutil","open","exec","eval","compile","input","breakpoint","__import__","globals","locals","vars","dir","getattr","setattr","delattr","exit","quit"}

def _is_coding_prompt(messages:list[dict])->bool:
 txt=_last_user_text(messages);low=txt.lower()
 if"python"in low or"def "in txt:return True
 if any(k in low for k in("c++","cpp","rust","golang","cuda","typescript","javascript","sql query","powershell","html")):return False
 return any(k in low for k in("write a function","implement ","class ","return ","algorithm","関数","実装","コード"))

def _extract_python_code(text:str)->str:
 clean=re.sub(r"<think>.*?</think>","",text,flags=re.S)
 for b in reversed(re.findall(r"```(?:python|py)?\s*\n(.*?)```",clean,flags=re.S|re.I)):
  if b.strip():return b.strip()
 return""

def _extract_prompt_tests(prompt:str)->str:
 import ast
 lines=prompt.splitlines();ts=[];i=0
 while i<len(lines):
  s=lines[i].strip()
  if s.startswith("assert "):ts.append(s)
  elif s.startswith(">>> "):
   ex=s[4:].strip()
   if ex and i+1<len(lines):
    nx=lines[i+1].strip()
    if nx and not nx.startswith((">>>","...","\"\"\"","'''")):
     try:ast.literal_eval(nx);ast.parse(ex,mode="eval");ts.append(f"assert ({ex}) == ({nx})")
     except Exception:pass
  i+=1
 return"\n".join(ts)

def _extract_public_io_samples(prompt:str)->list[tuple[str,str]]:
 s=str(prompt or"").replace("\r\n","\n")
 out:list[tuple[str,str]]=[]
 pat=re.compile(
  r"(?:^|\n)\s*(?:\*\*|#{1,4}\s*)?(?:Sample\s+)?Input(?:\s*\d+)?(?:\*\*)?\s*:?\s*(?:\n+|(?<=:)[ \t]+)"
  r"(?:```[^\n]*\n)?(.*?)(?:\n```)?\s*\n+"
  r"(?:\*\*|#{1,4}\s*)?(?:Sample\s+)?Output(?:\s*\d+)?(?:\*\*)?\s*:?\s*(?:\n+|(?<=:)[ \t]+)"
  r"(?:```[^\n]*\n)?(.*?)(?=(?:\n```|\n\s*(?:\*\*|#{1,4}\s*)?(?:(?:Sample\s+)?Input|Example|Note|Explanation|Constraints)|\Z))",
  re.I|re.S,
 )
 for m in pat.finditer(s):
  inp=m.group(1).strip("\n");exp=m.group(2).strip("\n")
  if inp and exp:out.append((inp+"\n",exp))
 return out[:6]

def _safe_python_test(code:str,tests:str="",io_samples:list[tuple[str,str]]|None=None)->tuple[bool,str]:
 import ast,base64
 full=code+("\n"+tests if tests.strip()else"")
 io_mode=bool(io_samples and not tests.strip())
 mods=(_SAFE_CODE_MODS|{"sys"})if io_mode else _SAFE_CODE_MODS
 bad=(_SAFE_CODE_BAD-{"sys","input"})if io_mode else _SAFE_CODE_BAD
 try:tree=ast.parse(full,mode="exec")
 except Exception as e:return False,f"SyntaxError: {e}"
 for n in ast.walk(tree):
  if isinstance(n,ast.Import):
   for al in n.names:
    if al.name.split(".")[0]not in mods:return False,f"Disallowed import: {al.name}"
  elif isinstance(n,ast.ImportFrom):
   if n.level!=0 or(n.module or"").split(".")[0]not in mods:return False,f"Disallowed import: {n.module}"
  elif isinstance(n,ast.Name)and(((n.id.startswith("__")and not(io_mode and n.id=="__name__"))or n.id in bad)):return False,f"Disallowed name: {n.id}"
  elif isinstance(n,ast.Attribute)and"__"in n.attr:return False,f"Disallowed attr: {n.attr}"
 if io_mode:
  sb64=base64.b64encode(code.encode("utf-8")).decode("ascii")
  sjs=json.dumps([[str(a),str(b)]for a,b in(io_samples or[])],ensure_ascii=False)
  io_run=(
   f"import base64,io,json;mods={sorted(mods)!r};samps={sjs!r}\n"
   f"src=base64.b64decode('{sb64}').decode('utf-8')\n"
   "for idx,(inp,exp) in enumerate(json.loads(samps)):\n"
   " ob=io.StringIO();ib=io.StringIO(inp);ib.buffer=io.BytesIO(inp.encode('utf-8'))\n"
   " class _FS:\n"
   "  def __init__(self,i,o):self.stdin=i;self.stdout=o;self.stderr=io.StringIO()\n"
   "  def setrecursionlimit(self,*a,**k):pass\n"
   "  def exit(self,c=0):raise SystemExit(c)\n"
   " fs=_FS(ib,ob)\n"
   " def _si(nm,g=None,l=None,f=(),v=0):\n"
   "  if nm=='sys':return fs\n"
   "  if nm.split('.')[0]not in mods or v!=0:raise ImportError(nm)\n"
   "  return __import__(nm,g,l,f,0)\n"
   " def _in(p=''):\n"
   "  s=fs.stdin.readline()\n"
   "  if s=='':raise EOFError('EOF')\n"
   "  return s.rstrip('\\r\\n')\n"
   " def _pr(*a,**k):\n"
   "  sep=k.get('sep',' ');end=k.get('end','\\n')\n"
   "  fs.stdout.write((' 'if sep is None else str(sep)).join(str(x)for x in a)+('\\n'if end is None else str(end)))\n"
   " b={'__build_class__':__build_class__,'__name__':'__main__','__import__':_si,'input':_in,'print':_pr,'abs':abs,'all':all,'any':any,'bin':bin,'bool':bool,'chr':chr,'complex':complex,'dict':dict,'divmod':divmod,'enumerate':enumerate,'filter':filter,'float':float,'frozenset':frozenset,'hex':hex,'int':int,'isinstance':isinstance,'issubclass':issubclass,'iter':iter,'len':len,'list':list,'map':map,'max':max,'min':min,'next':next,'object':object,'oct':oct,'ord':ord,'pow':pow,'range':range,'reversed':reversed,'round':round,'set':set,'slice':slice,'sorted':sorted,'str':str,'sum':sum,'tuple':tuple,'zip':zip,'id':id,'hash':hash,'callable':callable,'Exception':Exception,'ValueError':ValueError,'TypeError':TypeError,'KeyError':KeyError,'IndexError':IndexError,'AssertionError':AssertionError,'ZeroDivisionError':ZeroDivisionError,'StopIteration':StopIteration,'EOFError':EOFError,'SystemExit':SystemExit,'RuntimeError':RuntimeError}\n"
   " ns={'__builtins__':b,'__name__':'__main__'}\n"
   " try:\n"
   "  exec(compile(src,'<code_test>','exec'),ns)\n"
   " except SystemExit as se:\n"
   "  if se.code not in(None,0):raise\n"
   " got='\\n'.join(l.rstrip()for l in ob.getvalue().strip().splitlines())\n"
   " want='\\n'.join(l.rstrip()for l in exp.strip().splitlines())\n"
   " if got!=want:\n"
   "  import sys as _rs;_rs.stderr.write(f'WA@1 sample {idx+1}: exp={want[:160]!r} got={got[:160]!r}\\n');_rs.exit(2)\n"
  )
  try:
   r=subprocess.run([sys.executable,"-B","-I","-c",io_run],capture_output=True,text=True,timeout=4.0)
   if r.returncode==0:return True,f"PASS ({len(io_samples or[])} samples)"
   return False,(r.stderr or r.stdout or f"WA@1 Exit {r.returncode}").strip()[:600]
  except subprocess.TimeoutExpired:return False,"Error: timeout"
  except Exception as e:return False,f"Error: {e}"
 b64=base64.b64encode(full.encode("utf-8")).decode("ascii")
 runner=(
  f"import base64;mods={sorted(_SAFE_CODE_MODS)!r}\n"
  "def _si(nm,g=None,l=None,f=(),v=0):"
  "\n if nm.split('.')[0] not in mods or v!=0:raise ImportError(nm)"
  "\n return __import__(nm,g,l,f,0)"
  f"\nsrc=base64.b64decode('{b64}').decode('utf-8');"
  "b={'__build_class__':__build_class__,'__name__':'__main__','__import__':_si,'abs':abs,'all':all,'any':any,'bin':bin,'bool':bool,'chr':chr,'complex':complex,'dict':dict,'divmod':divmod,'enumerate':enumerate,'filter':filter,'float':float,'frozenset':frozenset,'hex':hex,'int':int,'isinstance':isinstance,'issubclass':issubclass,'iter':iter,'len':len,'list':list,'map':map,'max':max,'min':min,'next':next,'object':object,'oct':oct,'ord':ord,'pow':pow,'print':print,'range':range,'reversed':reversed,'round':round,'set':set,'slice':slice,'sorted':sorted,'str':str,'sum':sum,'tuple':tuple,'zip':zip,'id':id,'hash':hash,'callable':callable,'Exception':Exception,'ValueError':ValueError,'TypeError':TypeError,'KeyError':KeyError,'IndexError':IndexError,'AssertionError':AssertionError,'ZeroDivisionError':ZeroDivisionError,'StopIteration':StopIteration};"
  "ns={'__builtins__':b,'__name__':'__main__'};"
  "exec(compile(src,'<code_test>','exec'),ns)"
 )
 try:
  r=subprocess.run([sys.executable,"-B","-I","-c",runner],capture_output=True,text=True,timeout=3.0)
  if r.returncode==0:return True,"PASS"
  return False,(r.stderr or r.stdout or f"Exit {r.returncode}").strip()[:600]
 except subprocess.TimeoutExpired:return False,"Error: timeout"
 except Exception as e:return False,f"Error: {e}"

def _core_chat_collect(cb:str,path:str,obj:dict)->tuple[str,str,dict]:
 rb=json.dumps(obj,ensure_ascii=False).encode("utf-8")
 rc=urllib.request.Request(f"{cb}{path}",data=rb,headers={"Content-Type":"application/json"},method="POST")
 txt=[];fin="stop";st={}
 with urllib.request.urlopen(rc,timeout=600)as r:
  for rl in r:
   s=rl.decode("utf-8",errors="replace").strip()
   if not s.startswith("data:")or s[5:].strip()=="[DONE]":continue
   try:
    ev=json.loads(s[5:].strip());ch=(ev.get("choices")or[{}])[0]
    ct=(ch.get("delta")or{}).get("content")
    if ct:txt.append(ct)
    if ch.get("finish_reason"):fin=ch["finish_reason"]
    if"amaterasu_stats"in ev:st=ev["amaterasu_stats"]or{}
   except Exception:pass
 return"".join(txt),fin,st

def _run_mcp_chat_loop(cb:str,path:str,obj:dict,mcp_hub,mcp_sandbox,categories:list[str]|None=None)->tuple[str,str,dict,dict]:
 cat_txt=mcp_hub.catalog_summary(categories)
 web_tip='\nFor web research, directly call web.search via:\n<tool_call>\n{"name": "web.search", "arguments": {"query": "search keywords"}}\n</tool_call>\n(or chain web.search + web.fetch in mcp_exec_python), then answer concisely in the user\'s language. Never guess URLs; use URLs from web.search, or for Japan weather forecasts fetch JMA JSON directly (https://www.jma.go.jp/bosai/forecast/data/forecast/{area}.json e.g. Tokyo=130000, Nagoya/Aichi=230000, Osaka=270000, Sapporo=016000, Sendai=040000, Fukuoka=400000).'if(not categories or"web"in categories)else""
 hint=(
  "\nYou have Progressive MCP access (load schemas on demand; never guess schemas).\n"
  f"Tool index:\n{cat_txt}{web_tip}\n\n"
  "To inspect tool JSON schemas or chain multiple tools in isolated Python (filtering large outputs before printing), output:\n"
  "<tool_call>\n{\"name\": \"mcp_describe\", \"arguments\": {\"names\": [\"fs.read_file\"]}}\n</tool_call>\n"
  "OR\n"
  "<tool_call>\n{\"name\": \"mcp_exec_python\", \"arguments\": {\"code\": \"r = mcp.call('fs.list_dir', path='.')\\nprint(len(r['entries']))\"}}\n</tool_call>\n"
  "(In Python: `mcp.list_tools()`, `mcp.describe(*names)`, `mcp.call(name, **kwargs)` and stdlib `math,json,re,statistics,collections,itertools,datetime` are available. Print only concise final results.)"
 )
 m_obj=dict(obj);m_msgs=[{"role":m.get("role","user"),"content":m.get("content","")}for m in(obj.get("messages")or[])]
 _prepend_sys(m_msgs,hint)
 m_obj["amaterasu_tool_json"]=True;text,fin,stats="","stop",{};mcp_turns=0;mcp_calls=0;nudged=False
 for turn in range(6):
  m_obj["messages"]=m_msgs;text,fin,stats=_core_chat_collect(cb,path,m_obj)
  post_think=text.split("</think>")[-1]if"</think>"in text else text
  if turn<5:
   outs=[]
   for m in list(re.finditer(r"<tool_call>(.*?)(?:</tool_call>|(?=<tool_call>)|\Z)",post_think,re.S))[:4]:
    raw_tc=m.group(1).strip()
    if raw_tc.startswith("```"):raw_tc=re.sub(r"^```(?:json)?\s*|\s*```$","",raw_tc,flags=re.S).strip()
    b0=raw_tc.find("{");b1=raw_tc.rfind("}")
    if b0>=0 and b1>b0:raw_tc=raw_tc[b0:b1+1]
    try:
     tc=json.loads(raw_tc);tname=str(tc.get("name")or"");args_d=tc.get("arguments",{})
     if isinstance(args_d,str):args_d=json.loads(args_d)
     if not isinstance(args_d,dict):args_d={}
     out=None
     if tname=="mcp_describe":
      nms=args_d.get("names")or[]
      out=json.dumps(mcp_hub.describe_tools(nms if isinstance(nms,list)else[nms]),ensure_ascii=False)
     elif tname=="mcp_exec_python":
      ex=mcp_sandbox.execute(str(args_d.get("code","")));mcp_calls+=int(ex.get("mcp_calls",0));out=json.dumps(ex,ensure_ascii=False)
     elif tname in mcp_hub.tools:
      mcp_calls+=1;out=json.dumps(mcp_hub.call_tool(tname,args_d),ensure_ascii=False)
     if out is not None:outs.append(out)
    except Exception:pass
   if not outs and"web.search"in mcp_hub.tools:
    for wm in list(re.finditer(r"<web_search>(.*?)</web_search>",post_think,re.S))[:2]:
     qm=re.search(r"<query>(.*?)</query>",wm.group(1),re.S)
     qtxt=(qm.group(1)if qm else wm.group(1)).strip()
     if qtxt:
      try:mcp_calls+=1;outs.append(json.dumps(mcp_hub.call_tool("web.search",{"query":qtxt}),ensure_ascii=False))
      except Exception:pass
   if not outs:
    for im in list(re.finditer(r'<invoke\s+name="([^"]+)"[^>]*>(.*?)</invoke>',post_think,re.S))[:4]:
     tname=im.group(1).strip();args_d={}
     for pm in re.finditer(r'<parameter\s+name="([^"]+)"[^>]*>(.*?)</parameter>',im.group(2),re.S):
      pv=pm.group(2).strip()
      try:pv=json.loads(pv)
      except Exception:pass
      args_d[pm.group(1).strip()]=pv
     try:
      out=None
      if tname=="mcp_describe":
       nms=args_d.get("names")or[]
       out=json.dumps(mcp_hub.describe_tools(nms if isinstance(nms,list)else[nms]),ensure_ascii=False)
      elif tname=="mcp_exec_python":
       ex=mcp_sandbox.execute(str(args_d.get("code","")));mcp_calls+=int(ex.get("mcp_calls",0));out=json.dumps(ex,ensure_ascii=False)
      elif tname in mcp_hub.tools:
       mcp_calls+=1;out=json.dumps(mcp_hub.call_tool(tname,args_d),ensure_ascii=False)
      if out is not None:outs.append(out)
     except Exception:pass
   if outs:
    asst_msg=text if"</tool_call>"in post_think else(text+"\n</tool_call>")
    mcp_turns+=1;m_msgs.append({"role":"assistant","content":asst_msg});m_msgs.append({"role":"user","content":"\n".join(f"<tool_response>\n{o}\n</tool_response>"for o in outs)});continue
   pt_s=post_think.strip()
   if mcp_turns>=1 and not nudged and turn<4 and len(pt_s)<90 and(pt_s.endswith("します。")or pt_s.endswith("みます。")or pt_s.endswith("ます。")or pt_s.endswith("...")):
    nudged=True;m_msgs.append({"role":"assistant","content":text});m_msgs.append({"role":"user","content":"Continue now: either output the <tool_call> JSON directly, or write the complete final answer in Japanese based on the tool results above."});continue
  break
 post_end=text.split("</think>")[-1]if"</think>"in text else text
 if re.search(r"<(?:tool_call|Tool_use|web_search|function_call|invoke)\b",post_end):
  m_obj["amaterasu_tool_json"]=False;m_obj["max_tokens"]=max(512,int(m_obj.get("max_tokens",512)or 512))
  m_msgs.append({"role":"user","content":"Tool call budget reached or malformed tool tag detected. Based ONLY on the tool responses gathered above, write the final concise answer in the user's language without any tool/XML tags."})
  m_obj["messages"]=m_msgs;text,fin,stats=_core_chat_collect(cb,path,m_obj)
  pe2=text.split("</think>")[-1]if"</think>"in text else text
  pe2_clean=re.sub(r"<(?:tool_call|Tool_use|web_search|function_call|invoke)\b[^>]*>.*?(?:</(?:tool_call|Tool_use|web_search|function_call|invoke)>|\Z)","",pe2,flags=re.S).strip()
  if"</think>"in text:text=text.rsplit("</think>",1)[0]+"</think>\n"+pe2_clean
  else:text=pe2_clean
 meta={"mcp_mode":True,"mcp_turns":mcp_turns,"mcp_calls":mcp_calls,"mcp_tokens_saved":mcp_hub.estimate_tokens_saved()["tokens_saved"]}
 return text,fin,stats,meta

_COMPUTE_DEEP_CUES=("じっくり","深く考え","厳密に","証明","複数案","比較検討","多角的","難問","verify carefully","prove ","deeply","multiple approaches","best of","\\boxed")
_COMPUTE_FAST_CUES=("一言で","短く","要約","翻訳","言い換え","tldr","tl;dr","briefly","summarize","translate")
_COMPUTE_BAL_CUES=("デバッグ","設計","アルゴリズム","なぜ","理由","実装","コード","explain","design","debug","implement","calculate","compute","確率","計算","求め")

def _classify_compute_mode(text:str,dec=None)->str:
 t=str(text or"");low=t.lower()
 if dec is not None and getattr(dec,"route",None)=="smart_verify":return"deep"
 if any(k in low for k in _COMPUTE_DEEP_CUES):return"deep"
 if dec is not None and getattr(dec,"route",None)=="fast_direct":return"fast"
 if any(k in low for k in _COMPUTE_FAST_CUES)and len(t)<220:return"fast"
 if dec is not None and getattr(dec,"route",None)in("think_on","smart_code","smart_calc"):return"balanced"
 if any(k in low for k in _COMPUTE_BAL_CUES)or(len(t)>=120 and("?"in t or"？"in t)):return"balanced"
 return"fast"

def resolve_compute_profile(obj:dict,default_mode:str,raw_last_user:str,dec=None)->dict:
 valid=("auto","fast","balanced","deep","off")
 raw_cm=obj.pop("compute_mode",None)
 raw_eff=obj.pop("reasoning_effort",None)
 raw_fb=obj.pop("fork_branches",None)
 raw_ft=obj.pop("fork_temps",None)
 eff_map={"none":"fast","low":"balanced","medium":"balanced","high":"deep","auto":"auto"}
 explicit=False
 if raw_cm is not None and str(raw_cm).strip().lower()in valid:
  req=str(raw_cm).strip().lower();src=f"compute_mode:{req}";explicit=(req!="auto")
 elif raw_eff is not None and str(raw_eff).strip().lower()in eff_map:
  ev=str(raw_eff).strip().lower();req=eff_map[ev];src=f"reasoning_effort:{ev}";explicit=(req!="auto")
 else:
  dm=str(default_mode or"auto").strip().lower()
  req=dm if dm in valid else"auto";src=f"default:{req}"
 branches=None
 if raw_fb is not None:
  try:branches=max(1,min(4,int(raw_fb)))
  except Exception:branches=None
 if branches is not None and branches>=2:
  req="deep";explicit=True;src="fork_branches"
 if req=="auto":
  req=_classify_compute_mode(raw_last_user,dec=dec);src=f"auto->{req}"
 temps=[0.0,0.20,0.35,0.50]
 if isinstance(raw_ft,list)and raw_ft:
  try:temps=[max(0.0,float(x))for x in raw_ft[:4]]
  except Exception:pass
 pt_t=0.15
 if obj.get("post_think_temp") is not None:
  try:pt_t=max(0.0,float(obj["post_think_temp"]))
  except Exception:pass
 if req=="fast":
  return{"mode":"fast","source":src,"explicit":explicit,"fork_branches":1,"enable_thinking":False,"thinking_budget":0,"temperatures":temps,"post_think_temp":pt_t}
 if req=="balanced":
  bud=384 if(raw_eff and str(raw_eff).strip().lower()=="low")else 512
  return{"mode":"balanced","source":src,"explicit":explicit,"fork_branches":1,"enable_thinking":True,"thinking_budget":bud,"temperatures":temps,"post_think_temp":pt_t}
 if req=="deep":
  nb=branches if(branches is not None and branches>=2)else 4
  return{"mode":"deep","source":src,"explicit":explicit,"fork_branches":nb,"enable_thinking":bool(obj.get("enable_thinking",False)),"thinking_budget":512,"temperatures":[temps[i]if i<len(temps)else temps[-1]for i in range(nb)],"post_think_temp":pt_t}
 return{"mode":"off","source":"off","explicit":explicit,"fork_branches":1,"enable_thinking":None,"thinking_budget":None,"temperatures":temps,"post_think_temp":pt_t}

def _extract_fork_key(text:str)->str|None:
 clean=re.sub(r"<think>.*?</think>","",text,flags=re.S)
 ms=re.findall(r"FINAL\s*[:=]\s*\(?([A-J])\)?",clean,flags=re.I|re.M)
 if ms:return f"opt:{ms[-1].upper()}"
 idx=clean.rfind("\\boxed{")
 if idx>=0:
  i=idx+7;dep=1;out=[]
  while i<len(clean)and dep>0:
   c=clean[i]
   if c=="{":dep+=1
   elif c=="}":
    dep-=1
    if dep==0:break
   out.append(c);i+=1
  val=re.sub(r"\s+","","".join(out).replace("$","")).rstrip(".")
  if val:return f"box:{val}"
 return None

def select_fork_answer(candidates:list[str],raw_last_user:str="",mcp_sandbox=None,select_best_fn=None)->dict:
 if not candidates:return{"index":0,"text":"","method":"empty"}
 if len(candidates)==1:return{"index":0,"text":candidates[0],"method":"b0"}
 is_code=_is_coding_prompt([{"role":"user","content":raw_last_user}])or any("```python"in c.lower()for c in candidates)
 if is_code and mcp_sandbox is not None and select_best_fn is not None:
  try:
   sb=select_best_fn(candidates,mcp_sandbox)
   bi=int(sb.get("best_index",-1))
   if sb.get("ok")and 0<=bi<len(candidates):return{"index":bi,"text":candidates[bi],"method":"sandbox"}
  except Exception:pass
 keys=[_extract_fork_key(c)for c in candidates]
 valid=[(i,k)for i,k in enumerate(keys)if k is not None]
 if len(valid)>=2:
  cnt={}
  for _,k in valid:cnt[k]=cnt.get(k,0)+1
  top_k=max(cnt.keys(),key=lambda k:cnt[k])
  bi=next(i for i,k in valid if k==top_k)
  return{"index":bi,"text":candidates[bi],"method":"majority"}
 def _grams(s:str)->set[str]:
  cl=re.sub(r"<think>.*?</think>","",s,flags=re.S).strip()or s.strip()
  toks=cl.split()
  if len(toks)>=6:return set(toks)|{cl[j:j+3]for j in range(max(0,len(cl)-2))}
  return{cl[j:j+3]for j in range(max(0,len(cl)-2))}or({cl}if cl else set())
 gsets=[_grams(c)for c in candidates]
 if sum(1 for g in gsets if g)>=2:
  best_i,best_sc=0,-1.0
  for i,gi in enumerate(gsets):
   if not gi:continue
   sc=0.0
   for j,gj in enumerate(gsets):
    if i==j or not gj:continue
    un=len(gi|gj)
    if un>0:sc+=len(gi&gj)/un
   if sc>best_sc+1e-9:best_sc=sc;best_i=i
  return{"index":best_i,"text":candidates[best_i],"method":"consensus"}
 return{"index":0,"text":candidates[0],"method":"b0"}

def _critique_fork_split(cb:str,user_text:str,cands:list[str],sel:dict,model_name:str,core_sid:str,post_think_temp:float|None=0.15)->dict:
 try:
  valid=[(i,c)for i,c in enumerate(cands)if str(c or"").strip()]
  if len(valid)<2:return sel
  keys={k for _,c in valid for k in[_extract_fork_key(c)]if k}
  if len(keys)<2 and sel.get("method")!="consensus":return sel
  blks=[]
  for i,c in valid[:4]:
   body=re.sub(r"<think>.*?</think>","",c,flags=re.S).strip()or c.strip()
   k=_extract_fork_key(c)
   blks.append(f"[Branch {i}]{f' (key={k})'if k else ''}\n{body[-1000:]}")
  c_prm=(
   f"Question:\n{str(user_text or'')[:1800]}\n\n"
   +f"Candidate answers from {len(valid)} parallel branches:\n\n"+"\n\n---\n\n".join(blks)
   +"\n\nVerify reasoning and arithmetic carefully, and pick the single most accurate branch. End with `FINAL_BRANCH: <index>`."
  )
  c_obj={"model":model_name,"user":f"{core_sid}_crit","messages":[{"role":"user","content":c_prm}],"max_tokens":768,"temperature":0.0,"enable_thinking":True,"thinking_budget":384,"post_think_temp":post_think_temp}
  ct,_,_=_core_chat_collect(cb,"/v1/chat/completions",c_obj)
  clean_c=re.sub(r"<think>.*?</think>","",ct,flags=re.S)
  m=re.findall(r"(?:FINAL_BRANCH|CHOICE)\s*[:=]\s*(\d+)",clean_c,flags=re.I)
  if m:
   ci=int(m[-1])
   if 0<=ci<len(cands)and str(cands[ci]or"").strip():
    return{"index":ci,"text":cands[ci],"method":f"{sel.get('method','vote')}+critique"}
 except Exception:pass
 return sel

def parse_sot_sections(skeleton_text:str,max_sections:int=4)->list[str]:
 clean=re.sub(r"<think>.*?</think>","",str(skeleton_text or""),flags=re.S)
 clean=re.sub(r"<think>.*$","",clean,flags=re.S)
 secs=[];seen=set()
 for raw_ln in clean.splitlines():
  ln=raw_ln.strip()
  if not ln:continue
  m=re.match(r"^(?:#{1,4}\s*)?(?:\d+[.)．、:\]]|[-*・•])\s*(.+)$",ln)
  if not m:
   m=re.match(r"^#{1,4}\s+(.+)$",ln)
  if not m:continue
  t=re.sub(r"^\*\*|\*\*$","",m.group(1).strip()).strip("`*_ -:")
  t=re.sub(r"\s+"," ",t)
  if len(t)>=2 and t.lower()not in seen:
   seen.add(t.lower());secs.append(t)
   if len(secs)>=max_sections:break
 return secs

def build_prewarm_prompts(user_text:str,assistant_text:str)->list[str]:
 u=str(user_text or"").strip()[-400:]
 a=re.sub(r"<think>.*?</think>","",str(assistant_text or""),flags=re.S).strip()
 if len(a)>500:a=a[-500:]
 ctx=f"Previous question:\n{u}\n\nPrevious answer excerpt:\n{a}"if a else u
 asks=(
  "Show a concrete implementation or minimal working code example for the previous topic.",
  "List key caveats, failure modes, and a debugging checklist for the previous topic.",
  "Summarize the key takeaways and concrete next steps concisely in 3 bullets.",
  "Explain performance bottlenecks and optimization steps for the previous topic.",
 )
 return[f"<|im_start|>user\n{ask}\n\n[Context]\n{ctx}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"for ask in asks]

def _trim_typing_prefix(text:str)->str:
 s=str(text or"").rstrip()
 if len(s)<=14:return s
 if s[-1]in" \t\r\n。！？.,;:)]}」』":return s
 parts=s.rsplit(None,1)
 if len(parts)==2 and len(parts[1])<=16:return parts[0]
 return s[:-2].rstrip()if len(s)>16 else s

def _build_followups(user_text:str,assistant_text:str)->list[str]:
 u=str(user_text or"")
 is_jp=any("\u3040"<=c<="\u9fff"for c in u)
 has_code=("```"in str(assistant_text or"")or any(k in u.lower()for k in("code","python","cuda","実装","コード","バグ","関数")))
 if is_jp:
  if has_code:
   return["最小のテストコードも書いて","この実装のボトルネックと改善点は？","エッジケースと失敗例を挙げて","別のアプローチと比較して"]
  return["具体例や手順でもう少し詳しく","注意点・落とし穴を3つ挙げて","次にやるべきアクションを要約して","反対視点や代替案はある？"]
 if has_code:
  return["Write minimal unit tests for this","What are the performance bottlenecks?","List edge cases and failure modes","Compare with an alternative approach"]
 return["Show a concrete example","List 3 key caveats or pitfalls","Summarize next steps in 3 bullets","Are there alternative approaches?"]

class CoreController:
 """Thread-safe child amaterasu.exe / amaterasu_qwen4.exe lifecycle manager for exclusive hot-swap (switch_model)."""
 def __init__(self,exe:Path,core_port:int,no_park:bool=False,tree:int=1,eps:float=0.0,model_mgr=None,extra_args:list[str]|None=None,is_qwen4:bool=False):
  self.exe=Path(exe);self.core_port=int(core_port);self.no_park=bool(no_park);self.tree=int(tree);self.eps=float(eps)
  self.model_mgr=model_mgr;self.extra_args=list(extra_args or[]);self.is_qwen4=bool(is_qwen4);self._lock=threading.Lock();self.proc=None
 def _build_cmd(self,cfg:dict)->list[str]:
  from amaterasu_agent.sandbox_mgr import get_engine_spec
  cfg_eng=cfg.get("engine")
  eng_name=("qwen4" if self.is_qwen4 else "qwen3.8") if cfg_eng is None else str(cfg_eng).strip().lower()
  spec=get_engine_spec(eng_name)
  cli_style=str(cfg.get("cli_style")or spec.get("cli_style")or"flag_host_port")
  want_exe=str(cfg.get("exe_name")or spec.get("exe_name")or self.exe.name)
  exe_p=self.exe
  if exe_p.name.lower()!=want_exe.lower()and(exe_p.parent/want_exe).exists():exe_p=exe_p.parent/want_exe
  if cli_style=="flag_host_port":
   cmd=[str(exe_p),str(cfg.get("model_path","")),"--host","127.0.0.1","--port",str(self.core_port)]
   if self.no_park:cmd.append("--no-park")
   ple_p=str(cfg.get("ple_path")or"").strip()
   if ple_p and"--ple"not in self.extra_args:cmd+=["--ple",ple_p]
   dp=str(cfg.get("draft_path")or"").strip()
   if dp:
    dflags=spec.get("draft_flags")or{}
    dflag=dflags.get(Path(dp).suffix.lower(),"--mtp")
    cmd+=[dflag,dp]
   if self.eps>0.0:cmd+=["--eps",str(self.eps)]
   cfg_extra=list(cfg.get("extra_args")or[])
   if cfg_extra:cmd+=cfg_extra
   elif self.extra_args:cmd+=list(self.extra_args)
   elif not self.is_qwen4 and spec.get("default_args"):cmd+=list(spec["default_args"])
   return cmd
  cmd=[str(exe_p),str(cfg.get("model_path","")),str(self.core_port)]
  if self.no_park:cmd.append("--no-park")
  dp=str(cfg.get("draft_path")or"").strip()
  if dp:cmd+=["--draft",dp]
  if cfg.get("ablate_alpha") is not None:cmd+=["--ablate-alpha",str(cfg["ablate_alpha"])]
  if self.tree!=1:cmd+=["--tree",str(self.tree)]
  if self.eps>0.0:cmd+=["--eps",str(self.eps)]
  cfg_extra=list(cfg.get("extra_args")or[])
  if cfg_extra:cmd+=cfg_extra
  elif self.extra_args and not self.is_qwen4:cmd+=list(self.extra_args)
  return cmd
 def start(self,cfg:dict|None=None)->None:
  with self._lock:
   if cfg is None and self.model_mgr is not None:_,cfg=self.model_mgr.get_active()
   if not cfg:raise RuntimeError("No active model profile configured")
   mp=Path(str(cfg.get("model_path","")))
   if not mp.exists():raise FileNotFoundError(f"Model file not found: {mp}")
   self.proc=subprocess.Popen(self._build_cmd(cfg))
 def stop(self)->None:
  with self._lock:
   if self.proc is not None and self.proc.poll()is None:
    self.proc.terminate()
    try:self.proc.wait(timeout=8)
    except Exception:self.proc.kill()
   self.proc=None
 def switch_model(self,model_id:str,wait_sec:float=90.0)->dict:
  if self.model_mgr is None:raise RuntimeError("ModelProfileManager not attached")
  prev_id,_=self.model_mgr.get_active()
  cfg=self.model_mgr.set_active(model_id)
  mp=Path(str(cfg.get("model_path","")))
  if not mp.exists():
   if prev_id in self.model_mgr.models:self.model_mgr.set_active(prev_id)
   raise FileNotFoundError(f"Model file not found: {mp}")
  self.stop()
  with self._lock:
   self.proc=subprocess.Popen(self._build_cmd(cfg))
  deadline=time.monotonic()+wait_sec;ready=False;last_st={}
  while time.monotonic()<deadline:
   if self.proc is not None and self.proc.poll()is not None:break
   try:
    with urllib.request.urlopen(f"http://127.0.0.1:{self.core_port}/v1/models",timeout=2.0)as r:
     last_st=json.loads(r.read().decode("utf-8",errors="replace")).get("amaterasu_status")or{}
     ready=True;break
   except Exception:time.sleep(0.35)
  act_now,_=self.model_mgr.get_active()
  return{"ok":ready,"active_model":act_now,"amaterasu_status":last_st}

_FILES_MAX_UPLOAD_BYTES=256*1024*1024
_FILES_MAX_PREVIEW_BYTES=2*1024*1024
_OPS_MAX_OUTPUT_CHARS=256*1024
_OPS_ALLOWED_TREES=("0","1","2","4","12","16","24","31")
_OPS_TRAIN_SCRIPTS=("distill_e4","distill_e4_rc","distill_e4_stream","distill_ubtree","distill_dflash7l","distill_dflash5l_align","distill_dflash5l_jp_angelspec","distill_dfly_jp","distill_bonsai_dflash5l","distill_loop_super")
_OPS_EVAL_SUITES={"intel10m":("run_intel10m.py","run"),"intel10m_compare":("run_intel10m.py","compare"),"aa_hard":("run_aa_hard.py","run"),"aa_hard_fetch":("run_aa_hard.py","fetch"),"aa_hard_compare":("run_aa_hard.py","compare"),"aa_bench":("run_aa_bench.py","run"),"aa_bench_compare":("run_aa_bench.py","compare")}
_OPS_PRESET_META=[
 {"id":"bench","label":"Bench","needs_core_pause":True},
 {"id":"build_exe","label":"Build (exe-only)","needs_core_pause":True},
 {"id":"build_full","label":"Build (full)","needs_core_pause":True},
 {"id":"build_qwen4_exe","label":"Build Qwen4 (exe-only)","needs_core_pause":False},
 {"id":"build_qwen4_full","label":"Build Qwen4 (exe + dll)","needs_core_pause":False},
 {"id":"qwen4_ja_train","label":"Qwen4 JA LoRA Train","needs_core_pause":True},
 {"id":"qwen4_convert","label":"Qwen4 Convert (.ama)","needs_core_pause":True},
 {"id":"qwen4_ja_eval","label":"Qwen4 JA Synergy Eval (4-way)","needs_core_pause":True},
 {"id":"train","label":"Train (distill scripts)","needs_core_pause":True},
 {"id":"eval","label":"Eval (intel10m / AA-Hard / AA-Bench)","needs_core_pause":False},
 {"id":"py_compile","label":"py_compile","needs_core_pause":False},
 {"id":"test_agent","label":"Unit Test (test_agent.py)","needs_core_pause":False},
 {"id":"git_status","label":"git status","needs_core_pause":False},
 {"id":"git_diff","label":"git diff","needs_core_pause":False},
]

def _resolve_repo_file_path(root_dir:Path,agent_dir:Path,rel_raw:str)->tuple[Path,str]:
 root=root_dir.resolve()
 rel=str(rel_raw or"").strip().replace("\\","/").lstrip("/")
 if"\x00"in rel:raise PermissionError("invalid path")
 cand=(root/rel).resolve()if rel else root
 if cand!=root and not cand.is_relative_to(root):raise PermissionError("path escapes repository root")
 dev_file=(agent_dir/"devices.json").resolve()
 if cand.name.lower()in("devices.json","devices.json.tmp")or cand==dev_file:raise PermissionError("access to restricted auth file is forbidden")
 rel_norm=""if cand==root else cand.relative_to(root).as_posix()
 return cand,rel_norm

class _OpsJobRunner:
 """Runs allowlisted preset maintenance/bench commands sequentially with live log capture."""
 def __init__(self,root_dir:Path,agent_dir:Path,core_ctrl=None,scheduler=None):
  self.root_dir=Path(root_dir).resolve();self.agent_dir=Path(agent_dir).resolve()
  self.core_ctrl=core_ctrl;self.scheduler=scheduler
  self.core_url=f"http://127.0.0.1:{getattr(core_ctrl,'core_port',18501)}/v1"
  self._lock=threading.Lock();self._jobs:dict[str,dict]={};self._order:list[str]=[]
  self._running_id:str|None=None;self._proc:subprocess.Popen|None=None;self._stop_requested=False
 def _append_log(self,job_id:str,chunk:str)->None:
  with self._lock:
   j=self._jobs.get(job_id)
   if j is None:return
   out=j["output"]+chunk
   if len(out)>_OPS_MAX_OUTPUT_CHARS:out=out[-_OPS_MAX_OUTPUT_CHARS:]
   j["output"]=out
 def _build_command(self,preset:str,params:dict)->tuple[list[str],bool]:
  p=str(preset or"").strip().lower()
  if p=="bench":
   cmd=[sys.executable,"-B",str(self.root_dir/"amaterasu_portable.py"),"bench"]
   tree=str(params.get("tree")or"").strip()
   if tree:
    if tree not in _OPS_ALLOWED_TREES:raise ValueError(f"invalid tree: {tree}")
    cmd+=["--tree",tree]
   for arg_k,flag in(("model","--model"),("draft","--draft"),("draft_fork","--draft-fork")):
    val=str(params.get(arg_k)or"").strip()
    if not val:continue
    if arg_k in("draft","draft_fork")and val.lower()=="none":cmd+=[flag,"none"]
    else:
     cand,_=_resolve_repo_file_path(self.root_dir,self.agent_dir,val)
     if not cand.exists()or not cand.is_file():raise ValueError(f"{arg_k} file not found: {val}")
     cmd+=[flag,str(cand)]
   if bool(params.get("no_park",False)):cmd.append("--no-park")
   return cmd,True
  if p=="build_exe":
   return[sys.executable,"-B",str(self.root_dir/"amaterasu_portable.py"),"build","--exe-only"],True
  if p=="build_full":
   return[sys.executable,"-B",str(self.root_dir/"amaterasu_portable.py"),"build"],True
  if p=="train":
   script=str(params.get("script")or"").strip()
   if script not in _OPS_TRAIN_SCRIPTS:raise ValueError(f"unsupported train script: {script}")
   sp=self.root_dir/"scripts"/f"{script}.py"
   if not sp.is_file():raise ValueError(f"script not found: scripts/{script}.py")
   src=sp.read_text(encoding="utf-8",errors="replace")
   cmd=[sys.executable,"-B",str(sp)]
   if bool(params.get("smoke",False)):
    if '"--smoke"'not in src:raise ValueError(f"{script} does not support --smoke")
    cmd.append("--smoke")
   steps=str(params.get("steps")or"").strip()
   if steps:
    if not steps.isdigit()or not(1<=int(steps)<=100000):raise ValueError(f"invalid steps: {steps}")
    if '"--steps"'not in src:raise ValueError(f"{script} does not support --steps")
    cmd+=["--steps",steps]
   domain=str(params.get("domain")or"").strip()
   if domain:
    if domain not in("code","jp","both"):raise ValueError(f"invalid domain: {domain}")
    if '"--domain"'not in src:raise ValueError(f"{script} does not support --domain")
    cmd+=["--domain",domain]
   return cmd,True
  if p=="eval":
   suite=str(params.get("suite")or"").strip()
   if suite not in _OPS_EVAL_SUITES:raise ValueError(f"unsupported eval suite: {suite}")
   script,sub=_OPS_EVAL_SUITES[suite]
   cmd=[sys.executable,"-B",str(self.root_dir/"amaterasu_bench"/script),sub]
   if sub=="run":
    tag=str(params.get("tag")or"").strip()or time.strftime("web-%Y%m%d-%H%M%S")
    if not re.fullmatch(r"[A-Za-z0-9._-]{1,48}",tag):raise ValueError(f"invalid tag: {tag}")
    cmd+=["--url",self.core_url,"--model","amaterasu-base","--tag",tag]
    mt=str(params.get("max_tokens")or"").strip()
    if mt:
     if not mt.isdigit()or not(16<=int(mt)<=65536):raise ValueError(f"invalid max_tokens: {mt}")
     cmd+=["--max-tokens",mt]
   return cmd,False
  if p in("build_qwen4_exe","build_qwen4_full"):
   q4=self.root_dir/"qwen4"/"qwen4_portable.py"
   if not q4.is_file():raise ValueError("qwen4/qwen4_portable.py not found")
   cmd=[sys.executable,"-B",str(q4),"build"]
   if p=="build_qwen4_exe":cmd.append("--exe-only")
   return cmd,False
  if p=="qwen4_ja_train":
   sp=self.root_dir/"qwen4"/"train_qwen4_ja_lora.py"
   if not sp.is_file():raise ValueError("qwen4/train_qwen4_ja_lora.py not found")
   cmd=[sys.executable,"-B",str(sp)]
   for k,fl,lo,hi in(("steps","--steps",1,20000),("rank","--rank",4,128),("max_ja_samples","--max-ja-samples",10,5000),("max_anchor_samples","--max-anchor-samples",0,1000),("max_seq_len","--max-seq-len",64,2048),("batch_toks","--batch-toks",8,512)):
    v=str(params.get(k)or"").strip()
    if v:
     if not v.isdigit()or not(lo<=int(v)<=hi):raise ValueError(f"invalid {k}: {v}")
     cmd+=[fl,v]
   for k,fl in(("lr","--lr"),("alpha","--alpha"),("lambda_sc","--lambda-sc"),("lambda_kl","--lambda-kl")):
    v=str(params.get(k)or"").strip()
    if v:
     try:fv=float(v)
     except Exception:raise ValueError(f"invalid {k}: {v}")
     if not(0.0<=fv<=1e4):raise ValueError(f"out-of-range {k}: {v}")
     cmd+=[fl,str(fv)]
   for k,fl in(("ama","--ama"),("ple","--ple"),("out_dir","--out-dir")):
    v=str(params.get(k)or"").strip()
    if v:
     cand,_=_resolve_repo_file_path(self.root_dir,self.agent_dir,v)
     cmd+=[fl,str(cand)]
   return cmd,True
  if p=="qwen4_convert":
   q4=self.root_dir/"qwen4"/"qwen4_portable.py"
   if not q4.is_file():raise ValueError("qwen4/qwen4_portable.py not found")
   cmd=[sys.executable,"-B",str(q4),"convert"]
   prof=str(params.get("profile")or"int4-safe").strip()
   if prof not in("fp16","fp8","int4-safe"):raise ValueError(f"invalid profile: {prof}")
   cmd+=["--profile",prof]
   nm=str(params.get("nonmoe_int4")or"").strip()
   if nm:
    if nm not in("none","gdn_sh","gdn_lm","gdn_qsa_lm","gdn_sh_lm","all","all_gr"):raise ValueError(f"invalid nonmoe_int4: {nm}")
    cmd+=["--nonmoe-int4",nm]
   if bool(params.get("skip_ple",True)):cmd.append("--skip-ple")
   for k,fl in(("lora","--lora"),("out","--out"),("gptq_dir","--gptq-dir")):
    v=str(params.get(k)or"").strip()
    if v:
     cand,_=_resolve_repo_file_path(self.root_dir,self.agent_dir,v)
     cmd+=[fl,str(cand)]
   ls=str(params.get("lora_scale")or"").strip()
   if ls:
    try:fv=float(ls)
    except Exception:raise ValueError(f"invalid lora_scale: {ls}")
    if not(0.0<=fv<=4.0):raise ValueError(f"invalid lora_scale: {ls}")
    cmd+=["--lora-scale",str(fv)]
   return cmd,True
  if p=="qwen4_ja_eval":
   sp=self.root_dir/"qwen4"/"eval_qwen4_ja_synergy.py"
   if not sp.is_file():raise ValueError("qwen4/eval_qwen4_ja_synergy.py not found")
   cmd=[sys.executable,"-B",str(sp),"--matrix"]
   for k,fl in(("base_ama","--base-ama"),("lora_ama","--lora-ama"),("ple","--ple"),("mtp","--mtp"),("out_dir","--out-dir")):
    v=str(params.get(k)or"").strip()
    if v:
     cand,_=_resolve_repo_file_path(self.root_dir,self.agent_dir,v)
     cmd+=[fl,str(cand)]
   mt=str(params.get("max_tokens")or"").strip()
   if mt:
    if not mt.isdigit()or not(32<=int(mt)<=2048):raise ValueError(f"invalid max_tokens: {mt}")
    cmd+=["--max-tokens",mt]
   tp=str(params.get("temp")or"").strip()
   if tp:
    try:fv=float(tp)
    except Exception:raise ValueError(f"invalid temp: {tp}")
    if not(0.0<=fv<=2.0):raise ValueError(f"invalid temp: {tp}")
    cmd+=["--temp",str(fv)]
   re_eff=str(params.get("reasoning_effort")or"").strip()
   if re_eff:
    if re_eff not in("off","low","high"):raise ValueError(f"invalid reasoning_effort: {re_eff}")
    cmd+=["--reasoning-effort",re_eff]
   return cmd,True
  if p=="py_compile":
   target=str(params.get("target")or"amaterasu_portable.py").strip()
   cand,_=_resolve_repo_file_path(self.root_dir,self.agent_dir,target)
   if not cand.exists()or not cand.is_file()or cand.suffix.lower()!=".py":
    raise ValueError("target must be an existing .py file")
   return[sys.executable,"-B","-m","py_compile",str(cand)],False
  if p=="test_agent":
   return[sys.executable,"-B","-m","unittest","amaterasu_agent/test_agent.py"],False
  if p=="git_status":
   return["git","status","-sb"],False
  if p=="git_diff":
   target=str(params.get("target")or"").strip()
   if not target:return["git","diff","--stat"],False
   _,rel_norm=_resolve_repo_file_path(self.root_dir,self.agent_dir,target)
   return["git","diff","--",rel_norm],False
  raise ValueError(f"unsupported preset: {preset}")
 def start_job(self,preset:str,params:dict|None=None)->dict:
  cmd,needs_pause=self._build_command(preset,params or{})
  with self._lock:
   if self._running_id is not None:raise RuntimeError("another job is already running")
   job_id=f"job_{int(time.time()*1000)}_{len(self._order)+1}"
   rec={"id":job_id,"preset":str(preset),"cmd":cmd,"needs_core_pause":needs_pause,"status":"running","returncode":None,"started_at":time.time(),"finished_at":None,"output":f"$ {' '.join(cmd)}\n"}
   self._jobs[job_id]=rec;self._order.append(job_id)
   while len(self._order)>20:
    old_id=self._order.pop(0)
    if old_id!=job_id:self._jobs.pop(old_id,None)
   self._running_id=job_id;self._stop_requested=False
   snap=dict(rec)
  def _worker():
   paused_core=False;rc=-1;proc=None
   try:
    if needs_pause and self.core_ctrl is not None:
     self._append_log(job_id,"[ops] Stopping resident Core to free VRAM/file locks...\n")
     try:self.core_ctrl.stop();paused_core=True
     except Exception as e:self._append_log(job_id,f"[ops] Warning: core stop error: {e}\n")
    env=dict(os.environ);env["PYTHONUNBUFFERED"]="1";env["PYTHONIOENCODING"]="utf-8"
    proc=subprocess.Popen(cmd,cwd=str(self.root_dir),stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding="utf-8",errors="replace",bufsize=1,env=env)
    with self._lock:self._proc=proc
    if proc.stdout is not None:
     for line in proc.stdout:self._append_log(job_id,line)
    rc=proc.wait()
   except Exception as e:
    self._append_log(job_id,f"\n[ops] Error: {e}\n")
   finally:
    if paused_core and self.core_ctrl is not None:
     self._append_log(job_id,"[ops] Restarting resident Core...\n")
     try:self.core_ctrl.start();self._append_log(job_id,"[ops] Resident Core restarted.\n")
     except Exception as e:self._append_log(job_id,f"[ops] Core restart failed: {e}\n")
    with self._lock:
     st="stopped"if self._stop_requested else("succeeded"if rc==0 else"failed")
     j=self._jobs.get(job_id)
     if j is not None:
      j["status"]=st;j["returncode"]=rc;j["finished_at"]=time.time()
     self._running_id=None;self._proc=None;self._stop_requested=False
  threading.Thread(target=_worker,daemon=True).start()
  return snap
 def stop_job(self,job_id:str|None=None)->dict:
  with self._lock:
   rid=self._running_id;proc=self._proc
   if not rid or proc is None:return{"ok":True,"stopped":False,"reason":"no running job"}
   if job_id and job_id!=rid:return{"ok":False,"stopped":False,"reason":"job_id is not currently running","running_job_id":rid}
   self._stop_requested=True;pid=proc.pid
  try:
   if os.name=="nt":subprocess.run(["taskkill","/F","/T","/PID",str(pid)],capture_output=True,timeout=5,check=False)
   else:proc.terminate()
  except Exception:
   try:proc.kill()
   except Exception:pass
  return{"ok":True,"stopped":True,"job_id":rid}
 def list_jobs(self)->dict:
  with self._lock:
   jobs=[{"id":self._jobs[jid]["id"],"preset":self._jobs[jid]["preset"],"status":self._jobs[jid]["status"],"returncode":self._jobs[jid]["returncode"],"started_at":self._jobs[jid]["started_at"],"finished_at":self._jobs[jid]["finished_at"]}for jid in reversed(self._order)if jid in self._jobs]
   return{"running_job_id":self._running_id,"presets":_OPS_PRESET_META,"jobs":jobs}
 def get_job(self,job_id:str)->dict|None:
  with self._lock:
   j=self._jobs.get(job_id)
   return dict(j)if j is not None else None
 def close(self)->None:
  self.stop_job()

_FILES_UI_HTML=r"""<!doctype html>
<html lang="ja">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>AMATERASU File Explorer</title>
<style>
:root{color-scheme:dark;--bg:#0d1117;--panel:#161b22;--border:#30363d;--text:#e6edf3;--muted:#8b949e;--accent:#58a6ff;--ok:#3fb950;--danger:#f85149}
*{box-sizing:border-box}
body{margin:0;font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;background:var(--bg);color:var(--text);font-size:14px}
header{display:flex;flex-wrap:wrap;gap:8px;align-items:center;justify-content:space-between;padding:12px 16px;background:var(--panel);border-bottom:1px solid var(--border)}
header h1{margin:0;font-size:16px;font-weight:600}
.auth-bar{display:flex;gap:8px;align-items:center;flex-wrap:wrap}
input,textarea,button{font:inherit;color:var(--text);background:#0d1117;border:1px solid var(--border);border-radius:6px;padding:6px 10px}
button{cursor:pointer;background:#21262d}
button:hover{border-color:var(--accent)}
button.primary{background:#1f6feb;border-color:#388bfd;color:#fff}
button.danger{border-color:#6e2c2c;color:#ff7b72}
main{max-width:1200px;margin:0 auto;padding:16px;display:flex;flex-direction:column;gap:12px}
.toolbar{display:flex;flex-wrap:wrap;gap:8px;align-items:center;background:var(--panel);padding:10px 12px;border:1px solid var(--border);border-radius:8px}
.crumbs{display:flex;flex-wrap:wrap;gap:4px;align-items:center;flex:1;min-width:200px}
.crumbs a{color:var(--accent);text-decoration:none;cursor:pointer}
.status{font-size:12px;color:var(--muted);min-height:18px}
.status.err{color:var(--danger)}
.status.ok{color:var(--ok)}
.grid{display:grid;grid-template-columns:1fr;gap:12px}
@media(min-width:900px){.grid.with-editor{grid-template-columns:1.1fr 1fr}}
.card{background:var(--panel);border:1px solid var(--border);border-radius:8px;overflow:hidden}
table{width:100%;border-collapse:collapse}
th,td{padding:8px 10px;border-bottom:1px solid var(--border);text-align:left;vertical-align:middle}
th{font-size:12px;color:var(--muted);font-weight:600}
tr:hover td{background:#1c2128}
.name-link{color:var(--accent);cursor:pointer;text-decoration:none;word-break:break-all}
.dir-link{color:#d2a8ff;font-weight:600}
.actions{display:flex;gap:6px;justify-content:flex-end;white-space:nowrap}
.editor-head{display:flex;justify-content:space-between;align-items:center;gap:8px;padding:10px 12px;border-bottom:1px solid var(--border);flex-wrap:wrap}
.editor-body{padding:12px;display:flex;flex-direction:column;gap:10px}
.search-bar{display:flex;gap:6px;align-items:center;flex-wrap:wrap}
.dirty{color:#d29922;font-size:12px;font-weight:600}
.ops-card{margin-top:12px;padding:12px}
.ops-bar{display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin-bottom:10px}
.ops-bar select,.ops-bar label{font-size:13px}
.badge{display:inline-block;padding:2px 8px;border-radius:12px;font-size:12px;border:1px solid var(--border);color:var(--muted)}
.badge.running{color:#58a6ff;border-color:#388bfd}
.badge.succeeded{color:var(--ok);border-color:#2ea043}
.badge.failed,.badge.stopped{color:var(--danger);border-color:#f85149}
pre.ops-log{margin:0;background:#010409;border:1px solid var(--border);border-radius:6px;padding:10px;min-height:200px;max-height:420px;overflow:auto;font-family:ui-monospace,SFMono-Regular,Consolas,monospace;font-size:12px;line-height:1.45;white-space:pre-wrap;word-break:break-word}
textarea{width:100%;min-height:420px;font-family:ui-monospace,SFMono-Regular,Consolas,monospace;font-size:13px;line-height:1.45;resize:vertical}
.hidden{display:none!important}
</style>
</head><body>
<header>
<h1>AMATERASU File Explorer</h1>
<div class="auth-bar">
<input id="tok" type="password" placeholder="Bearer Token (amt_...)" size="34" autocomplete="off">
<button class="primary" id="btnConnect">接続</button>
<button id="btnLogout" class="hidden">ログアウト</button>
</div>
</header>
<main>
<div id="status" class="status">Bearer トークンを入力して「接続」を押してください。</div>
<div id="workspace" class="hidden">
<div class="toolbar">
<div class="crumbs" id="crumbs"></div>
<button id="btnUp">上の階層</button>
<button id="btnRefresh">更新</button>
<button id="btnMkdir">新規フォルダ</button>
<button id="btnNewFile">新規ファイル</button>
<label style="cursor:pointer;border:1px solid var(--border);border-radius:6px;padding:6px 10px;background:#21262d">
アップロード<input id="fileInput" type="file" multiple class="hidden">
</label>
</div>
<div id="grid" class="grid" style="margin-top:12px">
<div class="card">
<table>
<thead><tr><th>名前</th><th>サイズ</th><th>更新日時</th><th style="text-align:right">操作</th></tr></thead>
<tbody id="tbody"></tbody>
</table>
</div>
<div id="editorCard" class="card hidden">
<div class="editor-head">
<div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap">
<strong id="edPath" style="word-break:break-all"></strong>
<span id="edDirty" class="dirty hidden">● 未保存</span>
</div>
<div style="display:flex;gap:6px;flex-wrap:wrap">
<button id="btnEdCheck" class="hidden">構文チェック</button>
<button id="btnEdDl">DL</button>
<button id="btnEdSave" class="primary">保存 (Ctrl+S)</button>
<button id="btnEdClose">閉じる</button>
</div>
</div>
<div class="editor-body">
<div class="search-bar">
<input id="edSearch" type="text" placeholder="ファイル内検索..." size="22">
<button id="btnEdFind">次を検索</button>
<span id="edFindCount" class="status"></span>
</div>
<div id="edNote" class="status"></div>
<textarea id="edText" spellcheck="false"></textarea>
</div>
</div>
</div>
<div class="card ops-card">
<div class="ops-bar">
<strong>Ops / Bench &amp; Build Runner</strong>
<span id="opsBadge" class="badge">idle</span>
<select id="opsJobSel" style="min-width:180px"></select>
</div>
<div class="ops-bar">
<label>tree:
<select id="opsTree">
<option value="">default</option><option value="0">0</option><option value="1">1</option><option value="2">2</option><option value="4">4</option><option value="12">12</option><option value="16" selected>16</option><option value="24">24</option><option value="31">31</option>
</select>
</label>
<label><input id="opsDraftForkNone" type="checkbox"> --draft-fork none</label>
<button id="btnRunBench" class="primary">⚡ Bench 実行</button>
<button id="btnRunBuildExe">🔨 Build (exe-only)</button>
<button id="btnRunBuildFull">🔨 Build (full)</button>
<span style="width:100%"></span>
    <label>学習:
     <select id="opsTrainScript">
      <option>distill_e4</option><option>distill_e4_rc</option><option>distill_e4_stream</option><option>distill_ubtree</option><option>distill_dflash7l</option><option>distill_dflash5l_align</option><option>distill_dflash5l_jp_angelspec</option><option>distill_dfly_jp</option><option>distill_bonsai_dflash5l</option><option>distill_loop_super</option>
     </select>
    </label>
    <label>steps:<input id="opsTrainSteps" type="number" min="1" style="width:80px" placeholder="default"></label>
    <label>domain:<select id="opsTrainDomain"><option value="">default</option><option>code</option><option>jp</option><option>both</option></select></label>
    <label><input id="opsTrainSmoke" type="checkbox"> --smoke</label>
    <button id="btnRunTrain" class="primary">🎓 学習実行</button>
    <span style="width:100%"></span>
    <label>評価:
     <select id="opsEvalSuite">
      <option value="intel10m">intel10m (run)</option><option value="intel10m_compare">intel10m compare</option><option value="aa_hard">AA-Hard (run)</option><option value="aa_hard_fetch">AA-Hard fetch datasets</option><option value="aa_hard_compare">AA-Hard compare</option><option value="aa_bench">AA-Bench (run)</option><option value="aa_bench_compare">AA-Bench compare</option>
     </select>
    </label>
    <label>tag:<input id="opsEvalTag" type="text" size="14" placeholder="auto"></label>
    <label>max_tokens:<input id="opsEvalMaxTok" type="number" min="16" style="width:90px" placeholder="default"></label>
    <button id="btnRunEval" class="primary">📊 評価実行</button>
    <span style="width:100%"></span>
    <button id="btnRunBuildQ4Exe">Build Qwen4 (exe-only)</button>
    <button id="btnRunBuildQ4Full">Build Qwen4 (exe+dll)</button>
    <button id="btnRunTest">🧪 Unit Test</button>
<button id="btnRunPyCompile">✅ py_compile</button>
<button id="btnRunGitStatus">📋 git status</button>
<button id="btnRunGitDiff">git diff</button>
<button id="btnStopJob" class="danger">⏹ 停止</button>
</div>
<pre id="opsLog" class="ops-log">ジョブ未実行</pre>
</div>
</div>
</main>
<script>
(()=>{
const KEY="amaterasu_files_token";
let curPath="";
let curFile=null;
let curJobId=null;
let opsTimer=null;
let findIdx=0;
const $=id=>document.getElementById(id);
const setStatus=(msg,cls="")=>{const s=$("status");s.textContent=msg;s.className="status"+(cls?" "+cls:"");};
const getTok=()=>sessionStorage.getItem(KEY)||"";
async function apiFetch(url,opts={}){
const tok=getTok();
if(!tok)throw new Error("トークンが未入力です");
const headers=Object.assign({},opts.headers||{},{Authorization:"Bearer "+tok});
const res=await fetch(url,Object.assign({},opts,{headers}));
if(res.status===401){sessionStorage.removeItem(KEY);$("workspace").classList.add("hidden");$("btnLogout").classList.add("hidden");throw new Error("認証に失敗しました (401)");}
return res;
}
function fmtSize(n,isDir){if(isDir)return"-";if(n<1024)return n+" B";if(n<1048576)return(n/1024).toFixed(1)+" KB";if(n<1073741824)return(n/1048576).toFixed(1)+" MB";return(n/1073741824).toFixed(2)+" GB";}
function fmtTime(t){if(!t)return"-";return new Date(t*1000).toLocaleString();}
function renderCrumbs(p){
const c=$("crumbs");c.innerHTML="";
const add=(label,target)=>{const a=document.createElement("a");a.textContent=label;a.onclick=()=>loadDir(target);c.appendChild(a);};
add("amaterasu","");
if(!p)return;
const parts=p.split("/").filter(Boolean);
let acc="";
for(const part of parts){acc=acc?acc+"/"+part:part;c.appendChild(document.createTextNode(" / "));add(part,acc);}
}
async function loadDir(path){
try{
setStatus("読み込み中...");
const r=await apiFetch("/v1/files?path="+encodeURIComponent(path||""));
const d=await r.json();
if(!r.ok)throw new Error(d.error||"読み込み失敗");
curPath=d.path||"";
$("workspace").classList.remove("hidden");
$("btnLogout").classList.remove("hidden");
renderCrumbs(curPath);
const tb=$("tbody");tb.innerHTML="";
for(const e of (d.entries||[])){
const tr=document.createElement("tr");
const tdN=document.createElement("td");
const a=document.createElement("a");
a.className="name-link"+(e.is_dir?" dir-link":"");
a.textContent=(e.is_dir?"📁 ":"📄 ")+e.name;
a.onclick=()=>e.is_dir?loadDir(e.path):openFile(e.path);
tdN.appendChild(a);
const tdS=document.createElement("td");tdS.textContent=fmtSize(e.size,e.is_dir);
const tdT=document.createElement("td");tdT.textContent=fmtTime(e.mtime);
const tdA=document.createElement("td");tdA.className="actions";
if(!e.is_dir){
const bD=document.createElement("button");bD.textContent="DL";bD.onclick=()=>downloadFile(e.path,e.name);tdA.appendChild(bD);
}
const bX=document.createElement("button");bX.textContent="削除";bX.className="danger";bX.onclick=()=>delPath(e.path,e.is_dir);tdA.appendChild(bX);
tr.append(tdN,tdS,tdT,tdA);tb.appendChild(tr);
}
setStatus("接続済み: /"+curPath,"ok");
}catch(err){setStatus(err.message,"err");}
}
async function openFile(path){
try{
setStatus("ファイル取得中: "+path);
const r=await apiFetch("/v1/files?path="+encodeURIComponent(path));
const d=await r.json();
if(!r.ok)throw new Error(d.error||"取得失敗");
curFile=d;
findIdx=0;
$("edDirty").classList.add("hidden");
$("edFindCount").textContent="";
$("editorCard").classList.remove("hidden");
$("grid").classList.add("with-editor");
$("edPath").textContent=d.path;
$("btnEdCheck").classList.toggle("hidden",!(d.name||"").toLowerCase().endsWith(".py"));
if(d.is_binary){
$("edText").classList.add("hidden");$("btnEdSave").classList.add("hidden");
$("edNote").textContent="バイナリファイルのためプレビューできません。「DL」からダウンロードしてください。";
}else if(d.truncated){
$("edText").classList.remove("hidden");$("edText").value=d.content||"";$("edText").readOnly=true;$("btnEdSave").classList.add("hidden");
$("edNote").textContent="ファイルサイズが大きいため先頭のみ表示しています（読み取り専用）。";
}else{
$("edText").classList.remove("hidden");$("edText").readOnly=false;$("edText").value=d.content||"";$("btnEdSave").classList.remove("hidden");
$("edNote").textContent="サイズ: "+fmtSize(d.size,false);
}
setStatus("表示中: "+d.path,"ok");
}catch(err){setStatus(err.message,"err");}
}
async function downloadFile(path,name){
try{
setStatus("ダウンロード中: "+path);
const r=await apiFetch("/v1/files/raw?path="+encodeURIComponent(path)+"&download=1");
if(!r.ok){const t=await r.text();throw new Error(t||"ダウンロード失敗");}
const blob=await r.blob();
const u=URL.createObjectURL(blob);
const a=document.createElement("a");a.href=u;a.download=name||path.split("/").pop()||"download";
document.body.appendChild(a);a.click();a.remove();
setTimeout(()=>URL.revokeObjectURL(u),1000);
setStatus("ダウンロード完了: "+path,"ok");
}catch(err){setStatus(err.message,"err");}
}
async function saveEditor(){
if(!curFile||$("edText").readOnly)return;
try{
const r=await apiFetch("/v1/files/write",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({path:curFile.path,content:$("edText").value})});
const d=await r.json();
if(!r.ok)throw new Error(d.error||"保存失敗");
$("edDirty").classList.add("hidden");
setStatus("保存しました: "+d.path,"ok");
await loadDir(curPath);
}catch(err){setStatus(err.message,"err");}
}
function findInEditor(){
const q=$("edSearch").value;
const ta=$("edText");
const txt=ta.value||"";
if(!q){$("edFindCount").textContent="";return;}
const loTxt=txt.toLowerCase(),loQ=q.toLowerCase();
const hits=[];let pos=0;
while((pos=loTxt.indexOf(loQ,pos))!==-1){hits.push(pos);pos+=Math.max(1,loQ.length);}
$("edFindCount").textContent=hits.length?hits.length+"件":"0件";
if(!hits.length)return;
if(findIdx>=hits.length)findIdx=0;
const start=hits[findIdx];
findIdx=(findIdx+1)%hits.length;
ta.focus();
ta.setSelectionRange(start,start+q.length);
}
function renderJob(j){
if(!j)return;
const b=$("opsBadge");
b.textContent=j.status+(j.returncode!==null&&j.returncode!==undefined?" (rc="+j.returncode+")":"");
b.className="badge "+j.status;
const logEl=$("opsLog");
const atBottom=logEl.scrollTop+logEl.clientHeight>=logEl.scrollHeight-24;
logEl.textContent=j.output||"";
if(atBottom||j.status==="running")logEl.scrollTop=logEl.scrollHeight;
}
async function loadJobs(selectId){
try{
const r=await apiFetch("/v1/ops/jobs");
const d=await r.json();
if(!r.ok)return;
const sel=$("opsJobSel");sel.innerHTML="";
for(const j of (d.jobs||[])){
const o=document.createElement("option");
o.value=j.id;
o.textContent=j.preset+" ["+j.status+"] "+j.id;
sel.appendChild(o);
}
const targetId=selectId||curJobId||d.running_job_id||((d.jobs&&d.jobs[0])?d.jobs[0].id:null);
if(targetId){sel.value=targetId;await pollJob(targetId);}
}catch(_e){}
}
async function pollJob(jobId){
if(!jobId)return;
curJobId=jobId;
try{
const r=await apiFetch("/v1/ops/jobs/"+encodeURIComponent(jobId));
const d=await r.json();
if(!r.ok)return;
renderJob(d);
if(opsTimer){clearTimeout(opsTimer);opsTimer=null;}
if(d.status==="running"){opsTimer=setTimeout(()=>pollJob(jobId),1200);}
else{
const sel=$("opsJobSel");
for(const opt of sel.options){if(opt.value===jobId)opt.textContent=d.preset+" ["+d.status+"] "+d.id;}
}
}catch(_e){}
}
async function runOps(preset,extra={}){
try{
setStatus("ジョブ開始中: "+preset);
const body=Object.assign({preset},extra);
const r=await apiFetch("/v1/ops/run",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(body)});
const d=await r.json();
if(!r.ok)throw new Error(d.error||"実行失敗");
curJobId=d.job.id;
renderJob(d.job);
await loadJobs(curJobId);
setStatus("ジョブ実行中: "+preset,"ok");
}catch(err){setStatus(err.message,"err");}
}
async function stopOps(){
try{
const r=await apiFetch("/v1/ops/stop",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({job_id:curJobId})});
const d=await r.json();
if(!r.ok)throw new Error(d.error||"停止失敗");
setStatus(d.stopped?"停止要求を送信しました":"実行中のジョブはありません","ok");
if(curJobId)await pollJob(curJobId);
}catch(err){setStatus(err.message,"err");}
}
async function delPath(path,isDir){
if(!confirm((isDir?"空フォルダ ":"ファイル ")+path+" を削除しますか？"))return;
try{
const r=await apiFetch("/v1/files?path="+encodeURIComponent(path),{method:"DELETE"});
const d=await r.json();
if(!r.ok)throw new Error(d.error||"削除失敗");
if(curFile&&curFile.path===path){$("editorCard").classList.add("hidden");$("grid").classList.remove("with-editor");curFile=null;}
setStatus("削除しました: "+path,"ok");
await loadDir(curPath);
}catch(err){setStatus(err.message,"err");}
}
$("btnConnect").onclick=()=>{const t=$("tok").value.trim();if(!t){setStatus("トークンを入力してください","err");return;}sessionStorage.setItem(KEY,t);$("tok").value="";loadDir(curPath).then(()=>loadJobs());};
$("btnLogout").onclick=()=>{sessionStorage.removeItem(KEY);if(opsTimer){clearTimeout(opsTimer);opsTimer=null;}$("workspace").classList.add("hidden");$("btnLogout").classList.add("hidden");setStatus("ログアウトしました");};
$("btnRefresh").onclick=()=>loadDir(curPath);
$("btnUp").onclick=()=>{if(!curPath)return;const p=curPath.includes("/")?curPath.slice(0,curPath.lastIndexOf("/")):"";loadDir(p);};
$("btnMkdir").onclick=async()=>{
const nm=prompt("新しいフォルダ名を入力してください");if(!nm)return;
const target=curPath?curPath+"/"+nm.replace(/^\/+/,""):nm.replace(/^\/+/,"");
try{
const r=await apiFetch("/v1/files/write",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({path:target,mkdir:true})});
const d=await r.json();if(!r.ok)throw new Error(d.error||"作成失敗");
await loadDir(curPath);
}catch(err){setStatus(err.message,"err");}
};
$("btnNewFile").onclick=async()=>{
const nm=prompt("新しいファイル名を入力してください");if(!nm)return;
const target=curPath?curPath+"/"+nm.replace(/^\/+/,""):nm.replace(/^\/+/,"");
try{
const r=await apiFetch("/v1/files/write",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({path:target,content:""})});
const d=await r.json();if(!r.ok)throw new Error(d.error||"作成失敗");
await loadDir(curPath);await openFile(d.path);
}catch(err){setStatus(err.message,"err");}
};
$("fileInput").onchange=async(ev)=>{
const files=Array.from(ev.target.files||[]);ev.target.value="";
for(const f of files){
const target=curPath?curPath+"/"+f.name:f.name;
try{
setStatus("アップロード中: "+target);
const r=await apiFetch("/v1/files/upload?path="+encodeURIComponent(target),{method:"POST",headers:{"Content-Type":"application/octet-stream"},body:f});
const d=await r.json();if(!r.ok)throw new Error(d.error||"アップロード失敗");
}catch(err){setStatus(err.message,"err");return;}
}
if(files.length){setStatus("アップロード完了 ("+files.length+"件)","ok");await loadDir(curPath);}
};
$("edText").addEventListener("input",()=>{$("edDirty").classList.remove("hidden");});
$("edText").addEventListener("keydown",(e)=>{if((e.ctrlKey||e.metaKey)&&e.key.toLowerCase()==="s"){e.preventDefault();saveEditor();}});
$("edSearch").addEventListener("input",()=>{findIdx=0;});
$("edSearch").addEventListener("keydown",(e)=>{if(e.key==="Enter"){e.preventDefault();findInEditor();}});
$("btnEdFind").onclick=findInEditor;
$("btnEdCheck").onclick=()=>curFile&&runOps("py_compile",{target:curFile.path});
$("btnEdSave").onclick=saveEditor;
$("btnEdDl").onclick=()=>curFile&&downloadFile(curFile.path,curFile.name);
$("btnEdClose").onclick=()=>{$("editorCard").classList.add("hidden");$("grid").classList.remove("with-editor");curFile=null;};
$("opsJobSel").onchange=()=>pollJob($("opsJobSel").value);
$("btnRunBench").onclick=()=>{const extra={tree:$("opsTree").value};if($("opsDraftForkNone").checked)extra.draft_fork="none";runOps("bench",extra);};
$("btnRunBuildExe").onclick=()=>runOps("build_exe");
$("btnRunBuildFull").onclick=()=>runOps("build_full");
$("btnRunBuildQ4Exe").onclick=()=>runOps("build_qwen4_exe");
$("btnRunTrain").onclick=()=>{if(!confirm("学習中は常駐 Core を停止します。実行しますか？"))return;const ex={script:$("opsTrainScript").value,smoke:$("opsTrainSmoke").checked};if($("opsTrainSteps").value)ex.steps=$("opsTrainSteps").value;if($("opsTrainDomain").value)ex.domain=$("opsTrainDomain").value;runOps("train",ex);};
$("btnRunEval").onclick=()=>{const ex={suite:$("opsEvalSuite").value};if($("opsEvalTag").value)ex.tag=$("opsEvalTag").value;if($("opsEvalMaxTok").value)ex.max_tokens=$("opsEvalMaxTok").value;runOps("eval",ex);};
$("btnRunBuildQ4Full").onclick=()=>runOps("build_qwen4_full");
$("btnRunTest").onclick=()=>runOps("test_agent");
$("btnRunPyCompile").onclick=()=>{const t=(curFile&&curFile.name&&curFile.name.toLowerCase().endsWith(".py"))?curFile.path:"amaterasu_portable.py";runOps("py_compile",{target:t});};
$("btnRunGitStatus").onclick=()=>runOps("git_status");
$("btnRunGitDiff").onclick=()=>{const extra=(curFile&&curFile.path)?{target:curFile.path}:{};runOps("git_diff",extra);};
$("btnStopJob").onclick=stopOps;
if(getTok())loadDir("").then(()=>loadJobs());
})();
</script>
</body>
</html>
"""

def run_cockpit_gateway(public_port:int,core_port:int,auth_token:str|None,default_smart:str="off",enable_mcp:bool=False,mcp_config:str|None=None,enable_router:bool=False,idle_park_sec:float=0.0,rem_distill_cb=None,default_compute_mode:str="auto",core_ctrl=None,data_dir:Path|None=None,prewarm_mode_default:str="prefix",files_root_dir:Path|None=None,on_server_ready=None):
 import mimetypes
 from urllib.parse import quote,unquote,parse_qs,urlparse
 files_root=(Path(files_root_dir)if files_root_dir else ROOT_DIR).resolve()
 pm_init=str(prewarm_mode_default or"prefix").strip().lower()
 rt_cfg={"compute_mode":default_compute_mode if default_compute_mode in("auto","fast","balanced","deep","off")else"auto","prewarm_mode":pm_init if pm_init in("off","prefix","ghost")else"prefix"}
 if str(ROOT_DIR)not in sys.path:sys.path.insert(0,str(ROOT_DIR))
 from amaterasu_agent import McpHub,CodeSandbox,System1Router,ResidentManager,SessionStore,TemporalMemoryKG,DeviceAuthManager,SandboxManager,ModelProfileManager,GpuScheduler,MemoryTierCoordinator,CodingHarness,TaskQueueManager,AutomationScheduler,pin_system1_cpu,select_best_of_k
 agent_dir=(Path(data_dir)if data_dir else USER_DATA_DIR)/"agent"
 agent_dir.mkdir(parents=True,exist_ok=True)
 mcp_hub=McpHub(ROOT_DIR,agent_dir,mcp_config)
 mcp_sandbox=CodeSandbox(mcp_hub)
 s1_router=System1Router(agent_dir/"system1.db")
 session_store=SessionStore(agent_dir/"sessions.db")
 memory_kg=TemporalMemoryKG(agent_dir/"memory_kg.db")
 mcp_hub.attach_memory(memory_kg,session_store)
 auth_mgr=DeviceAuthManager(agent_dir,env_token=auth_token)
 sandbox_mgr=SandboxManager(agent_dir,host_allowlist=[ROOT_DIR])
 model_mgr=core_ctrl.model_mgr if(core_ctrl is not None and getattr(core_ctrl,"model_mgr",None)is not None)else ModelProfileManager(agent_dir,MODELS_DIR)
 memory_tiers=MemoryTierCoordinator(sandbox_mgr)
 scheduler=GpuScheduler()
 cb=f"http://127.0.0.1:{core_port}"
 resident=ResidentManager(cb,session_store=session_store,idle_park_sec=idle_park_sec,memory_kg=memory_kg,rem_distill_cb=rem_distill_cb)
 resident.start()
 harness=CodingHarness(sandbox_mgr,cb,scheduler,resident=resident,mcp_hub=mcp_hub,memory_tiers=memory_tiers)
 task_queue=TaskQueueManager(agent_dir,harness,resident=resident,scheduler=scheduler)
 automations=AutomationScheduler(agent_dir,task_queue,poll_sec=5.0)
 automations.start()
 ops_runner=_OpsJobRunner(files_root,agent_dir,core_ctrl=core_ctrl,scheduler=scheduler)
 cpu_pin=pin_system1_cpu()if enable_router else{"applied":False,"mask":None,"cpus":os.cpu_count()or 0}
 cockpit_dir=(ROOT_DIR/"cockpit").resolve()
 typing_seq_lock=threading.Lock();typing_seq={}
 def _core_post(path:str,data,timeout:float=30.0):
  b=data if isinstance(data,(bytes,bytearray))else json.dumps(data,ensure_ascii=False).encode("utf-8")
  with urllib.request.urlopen(urllib.request.Request(f"{cb}{path}",data=b,headers={"Content-Type":"application/json"},method="POST"),timeout=timeout)as r:
   return r.status,json.loads(r.read().decode("utf-8",errors="replace"))
 def _abort_p3():
  try:_core_post("/v1/chat/prewarm_abort",b"{}",0.4)
  except Exception:pass
 class H(BaseHTTPRequestHandler):
  def log_message(self,*a):pass
  def _cors(self):
   for k,v in(("Access-Control-Allow-Origin","*"),("Access-Control-Allow-Headers","Authorization, Content-Type, X-Sandbox-Id"),("Access-Control-Allow-Methods","GET, POST, DELETE, OPTIONS")):self.send_header(k,v)
  def _json(self,code:int,obj:dict):b=json.dumps(obj,ensure_ascii=False).encode("utf-8");self.send_response(code);self._cors();self.send_header("Content-Type","application/json; charset=utf-8");self.send_header("Content-Length",str(len(b)));self.end_headers();self.wfile.write(b)
  def _auth(self)->tuple[dict,str]|None:
   dev=auth_mgr.authenticate(self.headers.get("Authorization"))
   if dev is None:self._json(401,{"error":"unauthorized"});return None
   try:sb_id=auth_mgr.authorize_sandbox(dev,self.headers.get("X-Sandbox-Id"))
   except PermissionError as e:self._json(403,{"error":str(e)});return None
   return dev,sb_id
  def _admin(self,dev:dict)->bool:
   try:auth_mgr.require_admin(dev);return True
   except PermissionError as e:self._json(403,{"error":str(e)});return False
  def _require_file_admin(self,dev:dict)->bool:
   if not self._admin(dev):return False
   if not bool(dev.get("allow_host_repo",False)):self._json(403,{"error":"allow_host_repo required"});return False
   return True
  def _file_target(self,dev:dict,rel_q:str):
   if not self._require_file_admin(dev):return None
   try:return _resolve_repo_file_path(files_root,agent_dir,rel_q)
   except PermissionError as e:self._json(403,{"error":str(e)});return None
  def _jbody(self,rb:bytes,strict:bool=False):
   try:return json.loads(rb.decode("utf-8",errors="replace"))
   except Exception:
    if strict:self._json(400,{"error":"invalid json"});return None
    return{}
  def _sse_start(self):self.send_response(200);self._cors();self.send_header("Content-Type","text/event-stream; charset=utf-8");self.send_header("Cache-Control","no-cache");self.send_header("X-Accel-Buffering","no");self.end_headers()
  def _sse_obj(self,obj:dict):self.wfile.write(f"data: {json.dumps(obj,ensure_ascii=False)}\n\n".encode("utf-8"))
  def _emit_chat_sse(self,text:str,fin:str,out_st:dict,mem_recall:dict,raw_last_user:str,session_id,sb_id:str,rec_meta:dict,audit_meta:dict):
   self._sse_start()
   if mem_recall.get("hits"):self._sse_obj({"amaterasu_memory_hits":{"hits":mem_recall["hits"],"recall_ms":mem_recall["recall_ms"]}})
   for i in range(0,len(text),512):self._sse_obj({"choices":[{"index":0,"delta":{"content":text[i:i+512]}}]})
   self._sse_obj({"choices":[{"index":0,"delta":{},"finish_reason":fin or"stop"}],"amaterasu_stats":out_st})
   self._sse_obj({"amaterasu_followups":_build_followups(raw_last_user,text)})
   self.wfile.write(b"data: [DONE]\n\n");self.wfile.flush()
   if session_id:
    session_store.record_turn(str(session_id),raw_last_user,text,meta=rec_meta,sandbox_id=sb_id)
    memory_tiers.archive_turn(sb_id,str(session_id),raw_last_user,text)
   session_store.log_audit("chat",audit_meta,session_id=str(session_id)if session_id else None)
  def _serve_static(self,req_path:str)->bool:
   if req_path.startswith("/v1/")or req_path=="/v1":return False
   if req_path in("/files","/files/"):
    hb=_FILES_UI_HTML.encode("utf-8")
    self.send_response(200);self._cors();self.send_header("Content-Type","text/html; charset=utf-8");self.send_header("Cache-Control","no-store");self.send_header("Content-Length",str(len(hb)));self.end_headers();self.wfile.write(hb);return True
   rel="index.html"if req_path in("/","")else req_path.lstrip("/")
   if not cockpit_dir.exists():
    if req_path in("/","/index.html"):
     html=f"<!doctype html><html><meta charset='utf-8'><title>AMATERASU Cockpit Gateway</title><body style='font-family:sans-serif;background:#0e1116;color:#e6edf3;padding:24px'><h2>AMATERASU Platform &amp; Cockpit v1</h2><p>Gateway running on port {public_port}. Place built PWA assets in <code>cockpit/</code>.</p><p><a href='/files' style='color:#58a6ff'>Open File Explorer (/files)</a></p></body></html>".encode("utf-8")
     self.send_response(200);self._cors();self.send_header("Content-Type","text/html; charset=utf-8");self.send_header("Content-Length",str(len(html)));self.end_headers();self.wfile.write(html);return True
    return False
   cand=(cockpit_dir/rel).resolve()
   if cand!=cockpit_dir and not cand.is_relative_to(cockpit_dir):self._json(403,{"error":"forbidden"});return True
   if not cand.exists()or not cand.is_file():
    if "."not in Path(rel).name and(cockpit_dir/"index.html").exists():cand=(cockpit_dir/"index.html").resolve()
    else:return False
   mt,_=mimetypes.guess_type(str(cand))
   if cand.suffix==".webmanifest":mt="application/manifest+json"
   data=cand.read_bytes();self.send_response(200);self._cors();self.send_header("Content-Type",(mt or"application/octet-stream"));self.send_header("Content-Length",str(len(data)));self.end_headers();self.wfile.write(data);return True
  def do_OPTIONS(self):self.send_response(204);self._cors();self.end_headers()
  def do_DELETE(self):
   auth=self._auth()
   if auth is None:return
   dev,sb_id=auth
   parsed_u=urlparse(self.path);req_path=parsed_u.path
   if req_path=="/v1/files":
    ft=self._file_target(dev,(parse_qs(parsed_u.query).get("path")or[""])[0])
    if ft is None:return
    cand,rel_norm=ft
    if cand==files_root:return self._json(403,{"error":"cannot delete repository root"})
    if not cand.exists():return self._json(404,{"error":"not_found","path":rel_norm})
    try:
     if cand.is_dir():
      if any(cand.iterdir()):return self._json(400,{"error":"directory is not empty","path":rel_norm})
      cand.rmdir()
     else:cand.unlink()
    except Exception as e:return self._json(500,{"error":str(e)})
    return self._json(200,{"ok":True,"deleted":True,"path":rel_norm})
   if req_path.startswith("/v1/sandboxes/"):
    if not self._admin(dev):return
    target_sb=unquote(req_path[len("/v1/sandboxes/"):])
    try:ok=sandbox_mgr.delete_sandbox(target_sb)
    except PermissionError as e:return self._json(403,{"error":str(e)})
    return self._json(200 if ok else 404,{"deleted":ok,"sandbox_id":target_sb})
   if req_path.startswith("/v1/sessions/"):
    sid=unquote(req_path[len("/v1/sessions/"):])
    ok=session_store.delete_session(sid,sandbox_id=sb_id)
    st_p=memory_tiers.state_file_path(sb_id,sid)
    if st_p.exists():
     try:st_p.unlink()
     except Exception:pass
    return self._json(200 if ok else 404,{"deleted":ok,"session_id":sid,"sandbox_id":sb_id})
   if req_path.startswith("/v1/memory/"):
    raw_id=unquote(req_path[len("/v1/memory/"):])
    try:fid=int(raw_id)
    except ValueError:return self._json(400,{"error":"invalid memory fact id"})
    ok=memory_tiers.delete_fact(sb_id,fid)
    return self._json(200 if ok else 404,{"deleted":ok,"id":fid,"sandbox_id":sb_id})
   if req_path.startswith("/v1/harness/queue/"):
    qid=unquote(req_path[len("/v1/harness/queue/"):])
    res_q=task_queue.cancel(qid,sb_id=sb_id)
    return self._json(200 if res_q.get("ok")else 404,res_q)
   if req_path.startswith("/v1/automations/"):
    if not self._admin(dev):return
    jid=unquote(req_path[len("/v1/automations/"):])
    res_j=automations.delete_job(jid)
    return self._json(200 if res_j.get("ok")else 404,res_j)
   return self._json(404,{"error":"not_found"})
  def do_GET(self):
   parsed_u=urlparse(self.path);req_path=parsed_u.path
   if not req_path.startswith("/v1"):
    if self._serve_static(req_path):return
    return self._json(404,{"error":"not_found"})
   auth=self._auth()
   if auth is None:return
   dev,sb_id=auth
   if req_path=="/v1/files":
    ft=self._file_target(dev,(parse_qs(parsed_u.query).get("path")or[""])[0])
    if ft is None:return
    cand,rel_norm=ft
    if not cand.exists():return self._json(404,{"error":"not_found","path":rel_norm})
    if cand.is_dir():
     entries=[];dev_file=(agent_dir/"devices.json").resolve()
     try:
      for ch in cand.iterdir():
       if ch.name.lower()in("devices.json","devices.json.tmp"):continue
       try:
        ch_res=ch.resolve()
        if ch_res!=files_root and not ch_res.is_relative_to(files_root):continue
        if ch_res==dev_file:continue
        st=ch.stat();is_d=ch.is_dir()
        entries.append({"name":ch.name,"path":ch_res.relative_to(files_root).as_posix(),"is_dir":is_d,"size":0 if is_d else st.st_size,"mtime":st.st_mtime})
       except Exception:continue
     except Exception as e:return self._json(500,{"error":str(e)})
     entries.sort(key=lambda x:(not x["is_dir"],x["name"].lower()))
     parent_rel=""if not rel_norm or"/"not in rel_norm else rel_norm.rsplit("/",1)[0]
     return self._json(200,{"path":rel_norm,"parent":parent_rel,"root":str(files_root),"entries":entries})
    try:
     st=cand.stat()
     with cand.open("rb")as f:raw_b=f.read(_FILES_MAX_PREVIEW_BYTES)
    except Exception as e:return self._json(500,{"error":str(e)})
    truncated=st.st_size>_FILES_MAX_PREVIEW_BYTES
    is_bin=b"\x00"in raw_b;text=None
    if not is_bin:
     try:text=raw_b.decode("utf-8")
     except UnicodeDecodeError:is_bin=True
    return self._json(200,{"path":rel_norm,"name":cand.name,"is_dir":False,"size":st.st_size,"mtime":st.st_mtime,"is_binary":is_bin,"truncated":truncated,"content":text})
   if req_path=="/v1/files/raw":
    if not self._require_file_admin(dev):return
    qs=parse_qs(parsed_u.query);rel_q=(qs.get("path")or[""])[0];dl=str((qs.get("download")or["0"])[0]).lower()in("1","true","yes")
    try:cand,rel_norm=_resolve_repo_file_path(files_root,agent_dir,rel_q)
    except PermissionError as e:return self._json(403,{"error":str(e)})
    if not cand.exists():return self._json(404,{"error":"not_found","path":rel_norm})
    if not cand.is_file():return self._json(400,{"error":"not a file","path":rel_norm})
    mt,_=mimetypes.guess_type(str(cand));fsize=cand.stat().st_size
    self.send_response(200);self._cors();self.send_header("Content-Type",mt or"application/octet-stream");self.send_header("Content-Length",str(fsize))
    if dl:
     ascii_nm=(cand.name.encode("ascii","ignore").decode("ascii")or"download").replace('"','_')
     self.send_header("Content-Disposition",f'attachment; filename="{ascii_nm}"; filename*=UTF-8\'\'{quote(cand.name)}')
    self.end_headers()
    with cand.open("rb")as f:
     while True:
      chunk=f.read(65536)
      if not chunk:break
      self.wfile.write(chunk)
    return
   if req_path=="/v1/ops/jobs":
    if not self._require_file_admin(dev):return
    return self._json(200,ops_runner.list_jobs())
   if req_path.startswith("/v1/ops/jobs/"):
    if not self._require_file_admin(dev):return
    jid=unquote(req_path[len("/v1/ops/jobs/"):])
    j=ops_runner.get_job(jid)
    return self._json(200,j)if j is not None else self._json(404,{"error":"job not found","job_id":jid})
   if req_path=="/v1/models":
    core_st={};core_models=[]
    try:
     with urllib.request.urlopen(f"{cb}/v1/models",timeout=5)as r:
      raw_m=json.loads(r.read().decode("utf-8",errors="replace"))
      core_models=raw_m.get("data")or[];core_st=raw_m.get("amaterasu_status")or{}
    except Exception:core_st={"parked":resident.status().get("parked",False)}
    act_id,_=model_mgr.get_active()
    st_out=dict(core_st)
    _vt=float(core_st.get("vram_total_gb") or 0.0)
    if _vt<=0.0:
     try:
      if str(ROOT_DIR/"qwen4")not in sys.path:sys.path.insert(0,str(ROOT_DIR/"qwen4"))
      from hw_profile import detect_hardware
      _vt=float(detect_hardware().get("vram_total_gb") or 24.0)
     except Exception:_vt=24.0
    st_out.update({"active_model":act_id,"vram_total_gb":round(_vt,2),"compute_mode":rt_cfg["compute_mode"],"prewarm_mode":rt_cfg["prewarm_mode"],"queue_depth":scheduler.queue_depth()})
    sbs=[{"id":s["id"],"label":s["label"],"tier":s["tier"]}for s in sandbox_mgr.list_sandboxes(dev)]
    return self._json(200,{"object":"list","data":model_mgr.list_models()or core_models,"amaterasu_status":st_out,"client_context":{"device_id":dev.get("device_id"),"device_label":dev.get("label"),"role":dev.get("role"),"active_sandbox":sb_id,"default_sandbox":dev.get("default_sandbox"),"sandboxes":sbs}})
   if req_path=="/v1/sandboxes":
    return self._json(200,{"active_sandbox":sb_id,"sandboxes":sandbox_mgr.list_sandboxes(dev)})
   if req_path=="/v1/memory/stats":
    qs=parse_qs(parsed_u.query);asid=(qs.get("session_id")or[None])[0]
    core_st=(resident.core_status()or{}).get("amaterasu_status")or{}
    return self._json(200,memory_tiers.stats(sb_id,core_status=core_st,active_session=asid))
   if req_path=="/v1/sessions":
    return self._json(200,{"sandbox_id":sb_id,"sessions":session_store.list_sessions(sandbox_id=sb_id)})
   if req_path.startswith("/v1/sessions/"):
    sid=unquote(req_path[len("/v1/sessions/"):])
    sdata=session_store.get_session(sid,sandbox_id=sb_id)
    return self._json(200,sdata)if sdata is not None else self._json(404,{"error":"session not found","session_id":sid})
   if req_path=="/v1/harness/tasks":
    return self._json(200,{"sandbox_id":sb_id,"tasks":harness.list_tasks(sb_id,limit=20)})
   if req_path=="/v1/harness/diff":
    qs=parse_qs(parsed_u.query);tid=(qs.get("task_id")or[""])[0]
    if not tid:return self._json(400,{"error":"task_id required"})
    try:return self._json(200,harness.get_diff(sb_id,tid))
    except FileNotFoundError as e:return self._json(404,{"error":str(e)})
   if req_path=="/v1/harness/trace":
    qs=parse_qs(parsed_u.query);tid=(qs.get("task_id")or[""])[0];lim=int((qs.get("limit")or["200"])[0])
    if not tid:return self._json(400,{"error":"task_id required"})
    try:return self._json(200,harness.get_trace(sb_id,tid,limit=lim))
    except FileNotFoundError as e:return self._json(404,{"error":str(e)})
   if req_path=="/v1/harness/profile":
    return self._json(200,{"sandbox_id":sb_id,"profile":harness.profiles.get_profile(),**harness.profiles.list_profiles()})
   if req_path=="/v1/harness/approvals":
    return self._json(200,{"sandbox_id":sb_id,"pending":harness.list_pending_approvals(sb_id)})
   if req_path=="/v1/harness/plugins":
    return self._json(200,harness.kernel.list_plugins())
   if req_path=="/v1/harness/sessions":
    return self._json(200,{"sandbox_id":sb_id,"sessions":harness.list_sessions(sb_id)})
   if req_path=="/v1/harness/queue":
    return self._json(200,{"sandbox_id":sb_id,"items":task_queue.list_items(sb_id=sb_id,limit=50)})
   if req_path=="/v1/automations":
    return self._json(200,{"sandbox_id":sb_id,"jobs":automations.list_jobs(sb_id=sb_id)})
   if req_path=="/v1/automations/runs":
    qs=parse_qs(parsed_u.query);jid=(qs.get("job_id")or[None])[0];lim=int((qs.get("limit")or["30"])[0])
    return self._json(200,{"runs":automations.list_runs(job_id=jid,limit=lim)})
   if req_path=="/v1/desktop/screen.png":
    if not self._admin(dev):return
    try:
     png_b,sw,sh=harness.desktop_ctl.screenshot_bytes()
     self.send_response(200);self._cors();self.send_header("Content-Type","image/png");self.send_header("Content-Length",str(len(png_b)));self.send_header("X-Screen-Width",str(sw));self.send_header("X-Screen-Height",str(sh));self.send_header("Cache-Control","no-store");self.end_headers();self.wfile.write(png_b);return
    except Exception as e:return self._json(500,{"ok":False,"error":str(e)})
   if req_path=="/v1/desktop/state":
    if not self._admin(dev):return
    try:return self._json(200,harness.desktop_ctl.get_state())
    except Exception as e:return self._json(500,{"ok":False,"error":str(e)})
   if req_path=="/v1/desktop/clipboard":
    if not self._admin(dev):return
    try:return self._json(200,harness.desktop_ctl.clipboard_get())
    except Exception as e:return self._json(500,{"ok":False,"error":str(e)})
   if req_path=="/v1/agent/mcp/catalog":
    return self._json(200,{"catalog":mcp_hub.catalog_summary(),"stats":mcp_hub.estimate_tokens_saved(),"tool_count":len(mcp_hub.tools),"server_errors":mcp_hub.server_errors})
   if req_path=="/v1/agent/stats":
    return self._json(200,{"system1":s1_router.get_stats(),"mcp":mcp_hub.estimate_tokens_saved(),"resident":resident.status(),"memory_kg":memory_kg.stats(),"router_enabled":enable_router,"mcp_enabled":enable_mcp,"cpu_pin":cpu_pin,"compute_mode":rt_cfg["compute_mode"],"prewarm_mode":rt_cfg["prewarm_mode"],"queue_depth":scheduler.queue_depth()})
   if req_path=="/v1/agent/status":
    return self._json(200,{"resident":resident.status(),"system1":s1_router.get_stats(),"mcp":mcp_hub.estimate_tokens_saved(),"memory_kg":memory_kg.stats(),"router_enabled":enable_router,"mcp_enabled":enable_mcp,"cpu_pin":cpu_pin,"compute_mode":rt_cfg["compute_mode"],"prewarm_mode":rt_cfg["prewarm_mode"]})
   if req_path=="/v1/agent/memory/timeline":
    qs=parse_qs(parsed_u.query)
    subj=(qs.get("subject")or[None])[0]
    inc_inv=str((qs.get("include_invalidated")or["true"])[0]).lower()not in("0","false","no")
    return self._json(200,{"timeline":memory_kg.get_timeline(subject=subj,include_invalidated=inc_inv),"stats":memory_kg.stats()})
   if req_path=="/v1/agent/sessions":
    return self._json(200,{"sessions":session_store.list_sessions(sandbox_id=sb_id)})
   if req_path.startswith("/v1/agent/sessions/"):
    sid=unquote(req_path[len("/v1/agent/sessions/"):])
    sdata=session_store.get_session(sid,sandbox_id=sb_id)
    return self._json(200,sdata)if sdata is not None else self._json(404,{"error":"session not found","session_id":sid})
   if req_path=="/v1/agent/audit":
    return self._json(200,{"events":session_store.recent_audit(50)})
   try:
    with urllib.request.urlopen(f"{cb}{self.path}",timeout=10)as r:b=r.read();self.send_response(r.status);self._cors();self.send_header("Content-Type","application/json");self.end_headers();self.wfile.write(b)
   except Exception as e:self._json(502,{"error":str(e)})
  def do_POST(self):
   auth=self._auth()
   if auth is None:return
   dev,sb_id=auth
   parsed_u=urlparse(self.path);req_path=parsed_u.path
   cl=int(self.headers.get("Content-Length","0"))
   if req_path=="/v1/files/upload":
    if not self._require_file_admin(dev):return
    if cl<0 or cl>_FILES_MAX_UPLOAD_BYTES:return self._json(413,{"error":"file too large"})
    qs=parse_qs(parsed_u.query);rel_q=(qs.get("path")or[""])[0]
    try:cand,rel_norm=_resolve_repo_file_path(files_root,agent_dir,rel_q)
    except PermissionError as e:return self._json(403,{"error":str(e)})
    if not rel_norm or cand==files_root or(cand.exists()and cand.is_dir()):return self._json(400,{"error":"invalid file target path"})
    cand.parent.mkdir(parents=True,exist_ok=True)
    tmp_p=cand.parent/f".{cand.name}.upload.tmp.{threading.get_ident()}"
    written=0;rem=cl
    try:
     with tmp_p.open("wb")as f:
      while rem>0:
       chunk=self.rfile.read(min(65536,rem))
       if not chunk:break
       f.write(chunk);written+=len(chunk);rem-=len(chunk)
     if rem!=0:raise IOError("incomplete upload body")
     os.replace(tmp_p,cand)
    except Exception as e:
     try:
      if tmp_p.exists():tmp_p.unlink()
     except Exception:pass
     return self._json(500,{"error":str(e)})
    return self._json(200,{"ok":True,"path":rel_norm,"size":written})
   rb=self.rfile.read(cl)if cl>0 else b"{}"
   if req_path=="/v1/files/write":
    if not self._require_file_admin(dev):return
    req=self._jbody(rb,True)
    if req is None:return
    rel_q=str(req.get("path")or"")
    try:cand,rel_norm=_resolve_repo_file_path(files_root,agent_dir,rel_q)
    except PermissionError as e:return self._json(403,{"error":str(e)})
    if not rel_norm or cand==files_root:return self._json(400,{"error":"path is required"})
    if bool(req.get("mkdir",False)):
     try:cand.mkdir(parents=True,exist_ok=True)
     except Exception as e:return self._json(500,{"error":str(e)})
     return self._json(200,{"ok":True,"path":rel_norm,"is_dir":True})
    if cand.exists()and cand.is_dir():return self._json(400,{"error":"target is a directory"})
    content=req.get("content","")
    if not isinstance(content,str):return self._json(400,{"error":"content must be string"})
    cand.parent.mkdir(parents=True,exist_ok=True)
    tmp_p=cand.parent/f".{cand.name}.write.tmp.{threading.get_ident()}"
    try:
     tmp_p.write_bytes(content.encode("utf-8"))
     os.replace(tmp_p,cand)
    except Exception as e:
     try:
      if tmp_p.exists():tmp_p.unlink()
     except Exception:pass
     return self._json(500,{"error":str(e)})
    return self._json(200,{"ok":True,"path":rel_norm,"size":cand.stat().st_size})
   if req_path=="/v1/ops/run":
    if not self._require_file_admin(dev):return
    req=self._jbody(rb,True)
    if req is None:return
    preset=str(req.get("preset")or"").strip()
    try:job=ops_runner.start_job(preset,req)
    except PermissionError as e:return self._json(403,{"error":str(e)})
    except ValueError as e:return self._json(400,{"error":str(e)})
    except RuntimeError as e:return self._json(409,{"error":str(e)})
    return self._json(202,{"ok":True,"job":job})
   if req_path=="/v1/ops/stop":
    if not self._require_file_admin(dev):return
    try:req=self._jbody(rb)
    except Exception:req={}
    jid=str(req.get("job_id")or"").strip()or None
    return self._json(200,ops_runner.stop_job(jid))
   if req_path=="/v1/sandboxes":
    if not self._admin(dev):return
    req=self._jbody(rb)
    try:
     sb_new=sandbox_mgr.create_sandbox(str(req.get("id","")),label=str(req.get("label","")),tier=str(req.get("tier","native_jail")),host_path=req.get("host_path"),owner_device=dev.get("device_id"))
     return self._json(200,{"ok":True,"sandbox":sb_new})
    except PermissionError as e:return self._json(403,{"error":str(e)})
    except Exception as e:return self._json(400,{"ok":False,"error":str(e)})
   if req_path=="/v1/system/switch_model":
    if not self._admin(dev):return
    if core_ctrl is None:return self._json(501,{"ok":False,"error":"switch_model requires server-managed core"})
    req=self._jbody(rb);mid=str(req.get("model_id")or req.get("model")or req.get("id")or"").strip()
    try:
     with scheduler.acquire(GpuScheduler.P0_CONTROL,abort_prewarm_cb=_abort_p3):
      res=core_ctrl.switch_model(mid)
     if res.get("ok"):
      with resident._lock:resident._parked=False;resident._last_activity=time.monotonic()
     session_store.log_audit("switch_model",{"model_id":res.get("active_model",mid),"ok":bool(res.get("ok")),"sandbox_id":sb_id})
     return self._json(200 if res.get("ok")else 502,res)
    except KeyError as e:return self._json(404,{"ok":False,"error":str(e)})
    except FileNotFoundError as e:return self._json(404,{"ok":False,"error":str(e)})
    except Exception as e:return self._json(500,{"ok":False,"error":str(e)})
   if req_path=="/v1/system/prewarm_config":
    if not self._admin(dev):return
    req=self._jbody(rb);m=str(req.get("mode","")).strip().lower()
    if m not in("off","prefix","ghost"):return self._json(400,{"ok":False,"error":f"invalid prewarm mode: {m}"})
    rt_cfg["prewarm_mode"]=m;return self._json(200,{"ok":True,"prewarm_mode":m})
   if req_path=="/v1/memory/query":
    req=self._jbody(rb)
    return self._json(200,memory_tiers.recall(sb_id,str(req.get("query","")),int(req.get("top_k",6))))
   if req_path=="/v1/memory/pin":
    req=self._jbody(rb)
    try:return self._json(200,memory_tiers.pin_fact(sb_id,fact_id=req.get("fact_id"),text=req.get("text"),pinned=bool(req.get("pinned",True))))
    except Exception as e:return self._json(400,{"ok":False,"error":str(e)})
   if req_path=="/v1/memory/consolidate":
    req=self._jbody(rb)
    use_llm=bool(req.get("use_llm",False))and dev.get("role")=="admin"
    res=memory_tiers.consolidate(sb_id,session_store,core_url=cb,use_llm=use_llm)
    return self._json(200,res)
   if req_path=="/v1/harness/run":
    req=self._jbody(rb)
    task_txt=str(req.get("task")or"").strip()
    if not task_txt:return self._json(400,{"error":"task is required"})
    wd=str(req.get("workdir")or".");ms=int(req.get("max_steps")or 16);afr=bool(req.get("allow_fork_recovery",True));tid_tpl=req.get("template_id");h_sid=req.get("session_id")
    self._sse_start()
    sse_lk=threading.Lock()
    def _emit_sse(ev_name:str,data:dict):
     msg=f"event: {ev_name}\ndata: {json.dumps(data,ensure_ascii=False)}\n\n".encode("utf-8")
     with sse_lk:
      try:self.wfile.write(msg);self.wfile.flush()
      except Exception:harness.stop_task(sb_id)
    try:
     with resident.gpu_request():
      harness.run_task(sb_id,task_txt,_emit_sse,workdir=wd,max_steps=ms,allow_fork_recovery=afr,template_id=tid_tpl,session_id=h_sid)
    except RuntimeError as e:
     _emit_sse("task_error",{"error":str(e)})
    return
   if req_path=="/v1/harness/session/compact":
    req=self._jbody(rb);h_sid=str(req.get("session_id")or"default")
    return self._json(200,harness.compact_session(sb_id,h_sid,keep_recent=int(req.get("keep_recent")or 6)))
   if req_path=="/v1/harness/session/clear":
    req=self._jbody(rb);h_sid=str(req.get("session_id")or"default")
    return self._json(200,harness.clear_session(sb_id,h_sid))
   if req_path=="/v1/harness/session/fork":
    req=self._jbody(rb);h_sid=str(req.get("session_id")or"default")
    res_f=harness.fork_session(sb_id,h_sid,new_session_id=req.get("new_session_id"),up_to_seq=req.get("up_to_seq"))
    return self._json(200 if res_f.get("ok")else 400,res_f)
   if req_path=="/v1/harness/session/rewind":
    req=self._jbody(rb);h_sid=str(req.get("session_id")or"default");to_seq=int(req.get("to_seq")or 1)
    res_r=harness.rewind_session(sb_id,h_sid,to_seq)
    return self._json(200 if res_r.get("ok")else 400,res_r)
   if req_path=="/v1/harness/plugins/reload":
    if not self._admin(dev):return
    return self._json(200,harness.kernel.sync())
   if req_path=="/v1/harness/queue":
    req=self._jbody(rb)
    try:return self._json(200,{"ok":True,"item":task_queue.enqueue(sb_id,str(req.get("task")or""),workdir=str(req.get("workdir")or"."),priority=int(req.get("priority")or 0),max_steps=int(req.get("max_steps")or 16))})
    except ValueError as e:return self._json(400,{"ok":False,"error":str(e)})
   if req_path=="/v1/automations":
    if not self._admin(dev):return
    req=self._jbody(rb)
    try:return self._json(200,{"ok":True,"job":automations.add_job(str(req.get("name")or""),str(req.get("task")or""),sb_id=sb_id,interval_sec=req.get("interval_sec"),daily_hhmm=req.get("daily_hhmm"),workdir=str(req.get("workdir")or"."),enabled=bool(req.get("enabled",True)))})
    except ValueError as e:return self._json(400,{"ok":False,"error":str(e)})
   if req_path=="/v1/automations/toggle":
    if not self._admin(dev):return
    req=self._jbody(rb);res_t=automations.toggle_job(str(req.get("job_id")or""),bool(req.get("enabled",True)))
    return self._json(200 if res_t.get("ok")else 404,res_t)
   if req_path=="/v1/automations/trigger":
    if not self._admin(dev):return
    req=self._jbody(rb);res_tr=automations.trigger_now(str(req.get("job_id")or""))
    return self._json(200 if res_tr.get("ok")else 404,res_tr)
   if req_path=="/v1/desktop/clipboard":
    if not self._admin(dev):return
    req=self._jbody(rb)
    try:return self._json(200,harness.desktop_ctl.clipboard_set(str(req.get("text")or"")))
    except Exception as e:return self._json(500,{"ok":False,"error":str(e)})
   if req_path=="/v1/desktop/action":
    if not self._admin(dev):return
    req=self._jbody(rb);act=str(req.get("action")or"").strip().lower()
    try:
     dc=harness.desktop_ctl
     if act=="click":res_d=dc.click(req.get("x"),req.get("y"),button=str(req.get("button")or"left"),clicks=int(req.get("clicks")or 1),smooth=bool(req.get("smooth",True)))
     elif act=="move":res_d=dc.move(int(req.get("x",0)),int(req.get("y",0)),smooth=bool(req.get("smooth",True)))
     elif act=="type":res_d=dc.type_text(str(req.get("text")or""),enter=bool(req.get("enter",False)))
     elif act=="hotkey":res_d=dc.hotkey(req.get("keys")or"")
     elif act=="scroll":res_d=dc.scroll(int(req.get("delta",0)),req.get("x"),req.get("y"))
     elif act=="focus":res_d=dc.focus_window(str(req.get("title")or""))
     else:return self._json(400,{"ok":False,"error":f"Unknown desktop action: {act}"})
     return self._json(200,res_d)
    except Exception as e:return self._json(500,{"ok":False,"error":str(e)})
   if req_path=="/v1/harness/stop":
    req=self._jbody(rb)
    return self._json(200,harness.stop_task(sb_id,req.get("task_id")))
   if req_path=="/v1/harness/rollback":
    req=self._jbody(rb);tid=str(req.get("task_id")or"")
    if not tid:return self._json(400,{"error":"task_id required"})
    try:return self._json(200,harness.rollback(sb_id,tid))
    except FileNotFoundError as e:return self._json(404,{"error":str(e)})
   if req_path=="/v1/harness/approve":
    req=self._jbody(rb);aid=str(req.get("approval_id")or"")
    if not aid:return self._json(400,{"error":"approval_id required"})
    res_a=harness.resolve_approval(sb_id,aid,bool(req.get("approved",False)))
    return self._json(200 if res_a.get("ok")else 404,res_a)
   if req_path=="/v1/harness/profile":
    if not self._admin(dev):return
    req=self._jbody(rb)
    prof_out=harness.profiles.set_profile(active=req.get("active"),updates=req.get("updates"))
    return self._json(200,{"ok":True,"profile":prof_out,**harness.profiles.list_profiles()})
   if req_path=="/v1/chat/prewarm_typing":
    req=self._jbody(rb)
    sid=str(req.get("session_id")or"default");draft=str(req.get("draft_text")or"");tk=bool(req.get("enable_thinking",False))
    req_mode=str(req.get("mode")or rt_cfg["prewarm_mode"]).strip().lower()
    if rt_cfg["prewarm_mode"]=="off"or req_mode=="off":
     return self._json(202,{"accepted":False,"reason":"prewarm_off","sandbox_id":sb_id})
    if resident.status().get("parked"):
     return self._json(202,{"accepted":False,"reason":"parked","sandbox_id":sb_id})
    trimmed=_trim_typing_prefix(draft)
    if len(trimmed)<6:
     return self._json(202,{"accepted":False,"reason":"too_short","sandbox_id":sb_id})
    key=(sb_id,sid)
    with typing_seq_lock:
     seq=typing_seq.get(key,0)+1;typing_seq[key]=seq
    def _bg_typing():
     with scheduler.try_acquire_idle()as ok_idle:
      if not ok_idle:return
      with typing_seq_lock:
       if typing_seq.get(key)!=seq:return
      if resident.status().get("parked"):return
      rec_res=memory_tiers.recall(sb_id,trimmed,top_k=4)
      act_id,_=model_mgr.get_active()
      memory_tiers.try_load_state_via_core(cb,sb_id,sid,act_id)
      built=session_store.build_messages(sid,[{"role":"user","content":trimmed}],sandbox_id=sb_id)
      if rec_res.get("context_text"):
       _prepend_sys(built,"\n\n"+rec_res["context_text"])
      prm=""
      for m in built[:-1]:prm+=f"<|im_start|>{m.get('role','user')}\n{m.get('content','')}<|im_end|>\n"
      prm+=f"<|im_start|>user\n{trimmed}"
      pf_pay=json.dumps({"user":f"{sb_id}:{sid}","prompt":prm},ensure_ascii=False).encode("utf-8")
      try:urllib.request.urlopen(urllib.request.Request(f"{cb}/v1/chat/prewarm_prefix",data=pf_pay,headers={"Content-Type":"application/json"},method="POST"),timeout=8.0).read()
      except Exception:pass
      if req_mode=="ghost"and rt_cfg["prewarm_mode"]=="ghost":
       gh_prm=prm+"<|im_end|>\n<|im_start|>assistant\n"+("<think>\n"if tk else"<think>\n\n</think>\n\n")
       gh_pay=json.dumps({"prompts":[gh_prm],"max_tokens":128,"sandbox_id":sb_id},ensure_ascii=False).encode("utf-8")
       try:urllib.request.urlopen(urllib.request.Request(f"{cb}/v1/chat/prewarm",data=gh_pay,headers={"Content-Type":"application/json"},method="POST"),timeout=4.0).read()
       except Exception:pass
    threading.Thread(target=_bg_typing,name=f"prewarm-type-{sb_id}",daemon=True).start()
    return self._json(202,{"accepted":True,"queued_tier":"P3","mode":req_mode,"sandbox_id":sb_id,"trimmed_chars":len(trimmed)})
   if req_path=="/v1/agent/mcp/describe":
    req=self._jbody(rb);nms=req.get("names")or[]
    return self._json(200,mcp_hub.describe_tools(nms if isinstance(nms,list)else[nms]))
   if req_path=="/v1/agent/mcp/exec":
    req=self._jbody(rb)
    return self._json(200,mcp_sandbox.execute(str(req.get("code",""))))
   if req_path=="/v1/agent/route":
    req=self._jbody(rb)
    inp=req["messages"]if"messages"in req else str(req.get("prompt",""))
    return self._json(200,s1_router.decide(inp,available_categories=mcp_hub.categories()).to_dict())
   if req_path=="/v1/agent/feedback":
    req=self._jbody(rb)
    try:
     res=s1_router.record_feedback(str(req.get("prompt","")),str(req.get("correct_route","")),req.get("predicted_route"),float(req.get("reward",1.0)),req.get("categories"),req.get("safety_override"))
     return self._json(200,res)
    except Exception as e:return self._json(400,{"ok":False,"error":str(e)})
   if req_path=="/v1/agent/memory/query":
    req=self._jbody(rb)
    return self._json(200,memory_kg.query_ppr(str(req.get("query","")),int(req.get("top_k",6))))
   if req_path=="/v1/agent/memory/consolidate":
    req=self._jbody(rb)
    return self._json(200,resident.consolidate_now(use_llm=bool(req.get("use_llm",False))))
   if req_path=="/v1/agent/sessions/delete":
    req=self._jbody(rb);sid=str(req.get("session_id")or"")
    return self._json(200,{"deleted":session_store.delete_session(sid,sandbox_id=sb_id),"session_id":sid})
   if req_path=="/v1/system/park":
    if not self._admin(dev):return
    with scheduler.acquire(GpuScheduler.P0_CONTROL,abort_prewarm_cb=_abort_p3):
     res=resident.park_now("manual")
    return self._json(200 if res.get("ok")else 502,res)
   if req_path=="/v1/system/wake":
    if not self._admin(dev):return
    with scheduler.acquire(GpuScheduler.P0_CONTROL,abort_prewarm_cb=_abort_p3):
     res=resident.wake_now("manual")
    return self._json(200 if res.get("ok")else 502,res)
   if req_path=="/v1/system/rem_dump":
    if not self._admin(dev):return
    try:
     return self._json(*_core_post("/v1/system/rem_dump",rb,30))
    except Exception as e:return self._json(502,{"ok":False,"error":str(e)})
   if req_path=="/v1/context/salience":
    try:
     with resident.gpu_request()as wake_info,scheduler.acquire(GpuScheduler.P1_CHAT,abort_prewarm_cb=_abort_p3):
      _,sres=_core_post("/v1/context/salience",rb,60)
     sres["auto_woke"]=wake_info["auto_woke"];sres["wake_ms"]=wake_info["wake_ms"]
     return self._json(200,sres)
    except Exception as e:return self._json(502,{"ok":False,"error":str(e)})
   if req_path=="/v1/system/rem_distill":
    if not self._admin(dev):return
    res=resident.rem_distill_now();return self._json(200 if res.get("ok")or res.get("skipped")else 500,res)
   if req_path=="/v1/system/compute_mode":
    if not self._admin(dev):return
    req=self._jbody(rb);m=str(req.get("mode","")).strip().lower()
    if m not in("auto","fast","balanced","deep","off"):return self._json(400,{"ok":False,"error":f"invalid mode: {m}"})
    rt_cfg["compute_mode"]=m;return self._json(200,{"ok":True,"compute_mode":m})
   if req_path=="/v1/chat/fork":
    obj=self._jbody(rb);vsb=bool(obj.pop("verify_sandbox",False));tsuf=str(obj.pop("sandbox_test_suffix","")or"")
    obj["user"]=f"{sb_id}:{obj.get('user')or'fork_default'}"
    fwd=json.dumps(obj,ensure_ascii=False).encode("utf-8")
    try:
     with resident.gpu_request()as wake_info,scheduler.acquire(GpuScheduler.P1_CHAT,abort_prewarm_cb=_abort_p3):
      _,fres=_core_post("/v1/chat/fork",fwd,600)
     fres.setdefault("amaterasu_stats",{})["auto_woke"]=wake_info["auto_woke"]
     fres["amaterasu_stats"]["wake_ms"]=wake_info["wake_ms"]
     if vsb and fres.get("choices"):
      cands=[str((c.get("message")or{}).get("content",""))for c in fres["choices"]]
      fres["sandbox_best"]=select_best_of_k(cands,mcp_sandbox,test_suffix=tsuf)
     return self._json(200,fres)
    except Exception as e:return self._json(502,{"ok":False,"error":str(e)})
   if req_path=="/v1/chat/batch":
    obj=self._jbody(rb)
    tk=bool(obj.get("enable_thinking",False));mt=min(8192,max(1,int(obj.get("max_tokens",2048))));rp=float(obj.get("repetition_penalty",1.08));mk=min(8,max(1,int(obj.get("max_parallel",8))))
    prms=[]
    if isinstance(obj.get("prompts"),list):
     prms=[str(p)for p in obj["prompts"][:256]]
    elif isinstance(obj.get("items"),list):
     for it in obj["items"][:256]:
      msgs=it.get("messages")or[];s=""
      for m in msgs:
       rl=str(m.get("role","user"));ct=str(m.get("content",""))
       if ct:s+=f"<|im_start|>{rl}\n{ct}<|im_end|>\n"
      if not s:s="<|im_start|>user\nHello<|im_end|>\n"
      it_tk=bool(it.get("enable_thinking",tk))
      s+="<|im_start|>assistant\n<think>\n"if it_tk else"<|im_start|>assistant\n<think>\n\n</think>\n\n"
      prms.append(s)
    if not prms:return self._json(400,{"ok":False,"error":"empty batch prompts/items","choices":[]})
    fwd=json.dumps({"prompts":prms,"max_tokens":mt,"repetition_penalty":rp,"max_parallel":mk},ensure_ascii=False).encode("utf-8")
    try:
     with resident.gpu_request()as wake_info,scheduler.acquire(GpuScheduler.P1_CHAT,abort_prewarm_cb=_abort_p3):
      _,bres=_core_post("/v1/chat/batch",fwd,1800)
     bres.setdefault("amaterasu_stats",{})["auto_woke"]=wake_info["auto_woke"]
     bres["amaterasu_stats"]["wake_ms"]=wake_info["wake_ms"]
     return self._json(200,bres)
    except Exception as e:return self._json(502,{"ok":False,"error":str(e),"choices":[]})
   if req_path=="/v1/chat/prewarm":
    obj=self._jbody(rb);obj["sandbox_id"]=sb_id
    fwd=json.dumps(obj,ensure_ascii=False).encode("utf-8")
    try:
     with scheduler.try_acquire_idle()as ok_idle:
      if not ok_idle:return self._json(202,{"ok":False,"started":False,"reason":"gpu_busy"})
      return self._json(*_core_post("/v1/chat/prewarm",fwd,10))
    except Exception as e:return self._json(502,{"ok":False,"error":str(e)})
   if self.path.startswith("/v1/chat/completions"):
    obj=self._jbody(rb);tools=obj.get("tools")
    session_id=obj.pop("session_id",None)or obj.get("user")
    obj.pop("stateful_delta",None)
    chat_strategy_req=obj.pop("chat_strategy",None)
    prewarm_req=obj.pop("prewarm",True)
    user_tk=obj.get("enable_thinking",None)
    raw_last_user=_last_user_text(obj.get("messages")or[])
    smode=str(obj.pop("smart_mode",None)or obj.pop("smart",None)or default_smart).lower()
    mcp_req=obj.pop("mcp_mode",None);use_mcp=bool(enable_mcp if mcp_req is None else mcp_req)
    router_req=obj.pop("router_mode",None);use_router=bool(enable_router if router_req is None else router_req)
    mcp_cats_req=obj.pop("mcp_categories",None);dec=None
    built_msgs=session_store.build_messages(str(session_id),obj.get("messages")or[],sandbox_id=sb_id)if session_id else list(obj.get("messages")or[])
    if not tools and use_router:
     dec=s1_router.decide(built_msgs,available_categories=mcp_hub.categories())
     if dec.safety.action=="block":
      session_store.log_audit("blocked",{"reasons":dec.safety.reasons,"risk_score":dec.safety.risk_score,"sandbox_id":sb_id},session_id=str(session_id)if session_id else None)
      refusal=f"このリクエストは System 1 安全ガードによりブロックされました ({', '.join(dec.safety.reasons) or 'risk'})。"
      self._sse_start()
      self.wfile.write(f"data: {json.dumps({'choices':[{'index':0,'delta':{'content':refusal}}]},ensure_ascii=False)}\n\n".encode("utf-8"))
      self.wfile.write(f"data: {json.dumps({'choices':[{'index':0,'delta':{},'finish_reason':'stop'}],'amaterasu_stats':{'system1':dec.to_dict(),'blocked':True}},ensure_ascii=False)}\n\n".encode("utf-8"))
      self.wfile.write(b"data: [DONE]\n\n");self.wfile.flush();return
     obj.setdefault("enable_thinking",dec.enable_thinking)
     obj.setdefault("thinking_budget",dec.thinking_budget)
     if mcp_req is None:use_mcp=bool(enable_mcp and dec.use_mcp)or dec.use_mcp
     if mcp_cats_req is None and dec.mcp_categories:mcp_cats_req=dec.mcp_categories
     if smode=="off"and dec.smart_mode!="off":smode=dec.smart_mode
    cprof=resolve_compute_profile(obj,rt_cfg["compute_mode"],raw_last_user,dec=dec)
    if obj.get("post_think_temp") is None and cprof.get("post_think_temp") is not None:obj["post_think_temp"]=cprof["post_think_temp"]
    if cprof["mode"]in("fast","balanced"):
     if cprof["explicit"]:obj["enable_thinking"]=cprof["enable_thinking"];obj["thinking_budget"]=cprof["thinking_budget"]
     else:obj.setdefault("enable_thinking",cprof["enable_thinking"]);obj.setdefault("thinking_budget",cprof["thinking_budget"])
    cs_req=str(chat_strategy_req or"auto").strip().lower()
    if cs_req in("sot","sot_fork4"):eff_strat="SOT_FORK4"
    elif cs_req in("race","race_fork4"):eff_strat="RACE_FORK4"
    elif cs_req=="direct":eff_strat="DIRECT"
    else:
     eff_strat=(dec.chat_strategy if dec is not None else"DIRECT")
     if cprof["explicit"]and cprof["mode"]=="fast":eff_strat="DIRECT"
    if tools or use_mcp:eff_strat="DIRECT"
    mem_recall={"hits":[],"recall_ms":0.0,"context_text":""}
    if session_id:
     if raw_last_user:
      mb=memory_kg.select_memory_budget(raw_last_user,laya=getattr(s1_router,"_laya",None))
      top_k=mb["top_k"]if mb["need_memory"]and mb["top_k"]>0 else 0
      if top_k>0:
       mem_recall=memory_tiers.recall(sb_id,raw_last_user,top_k=top_k)
       kg_ctx=mem_recall.get("context_text","")
       if kg_ctx:
        _prepend_sys(built_msgs,"\n\n"+kg_ctx)
     obj["messages"]=built_msgs
    if not tools and isinstance(obj.get("messages"),list):
     if not any(m.get("role")=="system"and"[Today's local date:"in str(m.get("content",""))for m in obj["messages"]):
      _prepend_sys(obj["messages"],f"\n[Today's local date: {time.strftime('%Y-%m-%d (%a)')}]")
    core_sid=f"{sb_id}:{session_id or obj.get('user')or'default'}"
    obj["user"]=core_sid
    final_reply_text="";handled=False;client_gone=False
    act_model_id,_=model_mgr.get_active()
    t_chat0=time.perf_counter()
    with resident.gpu_request()as wake_info,scheduler.acquire(GpuScheduler.P1_CHAT,abort_prewarm_cb=_abort_p3):
     if session_id:
      memory_tiers.try_load_state_via_core(cb,sb_id,str(session_id),act_model_id)
     if not tools and not use_mcp and eff_strat=="SOT_FORK4"and not(cprof["explicit"]and cprof["mode"]=="deep"):
      skel_u=f"List 3 to 4 concise numbered section titles (1. 2. 3.) to answer the request cleanly. Output ONLY the numbered titles, one per line, no explanations.\n\nRequest: {raw_last_user[:1200]}"
      skel_obj={"model":obj.get("model","amaterasu-base"),"user":f"{core_sid}_sot","messages":[{"role":"user","content":skel_u}],"max_tokens":140,"temperature":0,"enable_thinking":False}
      try:
       skel_txt,_,_=_core_chat_collect(cb,"/v1/chat/completions",skel_obj)
       secs=parse_sot_sections(skel_txt,max_sections=4)
       if len(secs)>=2:
        sot_prms=[]
        for idx_s,sec_t in enumerate(secs,1):
         sec_p=f"Original request: {raw_last_user[:1000]}\n\nOutline sections: {', '.join(secs)}\nWrite ONLY section {idx_s} ({sec_t}) concisely and accurately without repeating other sections."
         sot_prms.append(f"<|im_start|>user\n{sec_p}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
        mt_tot=max(256,int(obj.get("max_tokens",1024)));sec_mt=min(384,max(128,mt_tot//len(secs)))
        b_req=json.dumps({"prompts":sot_prms,"max_tokens":sec_mt,"repetition_penalty":float(obj.get("repetition_penalty",1.08))},ensure_ascii=False).encode("utf-8")
        _,bres=_core_post("/v1/chat/batch",b_req,600)
        b_choices=bres.get("choices")or[]
        if len(b_choices)==len(secs)and any((c.get("message")or{}).get("content","").strip()for c in b_choices):
         parts=[f"### {idx_s}. {sec_t}\n{str((ch.get('message')or{}).get('content','')).strip()}".rstrip()for idx_s,(sec_t,ch)in enumerate(zip(secs,b_choices),1)]
         text="\n\n".join(parts);bst=dict(bres.get("amaterasu_stats")or{})
         out_st={"model":act_model_id,"chat_strategy":"SOT_FORK4","sot_sections":len(secs),"sot_titles":secs,"batch_eff_tok_s":bst.get("eff_tok_s",0.0),"batch_prefill_ms":bst.get("prefill_ms",0.0),"tokens":bst.get("total_tokens",0),"ttft_ms":round((time.perf_counter()-t_chat0)*1000.0,2),"memory_hits":len(mem_recall.get("hits")or[]),"compute_mode":cprof["mode"],"compute_source":cprof["source"],"auto_woke":wake_info["auto_woke"],"wake_ms":wake_info["wake_ms"]}
         if dec is not None:out_st["system1"]=dec.to_dict()
         self._emit_chat_sse(text,"stop",out_st,mem_recall,raw_last_user,session_id,sb_id,{"mode":"sot_fork4","sections":len(secs),"route":dec.route if dec else None},{"mode":"sot_fork4","sandbox_id":sb_id,"sections":len(secs),"route":dec.route if dec else None,"auto_woke":wake_info["auto_woke"]})
         final_reply_text=text;handled=True
      except Exception:pass
     is_race=(eff_strat=="RACE_FORK4"and not(cprof["explicit"]and cprof["mode"]=="deep"))
     if not handled and not tools and not use_mcp and(is_race or cprof["fork_branches"]>=2):
      stop_mode=1 if is_race else 2;nb_req=4 if is_race else cprof["fork_branches"]
      fork_tk=bool(user_tk)if user_tk is not None else(False if is_race else bool(cprof["enable_thinking"]))
      f_mt=min(8192 if fork_tk else 2048,max(1,int(obj.get("max_tokens",4096 if fork_tk else 1024))))
      f_req={"model":obj.get("model","amaterasu-base"),"messages":obj.get("messages")or[],"max_tokens":f_mt,"branches":nb_req,"temperatures":cprof["temperatures"],"post_think_temp":cprof.get("post_think_temp",0.15),"top_p":float(obj.get("top_p",0.95)),"repetition_penalty":float(obj.get("repetition_penalty",1.05)),"enable_thinking":fork_tk,"stop_mode":stop_mode,"min_race_toks":24,"user":f"{core_sid}_fork"}
      fwd=json.dumps(f_req,ensure_ascii=False).encode("utf-8")
      _,fres=_core_post("/v1/chat/fork",fwd,600)
      choices=fres.get("choices")or[];cands=[str((c.get("message")or{}).get("content",""))for c in choices]
      fst=dict(fres.get("amaterasu_stats")or{});win_b=int(fst.get("win_branch",0))
      is_code_c=_is_coding_prompt([{"role":"user","content":raw_last_user}])or any("```python"in c.lower()for c in cands)
      if stop_mode==1 and not is_code_c and 0<=win_b<len(cands)and cands[win_b].strip():
       sel={"index":win_b,"text":cands[win_b],"method":"race_first_done"}
      else:
       sel=select_fork_answer(cands,raw_last_user,mcp_sandbox=mcp_sandbox,select_best_fn=select_best_of_k)
       if not is_race and not is_code_c:
        sel=_critique_fork_split(cb,raw_last_user,cands,sel,obj.get("model",act_model_id),core_sid,post_think_temp=cprof.get("post_think_temp",0.15))
      si=sel["index"];text=sel["text"];fin=str((choices[si]if si<len(choices)else{}).get("finish_reason")or"stop")
      out_st={"model":act_model_id,"chat_strategy":("RACE_FORK4"if is_race else eff_strat),"stop_mode":stop_mode,"win_branch":si,"compute_mode":cprof["mode"],"compute_source":cprof["source"],"fork_branches":len(cands),"fork_selected":si,"fork_method":sel["method"],"eff_tok_s":fst.get("eff_tok_s",0.0),"fork_ms":fst.get("fork_ms",0.0),"total_tokens":fst.get("total_tokens",0),"ttft_ms":round((time.perf_counter()-t_chat0)*1000.0,2),"memory_hits":len(mem_recall.get("hits")or[]),"auto_woke":wake_info["auto_woke"],"wake_ms":wake_info["wake_ms"]}
      if dec is not None:out_st["system1"]=dec.to_dict()
      if fork_tk and"<think>"not in text and"</think>"in text:text="<think>\n"+text
      self._emit_chat_sse(text,fin,out_st,mem_recall,raw_last_user,session_id,sb_id,{"mode":f"fork:{cprof['mode']}","route":dec.route if dec else None,"fork_method":sel["method"]},{"mode":f"fork:{cprof['mode']}","sandbox_id":sb_id,"compute_source":cprof["source"],"fork_branches":len(cands),"fork_selected":si,"fork_method":sel["method"],"auto_woke":wake_info["auto_woke"]})
      final_reply_text=text;handled=True
     if not handled and not tools and use_mcp:
      text,fin,stats,mcp_meta=_run_mcp_chat_loop(cb,self.path,obj,mcp_hub,mcp_sandbox,categories=mcp_cats_req)
      out_st={**stats,**mcp_meta,"model":act_model_id,"ttft_ms":round((time.perf_counter()-t_chat0)*1000.0,2),"memory_hits":len(mem_recall.get("hits")or[]),"auto_woke":wake_info["auto_woke"],"wake_ms":wake_info["wake_ms"]}
      if dec is not None:out_st["system1"]=dec.to_dict()
      self._emit_chat_sse(text,fin,out_st,mem_recall,raw_last_user,session_id,sb_id,{"mode":"mcp","route":dec.route if dec else None},{"mode":"mcp","sandbox_id":sb_id,"route":dec.route if dec else None,"auto_woke":wake_info["auto_woke"]})
      final_reply_text=text;handled=True
     msgs_s=list(obj.get("messages")or[])
     need_smart=(smode=="verify")or(smode in("calc","auto")and _needs_calc_tool(msgs_s))or(smode in("code","auto")and _is_coding_prompt(msgs_s))
     if not handled and not tools and need_smart:
      msgs=msgs_s;calc_calls=0;did_verify=False;code_repairs=0;code_test="none";last_u=_last_user_text(msgs)
      if smode in("calc","auto")and _needs_calc_tool(msgs):
       c_obj=dict(obj);c_msgs=[{"role":m.get("role","user"),"content":m.get("content","")}for m in msgs]
       hint="\nYou may use `python_calc` for multi-step arithmetic, probability, or equation verification via:\n<tool_call>\n{\"name\": \"python_calc\", \"arguments\": {\"code\": \"...\"}}\n</tool_call>\n(`math`, `Fraction`, `Decimal`, `statistics`, `itertools` are pre-loaded; do not use `import`. Only call when numerical calculation helps.)"
       _prepend_sys(c_msgs,hint)
       c_obj["amaterasu_tool_json"]=True;text,fin,stats="","stop",{}
       for turn in range(3):
        c_obj["messages"]=c_msgs;text,fin,stats=_core_chat_collect(cb,self.path,c_obj)
        m=re.search(r"<tool_call>\s*(\{.*?\})\s*</tool_call>",text,re.S)
        if m and turn<2:
         try:
          tc=json.loads(m.group(1));args_d=tc.get("arguments",{})
          if isinstance(args_d,str):args_d=json.loads(args_d)
          if isinstance(tc,dict)and tc.get("name")=="python_calc":
           calc_out=_safe_python_calc(str(args_d.get("code","")));calc_calls+=1
           c_msgs.append({"role":"assistant","content":text[:m.end()]});c_msgs.append({"role":"user","content":f"<tool_response>\n{calc_out}\n</tool_response>"});continue
         except Exception:pass
        break
      else:text,fin,stats=_core_chat_collect(cb,self.path,obj)
      if smode in("code","auto")and _is_coding_prompt(msgs):
       py_code=_extract_python_code(text)
       if py_code:
        tests=_extract_prompt_tests(last_u);io_samps=[]if tests.strip()else _extract_public_io_samples(last_u)
        ok,err=_safe_python_test(py_code,tests,io_samples=io_samps);code_test="PASS"if ok else"FAIL"
        if not ok:
         cur_code,cur_err=py_code,err
         for _ in range(2):
          r_prm=f"Fix the bug in this Python solution.\n\nOriginal task:\n{last_u[-2500:]}\n\nFailing code:\n```python\n{cur_code}\n```\n\nError:\n{cur_err}\n\nOutput the complete corrected Python code inside a ```python code block."
          r_obj={"model":obj.get("model","amaterasu-base"),"user":f"{core_sid}_codefix","messages":[{"role":"user","content":r_prm}],"max_tokens":min(4096,max(1536,int(obj.get("max_tokens",1536)))),"temperature":0.0,"post_think_temp":cprof.get("post_think_temp",0.15),"enable_thinking":bool(obj.get("enable_thinking",True)),"thinking_budget":512}
          rt,rf,rs=_core_chat_collect(cb,self.path,r_obj);code_repairs+=1;py2=_extract_python_code(rt)
          if py2:
           ok2,err2=_safe_python_test(py2,tests,io_samples=io_samps)
           if ok2:text,fin,stats,code_test=rt,rf,rs,"PASS";break
           cur_code,cur_err=py2,err2
      if smode in("verify","auto")and code_test!="PASS":
       tf=int(stats.get("think_forced",0)or 0);tt=int(stats.get("think_tokens",0)or 0);tau=float(stats.get("tau",4.0)or 4.0)
       if tf!=0 or tt>=900 or tau<3.2 or fin!="stop":
        draft_ans=re.sub(r"<think>.*?</think>","",text,flags=re.S).strip()
        if not draft_ans:draft_ans=re.sub(r"^<think>\s*","",text).strip()[-1200:]
        if last_u and draft_ans:
         v_prm=f"{last_u}\n\nCandidate draft answer:\n{draft_ans[-2500:]}\n\nDouble-check all arithmetic, facts, and logic. Correct any errors and output ONLY the final verified answer in the exact requested format."
         v_obj={"model":obj.get("model","amaterasu-base"),"user":f"{core_sid}_verify","messages":[{"role":"user","content":v_prm}],"max_tokens":min(1024,int(obj.get("max_tokens",1024))),"temperature":obj.get("temperature",0),"enable_thinking":bool(obj.get("enable_thinking",True)),"thinking_budget":384}
         vt,vf,vs=_core_chat_collect(cb,self.path,v_obj)
         if vt.strip():text,fin,stats,did_verify=vt,vf,vs,True
      out_st={**stats,"model":act_model_id,"smart_mode":smode,"chat_strategy":"DIRECT","compute_mode":cprof["mode"],"compute_source":cprof["source"],"verified":did_verify,"calc_calls":calc_calls,"code_repairs":code_repairs,"code_test":code_test,"ttft_ms":round((time.perf_counter()-t_chat0)*1000.0,2),"memory_hits":len(mem_recall.get("hits")or[]),"auto_woke":wake_info["auto_woke"],"wake_ms":wake_info["wake_ms"]}
      if dec is not None:out_st["system1"]=dec.to_dict()
      self._emit_chat_sse(text,fin,out_st,mem_recall,raw_last_user,session_id,sb_id,{"mode":f"smart:{smode}","route":dec.route if dec else None},{"mode":f"smart:{smode}","sandbox_id":sb_id,"route":dec.route if dec else None,"auto_woke":wake_info["auto_woke"]})
      final_reply_text=text;handled=True
     if not handled:
      if tools:
       ts="\n".join(json.dumps(t,ensure_ascii=False)for t in tools);si=f"\nYou have access to these tools:\n<tools>\n{ts}\n</tools>\nTo call a tool, output:\n<tool_call>\n{{\"name\": \"...\", \"arguments\": {{...}}}}\n</tool_call>\n";ms=obj.get("messages",[])
       if ms and ms[0].get("role")=="system":ms[0]["content"]=ms[0].get("content","")+si
       else:ms.insert(0,{"role":"system","content":si})
       for m in ms:
        if m.get("role")=="tool":m["role"]="user";m["content"]=f"<tool_response>\n{m.get('content','')}\n</tool_response>"
       obj["messages"]=ms;obj["amaterasu_tool_json"]=True;rb=json.dumps(obj,ensure_ascii=False).encode("utf-8")
      else:
       rb=json.dumps(obj,ensure_ascii=False).encode("utf-8")
      rc=urllib.request.Request(f"{cb}{self.path}",data=rb,headers={"Content-Type":"application/json"},method="POST")
      self._sse_start();tbuf="";in_tc=False;tc_ix=0;acc_txt=[];ttft_ms=None
      def _write_sse(raw_bytes:bytes)->bool:
       try:self.wfile.write(raw_bytes);self.wfile.flush();return True
       except Exception:return False
      if mem_recall.get("hits"):
       if not _write_sse(f"data: {json.dumps({'amaterasu_memory_hits':{'hits':mem_recall['hits'],'recall_ms':mem_recall['recall_ms']}},ensure_ascii=False)}\n\n".encode("utf-8")):client_gone=True
      def emit_c(txt):
       nonlocal ttft_ms
       if txt:
        if ttft_ms is None:ttft_ms=round((time.perf_counter()-t_chat0)*1000.0,2)
        if not _write_sse(f"data: {json.dumps({'choices':[{'index':0,'delta':{'content':txt}}]},ensure_ascii=False)}\n\n".encode("utf-8")):return False
       return True
      with urllib.request.urlopen(rc,timeout=600)as r:
       while True:
        rl=r.readline()
        if not rl:break
        if client_gone:r.close();break
        if not tools:
         s_acc=rl.decode("utf-8",errors="replace").strip()
         if s_acc.startswith("data:")and s_acc[5:].strip()!="[DONE]":
          try:
           d_ct=((json.loads(s_acc[5:].strip()).get("choices")or[{}])[0].get("delta")or{}).get("content")
           if d_ct:
            acc_txt.append(d_ct)
            if ttft_ms is None:ttft_ms=round((time.perf_counter()-t_chat0)*1000.0,2)
          except Exception:pass
        if not tools and b'"amaterasu_stats"'not in rl:
         if rl.strip()==b"data: [DONE]":
          fu=_build_followups(raw_last_user,"".join(acc_txt))
          if not _write_sse(f"data: {json.dumps({'amaterasu_followups':fu},ensure_ascii=False)}\n\n".encode("utf-8")):client_gone=True;r.close();break
         if not _write_sse(rl):client_gone=True;r.close();break
         continue
        if not tools:
         s_raw=rl.decode("utf-8",errors="replace").strip()
         if s_raw.startswith("data:")and s_raw[5:].strip()!="[DONE]":
          try:
           ev_s=json.loads(s_raw[5:].strip())
           if isinstance(ev_s.get("amaterasu_stats"),dict):
            ev_s["amaterasu_stats"].update({"model":act_model_id,"chat_strategy":eff_strat,"compute_mode":cprof["mode"],"compute_source":cprof["source"],"fork_branches":1,"ttft_ms":ttft_ms or round((time.perf_counter()-t_chat0)*1000.0,2),"memory_hits":len(mem_recall.get("hits")or[]),"prewarm_hit":int(ev_s["amaterasu_stats"].get("pl_hits",0)or 0)>0,"send_mode":"delta"if session_id else"full"})
            rl=f"data: {json.dumps(ev_s,ensure_ascii=False)}\n\n".encode("utf-8")
          except Exception:pass
         if not _write_sse(rl):client_gone=True;r.close();break
         continue
        s=rl.decode("utf-8",errors="replace").strip()
        if s.startswith("data:")and s[5:].strip()!="[DONE]":
         try:
          ev=json.loads(s[5:].strip());ct=((ev.get("choices")or[{}])[0].get("delta")or{}).get("content")
          if ct:
           tbuf+=ct;acc_txt.append(ct)
           while True:
            if not in_tc:
             ix=tbuf.find("<tool_call>")
             if ix>=0:
              if not emit_c(tbuf[:ix]):client_gone=True;break
              tbuf=tbuf[ix+11:];in_tc=True
             else:
              if len(tbuf)>11:
               if not emit_c(tbuf[:-11]):client_gone=True;break
               tbuf=tbuf[-11:]
              break
            else:
             ex=tbuf.find("</tool_call>")
             if ex>=0:
              raw_tc=tbuf[:ex].strip();tbuf=tbuf[ex+12:];in_tc=False
              try:
               tc=json.loads(raw_tc);tco={"index":tc_ix,"id":f"call_{int(time.time()*1000)}_{tc_ix}","type":"function","function":{"name":tc.get("name",""),"arguments":json.dumps(tc.get("arguments",{}),ensure_ascii=False)}};tc_ix+=1
               if not _write_sse(f"data: {json.dumps({'choices':[{'index':0,'delta':{'tool_calls':[tco]}}]},ensure_ascii=False)}\n\n".encode("utf-8")):client_gone=True;break
              except Exception:
               if not emit_c(raw_tc):client_gone=True;break
             else:break
          elif(ev.get("choices")or[{}])[0].get("finish_reason"):
           if not in_tc and tbuf:emit_c(tbuf);tbuf=""
           if tc_ix>0:ev["choices"][0]["finish_reason"]="tool_calls"
           if isinstance(ev.get("amaterasu_stats"),dict):ev["amaterasu_stats"].update({"model":act_model_id,"compute_mode":cprof["mode"],"compute_source":cprof["source"],"ttft_ms":ttft_ms or round((time.perf_counter()-t_chat0)*1000.0,2),"memory_hits":len(mem_recall.get("hits")or[])})
           if not _write_sse(f"data: {json.dumps(ev,ensure_ascii=False)}\n\n".encode("utf-8")):client_gone=True;r.close();break
         except Exception:pass
        elif s=="data: [DONE]":
         if not in_tc and tbuf:emit_c(tbuf);tbuf=""
         if not _write_sse(b"data: [DONE]\n\n"):client_gone=True
         r.close();break
      final_reply_text="".join(acc_txt)
      if not client_gone and session_id and acc_txt:
       session_store.record_turn(str(session_id),raw_last_user,final_reply_text,meta={"mode":"direct","route":dec.route if dec else None},sandbox_id=sb_id)
       memory_tiers.archive_turn(sb_id,str(session_id),raw_last_user,final_reply_text)
       memory_tiers.save_state_via_core(cb,sb_id,str(session_id),act_model_id)
      session_store.log_audit("chat",{"mode":"direct","sandbox_id":sb_id,"aborted":client_gone,"route":dec.route if dec else None,"auto_woke":wake_info["auto_woke"]},session_id=str(session_id)if session_id else None)
    if not client_gone and rt_cfg["prewarm_mode"]=="ghost"and prewarm_req and raw_last_user and final_reply_text and not tools:
     resident.trigger_prewarm(build_prewarm_prompts(raw_last_user,final_reply_text),max_tokens=144,sandbox_id=sb_id)
    return
   try:
    with urllib.request.urlopen(urllib.request.Request(f"{cb}{self.path}",data=rb,headers={"Content-Type":"application/json"},method="POST"),timeout=30)as r:b=r.read();self.send_response(r.status);self._cors();self.send_header("Content-Type","application/json");self.end_headers();self.wfile.write(b)
   except Exception as e:self._json(502,{"error":str(e)})
 ipark_str=f"{int(idle_park_sec)}s"if idle_park_sec>0 else"OFF"
 auth_st="ON"if auth_mgr.auth_enabled else"OPEN"
 srv=ThreadingHTTPServer(("0.0.0.0",public_port),H);print(f"🚀 AMATERASU v6.0 Cockpit Gateway -> http://0.0.0.0:{public_port}/v1 (Auth={auth_st} | Compute={rt_cfg['compute_mode']} | Prewarm={rt_cfg['prewarm_mode']} | Smart={default_smart} | MCP={'ON' if enable_mcp else 'OFF'} | Router={'ON' if enable_router else 'OFF'} | IdlePark={ipark_str})")
 if on_server_ready is not None:on_server_ready(srv)
 try:srv.serve_forever()
 except KeyboardInterrupt:pass
 finally:ops_runner.close();resident.stop();memory_tiers.close();memory_kg.close();session_store.close();s1_router.close();mcp_hub.close();srv.server_close()

def _find_model_and_draft(args):
 eng=str(getattr(args,"engine","qwen3.8")or"qwen3.8").strip().lower()
 if eng=="qwen4":
  exe=BIN_DIR/"amaterasu_qwen4.exe"
  if not exe.exists():sys.exit("❌ 先に `python -B qwen4/qwen4_portable.py build` を実行してください。")
  amas=(sorted(MODELS_DIR.glob("qwen4-35b-a3b-hq-fast.ama"))or sorted(MODELS_DIR.glob("qwen4*hq-fast*.ama"))or sorted(MODELS_DIR.glob("*qwen4*.ama")))
  mp=Path(args.model)if getattr(args,"model",None)else(amas[0]if amas else None)
  if not mp or not mp.exists():sys.exit("❌ Qwen4 .ama モデルが見つかりません。")
  ple_arg=getattr(args,"ple",None)
  if ple_arg=="none":ple_p=None
  elif ple_arg:ple_p=str(Path(ple_arg)if Path(ple_arg).exists()else(MODELS_DIR/ple_arg))
  else:
   stem_ple=mp.with_suffix(".amaple");def_ple=MODELS_DIR/"qwen4-35b-a3b-int4-gptq.amaple";ples=sorted(MODELS_DIR.glob("*qwen4*.amaple"))
   ple_p=str(stem_ple)if stem_ple.exists()else(str(def_ple)if def_ple.exists()else(str(ples[0])if ples else None))
  mtp_arg=getattr(args,"mtp",None)or getattr(args,"draft",None)
  if mtp_arg=="none":dp=None
  elif mtp_arg:dp=str(Path(mtp_arg)if Path(mtp_arg).exists()else(MODELS_DIR/mtp_arg))
  else:
   is_lora="ja-lora"in mp.name.lower()
   cands=(sorted(MODELS_DIR.glob("*ja-lora*1207*.amamtp"))or sorted(MODELS_DIR.glob("*ja-lora*.amamtp")))if is_lora else(sorted(MODELS_DIR.glob("qwen4-35b-a3b.amamtp"))or sorted(MODELS_DIR.glob("*qwen4*.amamtp")))
   dp=str(cands[0])if cands else None
  kv_b=int(getattr(args,"kv_bits",16)or 16);kv_r=int(getattr(args,"kv_resident",16384)or 0)
  dk=int(getattr(args,"draft_k",4)if getattr(args,"draft_k",None)is not None else 4)
  dyn_k=float(getattr(args,"dyn_k",0.35)if getattr(args,"dyn_k",None)is not None else 0.35)
  ptt=getattr(args,"post_think_temp",0.15);jg=str(getattr(args,"ja_guard","auto")or"auto")
  ex=(["--no-park"]if getattr(args,"no_park",False)else[])+(["--ple",ple_p]if ple_p else[])+(["--mtp",dp]if dp else[])+["--kv-bits",str(kv_b)]+(["--kv-resident",str(kv_r)]if kv_r>0 else[])+["--draft-k",str(dk)]+(["--dyn-k",str(dyn_k)]if dyn_k>0.0 else[])+(["--post-think-temp",str(ptt)]if ptt is not None else[])+["--ja-guard",jg]+(["--eps",str(args.eps)]if getattr(args,"eps",0.0)>0.0 else[])+(["--answer-room",str(args.answer_room)]if getattr(args,"answer_room","off")!="off"else[])
  return exe,mp,dp,ex
 exe=BIN_DIR/"amaterasu.exe"
 if not exe.exists():sys.exit("❌ 先に `build` を実行してください。")
 amas=sorted(MODELS_DIR.glob("*super*.ama"))or sorted(MODELS_DIR.glob("*3.8*.ama"))or sorted(MODELS_DIR.glob("*.ama"));mp=Path(args.model)if getattr(args,"model",None)else(amas[0]if amas else None)
 if not mp or not mp.exists():sys.exit("❌ .ama モデルが見つかりません。")
 is_hyb="hybrid"in mp.name.lower()
 amads=(sorted(MODELS_DIR.glob("*hybrid*code-ft*.amae4"))or sorted(MODELS_DIR.glob("*hybrid*e4*.amae4")))if is_hyb else[p for p in sorted(MODELS_DIR.glob("*code-ft*.amae4"))if"hybrid"not in p.name.lower()]
 if not amads:amads=[p for p in(sorted(MODELS_DIR.glob("*code-ft*.amae4"))or sorted(MODELS_DIR.glob("*megajp*.amae4"))or sorted(MODELS_DIR.glob("*super*e4*.amae4"))or sorted(MODELS_DIR.glob("*.amae4")))if is_hyb or"hybrid"not in p.name.lower()]or sorted(MODELS_DIR.glob("*.amae4"))
 dp=getattr(args,"draft",None)
 is_bonsai="bonsai"in mp.name.lower()
 dp=None if(dp=="none"or(not dp and is_bonsai))else(str(amads[0])if(not dp and amads)else dp)
 is_df=bool(dp and not str(dp).lower().endswith(".amae4"))
 jps=(sorted(MODELS_DIR.glob("*hybrid*jp-ft*.amae4")))if is_hyb else[p for p in sorted(MODELS_DIR.glob("*jp-ft*.amae4"))if"hybrid"not in p.name.lower()]
 if not jps:jps=[p for p in sorted(MODELS_DIR.glob("*jp-ft*.amae4"))if is_hyb or"hybrid"not in p.name.lower()]
 djp=getattr(args,"draft_jp",None)
 djp=None if(djp=="none"or not dp or is_df)else(str(jps[0])if(not djp and jps and str(jps[0])!=str(dp))else djp)
 fks=(sorted(MODELS_DIR.glob("*hybrid*code-ubtree*.amae4")))if is_hyb else[p for p in sorted(MODELS_DIR.glob("*code-ubtree*.amae4"))if"hybrid"not in p.name.lower()]
 dfk=getattr(args,"draft_fork",None)
 dfk=None if(dfk=="none"or not dp or is_df)else(str(fks[0])if(not dfk and fks and str(fks[0])!=str(dp))else dfk)
 lp=getattr(args,"lora",None);lp=(Path(lp)if Path(lp).exists()else(MODELS_DIR/lp))if lp else None
 loop_p=getattr(args,"loop_adapter",None)
 if loop_p and loop_p!="none":
  loop_p=str(Path(loop_p))if Path(loop_p).exists()else str(USER_DATA_DIR/"looped_qwen38"/loop_p)
 ex=(["--no-park"]if getattr(args,"no_park",False)else[])+(["--draft",str(dp)]if dp else[])+(["--draft-jp",str(djp)]if djp else[])+(["--draft-fork",str(dfk)]if dfk else[])+(["--lora",str(lp)]if lp else[])+(["--lora-scale",str(args.lora_scale)]if lp and getattr(args,"lora_scale",1.0)!=1.0 else[])+(["--loop-adapter",str(loop_p)]if loop_p else[])+(["--loops",str(args.loops)]if getattr(args,"loops",None)is not None else[])+(["--loop-omega",str(args.loop_omega)]if getattr(args,"loop_omega",None)is not None else[])+(["--loop-ref",str(args.loop_ref)]if getattr(args,"loop_ref",None)is not None else[])+(["--loop-cd-think-only",str(args.loop_cd_think_only)]if getattr(args,"loop_cd_think_only",None)is not None else[])+(["--tree",str(args.tree)]if getattr(args,"tree",1)!=1 else[])+(["--eps",str(args.eps)]if getattr(args,"eps",0.0)>0.0 else[])+(["--ablate-alpha",str(args.ablate_alpha)]if getattr(args,"ablate_alpha",None)is not None else[])+(["--answer-room",str(args.answer_room)]if getattr(args,"answer_room","off")!="off"else[])+(["--no-session-affinity"]if getattr(args,"no_session_affinity",False)else[])
 return exe,mp,dp,ex

def cmd_serve(args):
 ensure_dirs();exe,mp,dp,ex=_find_model_and_draft(args);p2=NvapiP2Manager();p2.unlock_p2();ib,raw=getattr(args,"bench",False),getattr(args,"raw",False)
 rem_path=USER_DATA_DIR/"rem_hardneg.bin";os.environ["AMATERASU_REM_PATH"]=str(rem_path)
 def _sleep_rem():
  if not dp or not Path(str(dp)).exists()or not str(dp).lower().endswith(".amae4")or not rem_path.exists():
   return{"ok":False,"skipped":True,"reason":"no_data_or_draft"}
  return _run_rem_distill(data_path=rem_path,draft_path=Path(str(dp)))
 try:
  if ib or raw:subprocess.run([str(exe),str(mp),"--bench"if ib else str(args.port)]+ex)
  else:
   cp=args.port+1
   if str(ROOT_DIR)not in sys.path:sys.path.insert(0,str(ROOT_DIR))
   from amaterasu_agent import ModelProfileManager
   mm=ModelProfileManager(USER_DATA_DIR/"agent",MODELS_DIR,initial_model_path=str(mp),initial_draft_path=str(dp)if dp else None)
   is_q4=(str(getattr(args,"engine","qwen3.8")or"qwen3.8").strip().lower()=="qwen4")
   ctrl_ex=[];skip_n=False
   if is_q4:
    for tk in ex:
     if skip_n:skip_n=False;continue
     if tk in("--mtp","--dflash","--draft","--eps"):skip_n=True;continue
     if tk=="--no-park":continue
     ctrl_ex.append(tk)
   ctrl=CoreController(exe,cp,no_park=bool(getattr(args,"no_park",False)),tree=int(getattr(args,"tree",1)),eps=float(getattr(args,"eps",0.0)),model_mgr=mm,extra_args=ctrl_ex,is_qwen4=is_q4)
   ctrl.start({"model_path":str(mp),"draft_path":str(dp)if dp else""})
   use_mcp=getattr(args,"mcp",False)or getattr(args,"agent",False)
   use_router=getattr(args,"router",False)or getattr(args,"agent",False)
   idle_park=float(getattr(args,"idle_park",0.0)or 0.0)
   try:run_cockpit_gateway(args.port,cp,os.environ.get("AMATERASU_TOKEN"),getattr(args,"smart","off"),use_mcp,getattr(args,"mcp_config",None),use_router,idle_park,rem_distill_cb=_sleep_rem,default_compute_mode=getattr(args,"compute_mode","auto"),core_ctrl=ctrl,prewarm_mode_default=getattr(args,"prewarm_mode","prefix"))
   finally:ctrl.stop()
 finally:p2.restore()

def cmd_token(args):
 ensure_dirs()
 if str(ROOT_DIR)not in sys.path:sys.path.insert(0,str(ROOT_DIR))
 from amaterasu_agent import DeviceAuthManager,SandboxManager
 agent_dir=USER_DATA_DIR/"agent"
 auth=DeviceAuthManager(agent_dir,env_token=os.environ.get("AMATERASU_TOKEN"))
 sbm=SandboxManager(agent_dir,host_allowlist=[ROOT_DIR])
 act=args.token_cmd
 if act=="add":
  allowed=[s.strip()for s in args.allowed.split(",")if s.strip()]if args.allowed else None
  rec=auth.create_device(args.device_id,label=args.label or args.device_id,role=args.role,default_sandbox=args.sandbox,allowed_sandboxes=allowed)
  sbm.get_sandbox(rec["default_sandbox"])
  print(json.dumps(rec,ensure_ascii=False,indent=2))
 elif act=="list":
  print(json.dumps(auth.list_devices(),ensure_ascii=False,indent=2))
 elif act=="revoke":
  ok=auth.revoke_device(args.device_id)
  print(json.dumps({"revoked":ok,"device_id":args.device_id},ensure_ascii=False,indent=2))

def cmd_agent(args):
 args.mcp=not getattr(args,"no_mcp",False)
 args.router=not getattr(args,"no_router",False)
 args.raw=False;args.bench=False
 cmd_serve(args)

def cmd_profile(args):
 exe,mp,_,ex=_find_model_and_draft(args);p2=NvapiP2Manager();p2.unlock_p2()
 def ftool(nm):
  if shutil.which(nm):return nm
  for rt in(Path(r"C:\Program Files\NVIDIA Corporation"),Path(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA")):
   fs=sorted(rt.glob(f"**/{nm}.exe"),reverse=True)
   if fs:return str(fs[0])
  return None
 try:
  base=[str(exe),str(mp),"--profile"]+ex
  if args.mode=="stage":subprocess.run([str(exe),str(mp),"--bench"]+ex)
  elif args.mode=="nsys":
   t=ftool("nsys")
   if not t:sys.exit("❌ nsys.exe が見つかりません（Nsight Systems を導入するか `--mode stage` を使用）。")
   out=USER_DATA_DIR/"amaterasu_trace";subprocess.run([t,"profile","-o",str(out),"--force-overwrite","true","--stats=true"]+base)
  elif args.mode=="ncu":
   t=ftool("ncu")
   if not t:sys.exit("❌ ncu.exe が見つかりません（Nsight Compute を導入するか `--mode stage` を使用）。")
   out=USER_DATA_DIR/"amaterasu_ncu";subprocess.run([t,"--set","roofline","-k","regex:k_(f8m|i4m|rms|gqa1|dn)","-c","20","-o",str(out),"-f"]+base)
 finally:p2.restore()

def write_rem_hardneg(path:Path,hidden_size:int,records:list[tuple[int,int,bytes]])->None:
 path.parent.mkdir(parents=True,exist_ok=True);exp=2*int(hidden_size)
 with open(path,"wb")as f:
  f.write(struct.pack("<8sII",b"AMAHN01\x00",int(hidden_size),len(records)))
  for in_tok,true_tok,hb in records:
   if len(hb)!=exp:raise ValueError(f"Record bytes {len(hb)} != {exp}")
   f.write(struct.pack("<ii",int(in_tok),int(true_tok)));f.write(hb)

def read_rem_hardneg(path:Path)->tuple[int,list[tuple[int,int,bytes]]]:
 with open(path,"rb")as f:
  hdr=f.read(16)
  if len(hdr)<16:raise ValueError("Truncated AMAHN01 header")
  mg,H,cnt=struct.unpack("<8sII",hdr)
  if mg[:7]!=b"AMAHN01":raise ValueError(f"Invalid magic: {mg!r}")
  recs=[];rlen=8+2*H
  for _ in range(cnt):
   buf=f.read(rlen)
   if len(buf)<rlen:break
   in_t,tr_t=struct.unpack("<ii",buf[:8]);recs.append((in_t,tr_t,buf[8:]))
 return int(H),recs

def _run_rem_distill(data_path:Path|None=None,draft_path:Path|None=None,steps:int=40,lr:float=2e-4,min_samples:int=16,dry_run:bool=False)->dict:
 ensure_dirs();dp=Path(data_path)if data_path else(USER_DATA_DIR/"rem_hardneg.bin")
 if not dp.exists():return{"ok":False,"skipped":True,"reason":"no_rem_file","data_path":str(dp)}
 H,recs=read_rem_hardneg(dp)
 if len(recs)<min_samples:return{"ok":False,"skipped":True,"reason":"insufficient_samples","samples":len(recs),"min_samples":min_samples}
 if draft_path is None:
  cands=sorted(MODELS_DIR.glob("*code-ft*.amae4"))or sorted(MODELS_DIR.glob("*.amae4"))
  if not cands:return{"ok":False,"skipped":True,"reason":"no_amae4"}
  draft_path=cands[0]
 else:draft_path=Path(draft_path)
 if not draft_path.exists():return{"ok":False,"skipped":True,"reason":"draft_not_found","draft_path":str(draft_path)}
 hfmt="<8s19IQQff";dfmt="<96sII4Q6Q";hsz=struct.calcsize(hfmt);dsz=struct.calcsize(dfmt)
 with open(draft_path,"rb")as f:
  hv=struct.unpack(hfmt,f.read(hsz))
  if hv[0][:7]!=b"AMAE400":return{"ok":False,"error":"invalid AMAE400 header"}
  nt,p_off=hv[18],hv[19];tmap={}
  for _ in range(nt):
   tv=struct.unpack(dfmt,f.read(dsz));nm=tv[0].split(b"\x00",1)[0].decode("utf-8",errors="replace")
   tmap[nm]={"dt":tv[1],"sh":list(tv[3:7]),"doff":tv[7],"dlen":tv[8],"soff":tv[9],"slen":tv[10]}
  for rk in("efficient_lm_head_down_proj.weight","efficient_lm_head.weight"):
   if rk not in tmap:return{"ok":False,"error":f"missing {rk}"}
  dn_d=tmap["efficient_lm_head_down_proj.weight"];ef_d=tmap["efficient_lm_head.weight"]
  f.seek(p_off+dn_d["doff"]);dn_raw=f.read(dn_d["dlen"])
  f.seek(p_off+ef_d["doff"]);ef_raw=f.read(ef_d["dlen"])
  ef_sc_raw=b""
  if ef_d["slen"]>0:f.seek(p_off+ef_d["soff"]);ef_sc_raw=f.read(ef_d["slen"])
 import torch,torch.nn.functional as F,numpy as np
 dev="cuda"if torch.cuda.is_available()else"cpu"
 h_np=np.frombuffer(b"".join(r[2]for r in recs),dtype=np.float16).reshape(len(recs),H).copy()
 tgt_np=np.array([r[1]for r in recs],dtype=np.int64)
 R,Hk=int(dn_d["sh"][0]),int(dn_d["sh"][1])
 if Hk!=H:return{"ok":False,"error":f"H mismatch {Hk}!={H}"}
 w_dn0=torch.from_numpy(np.frombuffer(dn_raw,dtype=np.float16).reshape(R,H).copy()).to(dev,torch.float32)
 V=int(ef_d["sh"][0])
 if ef_d["dt"]==1:
  ef_u8=torch.from_numpy(np.frombuffer(ef_raw,dtype=np.uint8).reshape(V,R).copy()).to(dev)
  ef_sc=torch.from_numpy(np.frombuffer(ef_sc_raw,dtype=np.float16).copy()).to(dev,torch.float32)[:,None]if ef_sc_raw else torch.ones((V,1),device=dev,dtype=torch.float32)
  e_w=ef_u8.view(torch.float8_e4m3fn).to(torch.float32)*ef_sc;del ef_u8,ef_sc
 else:
  e_w=torch.from_numpy(np.frombuffer(ef_raw,dtype=np.float16).reshape(V,R).copy()).to(dev,torch.float32)
 hx=torch.from_numpy(h_np).to(dev,torch.float32);ty=torch.from_numpy(tgt_np).to(dev)
 split=max(1,int(len(recs)*0.8))if len(recs)>=20 else len(recs)
 tr_x,tr_y=hx[:split],ty[:split];va_x,va_y=(hx[split:],ty[split:])if len(recs)>=20 else(hx,ty)
 w_dn=torch.nn.Parameter(w_dn0.clone());opt=torch.optim.AdamW([w_dn],lr=float(lr),weight_decay=0.0)
 @torch.no_grad()
 def eval_m(w):
  tot_l,hits,tot=0.0,0,0
  for i in range(0,len(va_x),32):
   xb,yb=va_x[i:i+32],va_y[i:i+32];lg=F.linear(F.linear(xb,w),e_w)
   tot_l+=F.cross_entropy(lg,yb,reduction="sum").item();top=lg.topk(min(128,V),dim=-1).indices
   hits+=(top==yb[:,None]).any(dim=-1).sum().item();tot+=len(yb)
  return tot_l/max(1,tot),100.0*hits/max(1,tot)
 l0,r0=eval_m(w_dn)
 for _ in range(int(steps)):
  idx=torch.randint(0,len(tr_x),(min(32,len(tr_x)),),device=dev)
  xb,yb=tr_x[idx],tr_y[idx];opt.zero_grad()
  lg=F.linear(F.linear(xb,w_dn),e_w)
  loss=F.cross_entropy(lg,yb)+1e-3*((w_dn-w_dn0)**2).mean()
  loss.backward();torch.nn.utils.clip_grad_norm_([w_dn],1.0);opt.step()
 l1,r1=eval_m(w_dn)
 adopted=(not dry_run)and(l1<l0)and(r1>=r0)
 if adopted:
  new_bytes=w_dn.detach().to(torch.float16).contiguous().cpu().numpy().tobytes()
  if len(new_bytes)!=dn_d["dlen"]:return{"ok":False,"error":"packed byte length mismatch"}
  bak=draft_path.with_suffix(draft_path.suffix+".bak")
  if not bak.exists():shutil.copy2(draft_path,bak)
  tmp=draft_path.with_suffix(draft_path.suffix+".tmp")
  shutil.copy2(draft_path,tmp)
  with open(tmp,"r+b")as tf:tf.seek(p_off+dn_d["doff"]);tf.write(new_bytes);tf.flush()
  os.replace(tmp,draft_path)
  try:
   done_p=dp.with_suffix(".applied.bin")
   if done_p.exists():done_p.unlink()
   os.replace(dp,done_p)
  except Exception:pass
 del w_dn,w_dn0,e_w,hx,ty,tr_x,tr_y,va_x,va_y,opt
 if torch.cuda.is_available():torch.cuda.empty_cache()
 print(f"🌙 [REM-DISTILL] n={len(recs)} (val={len(recs)-split if len(recs)>=20 else len(recs)}) | loss: {l0:.4f}->{l1:.4f} | R@128: {r0:.1f}%->{r1:.1f}% | adopted={adopted}")
 return{"ok":True,"samples":len(recs),"loss_before":round(l0,5),"loss_after":round(l1,5),"recall128_before":round(r0,2),"recall128_after":round(r1,2),"adopted":adopted,"draft_path":str(draft_path)}

def cmd_rem_distill(args):
 res=_run_rem_distill(data_path=Path(args.data)if args.data else None,draft_path=Path(args.draft)if args.draft else None,steps=args.steps,lr=args.lr,min_samples=args.min_samples,dry_run=args.dry_run)
 print(json.dumps(res,ensure_ascii=False,indent=2))

def cmd_gpu_toggle(mode:str,port:int):
 hdrs={"Authorization":f"Bearer {os.environ['AMATERASU_TOKEN']}"}if os.environ.get("AMATERASU_TOKEN")else{}
 with urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}/v1/system/{mode}",data=b"{}",headers=hdrs,method="POST"),timeout=10)as res:print(f"⚡ [{mode.upper()}] -> {res.read().decode('utf-8')}")

def cmd_evacuate(args):
 subprocess.run(["taskkill","/IM","amaterasu.exe","/F"],capture_output=True);time.sleep(1)
 if args.backup_to:
  dest=Path(args.backup_to);dest.mkdir(parents=True,exist_ok=True);arc=dest/f"AMATERASU_Takeout_{time.strftime('%Y%m%d_%H%M%S')}.tar"
  with tarfile.open(arc,"w")as tar:
   for fn in("amaterasu_portable.py","core","README.md","amaterasu_bench","amaterasu_agent","scripts","amaterasu_eval.py"):
    fp=ROOT_DIR/fn
    if fp.exists():tar.add(fp,arcname=fn)
   if(WORKSPACE_DIR/"archive"/"amaterasu_eval.py").exists():tar.add(WORKSPACE_DIR/"archive"/"amaterasu_eval.py",arcname="workspace/archive/amaterasu_eval.py")
   for sub in(BIN_DIR,USER_DATA_DIR):
    if sub.exists():tar.add(sub,arcname=f"workspace/{sub.name}")
   if args.include_models and MODELS_DIR.exists():tar.add(MODELS_DIR,arcname="workspace/models")
  print(f"✅ バックアップ完了: {arc}")
 if not args.wipe_pc or input("⚠️ 完全消去しますか？ [yes/NO]: ").strip().lower()!="yes":return
 if MANIFEST_FILE.exists():
  for pkg in reversed(json.loads(MANIFEST_FILE.read_text(encoding="utf-8")).get("winget_installed_by_us",[])):subprocess.run(["winget","uninstall","--id",pkg,"-e","--silent"],check=False)
 for rt,_,fs in os.walk(USER_DATA_DIR):
  for fn in fs:
   fp=Path(rt)/fn
   try:
    sz=fp.stat().st_size
    if 0<sz<=64*1024*1024:
     with open(fp,"r+b")as f:f.write(b"\x00"*sz);f.flush()
    fp.unlink()
   except Exception:pass
 shutil.rmtree(WORKSPACE_DIR,ignore_errors=True);print("✨ 完全撤収完了！")

def main():
 ap=argparse.ArgumentParser(description="AMATERASU-4090/4060 v6.0");sub=ap.add_subparsers(dest="cmd",required=True)
 def add_rt(p):p.add_argument("--engine",choices=("qwen3.8","qwen4"),default="qwen3.8");p.add_argument("--model",default=None);p.add_argument("--draft",default=None);p.add_argument("--draft-jp",default=None);p.add_argument("--draft-fork",default=None);p.add_argument("--ple",default=None);p.add_argument("--mtp",default=None);p.add_argument("--kv-bits",type=int,choices=(4,16),default=16);p.add_argument("--kv-resident",type=int,default=16384);p.add_argument("--draft-k",type=int,default=4);p.add_argument("--dyn-k",type=float,default=0.35);p.add_argument("--post-think-temp",type=float,default=0.15);p.add_argument("--ja-guard",choices=("auto","on","off"),default="auto");p.add_argument("--lora",default=None);p.add_argument("--lora-scale",type=float,default=1.0);p.add_argument("--loop-adapter",default=None);p.add_argument("--loops",type=int,default=None);p.add_argument("--loop-omega",type=float,default=None);p.add_argument("--loop-ref",choices=("prev","first"),default=None);p.add_argument("--loop-cd-think-only",type=int,choices=(0,1),default=None);p.add_argument("--no-park",action="store_true");p.add_argument("--tree",type=int,choices=(0,1,2,4,12,16,24,31),default=1);p.add_argument("--eps",type=float,default=0.0);p.add_argument("--ablate-alpha",type=float,default=None);p.add_argument("--answer-room",default="off");p.add_argument("--no-session-affinity",action="store_true")
 sub.add_parser("setup");p_bd=sub.add_parser("build");p_bd.add_argument("--exe-only",action="store_true");p_bd.add_argument("--clean",action="store_true")
 add_rt(sub.add_parser("bench"));p_sv=sub.add_parser("serve");add_rt(p_sv);p_sv.add_argument("--port",type=int,default=18500);p_sv.add_argument("--raw",action="store_true");p_sv.add_argument("--smart",nargs="?",const="auto",default="off",choices=("off","calc","verify","code","auto"));p_sv.add_argument("--compute-mode",choices=("auto","fast","balanced","deep","off"),default="auto");p_sv.add_argument("--prewarm-mode",choices=("off","prefix","ghost"),default="prefix");p_sv.add_argument("--mcp",action="store_true");p_sv.add_argument("--mcp-config",default=None);p_sv.add_argument("--router",action="store_true");p_sv.add_argument("--agent",action="store_true");p_sv.add_argument("--idle-park",type=float,default=0.0)
 p_ag=sub.add_parser("agent");add_rt(p_ag);p_ag.add_argument("--port",type=int,default=18500);p_ag.add_argument("--idle-park",type=float,default=300.0);p_ag.add_argument("--smart",nargs="?",const="auto",default="off",choices=("off","calc","verify","code","auto"));p_ag.add_argument("--compute-mode",choices=("auto","fast","balanced","deep","off"),default="auto");p_ag.add_argument("--prewarm-mode",choices=("off","prefix","ghost"),default="prefix");p_ag.add_argument("--mcp-config",default=None);p_ag.add_argument("--no-mcp",action="store_true");p_ag.add_argument("--no-router",action="store_true")
 p_tk=sub.add_parser("token");tk_sub=p_tk.add_subparsers(dest="token_cmd",required=True)
 p_tka=tk_sub.add_parser("add");p_tka.add_argument("device_id");p_tka.add_argument("--label",default="");p_tka.add_argument("--role",choices=("admin","guest"),default="admin");p_tka.add_argument("--sandbox",default="sb_default");p_tka.add_argument("--allowed",default=None)
 tk_sub.add_parser("list")
 p_tkr=tk_sub.add_parser("revoke");p_tkr.add_argument("device_id")
 p_pr=sub.add_parser("profile");add_rt(p_pr);p_pr.add_argument("--mode",choices=("stage","nsys","ncu"),default="stage")
 p_cv=sub.add_parser("convert");p_cv.add_argument("--repo",default="Qwen/Qwen3.8-27B");p_cv.add_argument("--model-dir",default=None);p_cv.add_argument("--out",default=None);p_cv.add_argument("--profile",choices=("safe","ultra","turbo","hybrid","hybrid-v2"),default="safe");p_cv.add_argument("--lora",default=None);p_cv.add_argument("--lora-scale",type=float,default=1.0);p_cv.add_argument("--int3-map",default=None);p_cv.add_argument("--int3-k",type=int,default=0);p_cv.add_argument("--i3-gptq-cache",default=None);p_cv.add_argument("--lmhead-split",default=None);p_cv.add_argument("--lmhead-cold-quant",choices=("int3","int4"),default="int4")
 p_e4=sub.add_parser("convert-eagle4");p_e4.add_argument("--repo",default="EAGLE-Corp/Qwen3.8-27B-EAGLE4");p_e4.add_argument("--model-dir",default=None);p_e4.add_argument("--out",default=None)
 p_df=sub.add_parser("convert-dflash");p_df.add_argument("--repo",default="z-lab/Qwen3.8-27B-DFlash2");p_df.add_argument("--model-dir",default=None);p_df.add_argument("--out",default=None);p_df.add_argument("--block-size",type=int,default=None);p_df.add_argument("--int4-attn",action="store_true")
 p_bn=sub.add_parser("convert-bonsai");p_bn.add_argument("--repo",default="prism-ml/Ternary-Bonsai-2.5-27B-GGUF");p_bn.add_argument("--gguf",default="Ternary-Bonsai-2.5-27B-PTQ1_0.gguf");p_bn.add_argument("--gguf-path",default=None);p_bn.add_argument("--ablate-url",default="https://raw.githubusercontent.com/Continuum-AI-Corp/OrcaBonsai2.5-27B-Uncensored/main/directions/refusal_dir_fp32.bin");p_bn.add_argument("--ablate-path",default=None);p_bn.add_argument("--out",default=None);p_bn.add_argument("--pack",choices=("t175","t2"),default="t175")
 p_lr=sub.add_parser("convert-lora");p_lr.add_argument("--repo",default="harness-hub/Qwen3.8-27B-super-adapter");p_lr.add_argument("--lora-dir",default=None);p_lr.add_argument("--out",default=None);p_lr.add_argument("--rank",type=int,default=32);p_lr.add_argument("--dtype",choices=("fp8","fp16"),default="fp8")
 p_rm=sub.add_parser("rem-distill");p_rm.add_argument("--data",default=None);p_rm.add_argument("--draft",default=None);p_rm.add_argument("--steps",type=int,default=40);p_rm.add_argument("--lr",type=float,default=2e-4);p_rm.add_argument("--min-samples",type=int,default=16);p_rm.add_argument("--dry-run",action="store_true")
 p_evl=sub.add_parser("eval");p_evl.add_argument("bench_args",nargs=argparse.REMAINDER)
 for nm in("park","wake"):sub.add_parser(nm).add_argument("--port",type=int,default=18500)
 p_ev=sub.add_parser("evacuate");p_ev.add_argument("--backup-to",default=None);p_ev.add_argument("--include-models",action="store_true");p_ev.add_argument("--wipe-pc",action="store_true")
 p_cd=sub.add_parser("code");p_cd.add_argument("code_args",nargs=argparse.REMAINDER)
 a=ap.parse_args()
 {"setup":cmd_setup,"build":cmd_build,"bench":lambda x:(setattr(x,"port",18500),setattr(x,"bench",True),cmd_serve(x)),"serve":cmd_serve,"agent":cmd_agent,"token":cmd_token,"profile":cmd_profile,"convert":cmd_convert,"convert-eagle4":cmd_convert_eagle4,"convert-dflash":cmd_convert_dflash,"convert-bonsai":cmd_convert_bonsai,"convert-lora":cmd_convert_lora,"rem-distill":cmd_rem_distill,"eval":lambda x:sys.exit(subprocess.run([sys.executable,"-B",str(ROOT_DIR/"amaterasu_bench"/"bench.py")]+(x.bench_args[1:]if x.bench_args[:1]==["--"]else x.bench_args)).returncode),"park":lambda x:cmd_gpu_toggle("park",x.port),"wake":lambda x:cmd_gpu_toggle("wake",x.port),"evacuate":cmd_evacuate,"code":lambda x:(sys.path.insert(0,str(ROOT_DIR)) if str(ROOT_DIR) not in sys.path else None,sys.exit(__import__("amaterasu_agent.cli",fromlist=["main"]).main(x.code_args[1:]if x.code_args[:1]==["--"]else x.code_args)))}[a.cmd](a)

if __name__=="__main__":main()
