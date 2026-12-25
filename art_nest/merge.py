"""Bounded streaming safetensors task arithmetic, no pickle or model code execution."""
from pathlib import Path
import os, json, struct, hashlib, math, shutil
import numpy as np
LIMIT = 3_000_000_000  # 0.8B first pilot; measured capacity before raising
CHUNK = 1_048_576
DT = {"BF16":("<u2",2), "F16":("<f2",2), "F32":("<f4",4)}
AUX = {"config.json","tokenizer.json","tokenizer_config.json","special_tokens_map.json",
       "added_tokens.json","generation_config.json","vocab.json","merges.txt","tokenizer.model","chat_template.jinja","vocab.txt"}

def digest(p):
    h=hashlib.sha256()
    with open(p,"rb") as f:
        for b in iter(lambda:f.read(8<<20),b""): h.update(b)
    return h.hexdigest()

def config(p):
    c=json.loads((p/"config.json").read_text())
    if not isinstance(c,dict) or not c.get("model_type") or c.get("quantization_config") or c.get("auto_map"):
        raise ValueError("Only native unquantized Hugging Face models are supported.")
    for k in ("_name_or_path","transformers_version","torch_dtype","dtype"): c.pop(k,None)
    return c

def inventory(p):
    p=Path(p)
    if not p.is_dir() or p.is_symlink() or any(f.is_symlink() for f in p.iterdir()):
        raise ValueError("Model folder must contain regular files.")
    c=config(p)
    tok={f.name:digest(f) for f in p.iterdir() if f.name in AUX-{"config.json","generation_config.json"} and f.is_file()}
    if not tok or not any(k in tok for k in ("tokenizer.json","tokenizer.model","vocab.json","vocab.txt")):
        raise ValueError("Tokenizer files are required.")
    if (p/"adapter_config.json").exists(): raise ValueError("Fold each LoRA into full weights first.")
    files=sorted(p.glob("*.safetensors")); tensors={}
    if not files: raise ValueError("Upload full safetensors weights, not GGUF.")
    if sum(f.stat().st_size for f in files)>LIMIT: raise ValueError("Pilot limit: 3 GB per model.")
    for f in files:
        size=f.stat().st_size
        with f.open("rb") as s:
            raw=s.read(8)
            if len(raw)!=8: raise ValueError("Invalid tensor header.")
            n=struct.unpack("<Q",raw)[0]
            if n>16_000_000 or n>size-8: raise ValueError("Invalid tensor header length.")
            h=json.loads(s.read(n))
        bounds=[]
        for k,v in h.items():
            if k=="__metadata__": continue
            dt=v["dtype"]; shape=v["shape"]; off,end=v["data_offsets"]
            if dt not in DT or not isinstance(shape,list) or len(shape)>8 or any(type(x)!=int or x<0 for x in shape):
                raise ValueError("Only BF16, F16 and F32 numeric tensors are supported.")
            if type(off)!=int or type(end)!=int or off<0 or end<off or end-off!=math.prod(shape)*DT[dt][1] or end>size-8-n or k in tensors:
                raise ValueError("Invalid or duplicate tensor: "+k)
            tensors[k]=(f,8+n+off,dt,shape,end-off); bounds.append((off,end))
        last=0
        for off,end in sorted(bounds):
            if off!=last: raise ValueError("Invalid tensor offsets.")
            last=end
        if last!=size-8-n: raise ValueError("Unaccounted tensor bytes.")
    if not tensors: raise ValueError("No tensors found.")
    index=p/"model.safetensors.index.json"
    if index.exists():
        mapping=json.loads(index.read_text())["weight_map"]
        if mapping!={k:v[0].name for k,v in tensors.items()}: raise ValueError("Shard index does not match weights.")
    elif len(files)>1: raise ValueError("Sharded checkpoints require their index file.")
    return c,tok,tensors

def signature(inv): return {k:(v[2],v[3],v[4]) for k,v in inv[2].items()}
def fp(a,dt):
    if dt=="BF16": return (a.astype(np.uint32)<<16).view(np.float32)
    return a.astype(np.float32)
def encode(a,dt):
    if not np.isfinite(a).all(): raise ValueError("Non-finite merge result.")
    if dt=="BF16":
        u=a.view(np.uint32); out=((u+0x7fff+((u>>16)&1))>>16).astype("<u2")
        if not np.isfinite(fp(out,dt)).all(): raise ValueError("BF16 overflow.")
        return out
    out=a.astype(DT[dt][0])
    if not np.isfinite(out).all(): raise ValueError("Output overflow.")
    return out
def fingerprint(p):
    return {f.name:digest(f) for f in sorted(Path(p).iterdir()) if f.is_file() and (f.name in AUX or f.suffix==".safetensors" or f.name=="model.safetensors.index.json")}

def merge(base,mom,dad,out,mode,progress=lambda *a:None):
    if mode not in ("add","average"): raise ValueError("Unknown merge.")
    paths=list(map(Path,(base,mom,dad))); out=Path(out)
    progress("validating",0,0,"Checking matching architecture, tokenizer and weights")
    inv=[inventory(p) for p in paths]
    if any(v[0]!=inv[0][0] or v[1]!=inv[0][1] or signature(v)!=signature(inv[0]) for v in inv[1:]):
        raise ValueError("Parents must match the base configuration, tokenizer, tensors, shapes and precision.")
    original=[fingerprint(p) for p in paths]
    total=sum(v[4] for v in inv[0][2].values())
    if shutil.disk_usage(out.parent).free<total*2+(1<<30): raise ValueError("Insufficient free storage for child and download.")
    out.mkdir(); header={"__metadata__":{"format":"pt"}}; offset=0
    for k,v in sorted(inv[0][2].items()):
        header[k]={"dtype":v[2],"shape":v[3],"data_offsets":[offset,offset+v[4]]}; offset+=v[4]
    data=json.dumps(header,separators=(",",":")).encode(); data+=b" "*((-len(data))%8)
    written=0; overlap=opposing=moved=0
    result=out/"model.safetensors"
    with result.open("xb") as dst:
        dst.write(struct.pack("<Q",len(data)));dst.write(data)
        for k, v in sorted(inv[0][2].items()):
            dt=v[2];typ,sz=DT[dt]
            maps=[np.memmap(x[2][k][0],mode="r",dtype=typ,offset=x[2][k][1],shape=(v[4]//sz,)) for x in inv] if v[4] else []
            for j in range(0,v[4]//sz,CHUNK):
                b,m,d=[fp(z[j:j+CHUNK],dt) for z in maps]
                if not all(np.isfinite(z).all() for z in (b,m,d)): raise ValueError("Non-finite parent weights.")
                a=m-b;c=d-b
                overlap+=int(np.count_nonzero((a!=0)&(c!=0)))
                opposing+=int(np.count_nonzero((a!=0)&(c!=0)&(np.signbit(a)!=np.signbit(c))))
                f=np.where(a==0,d,np.where(c==0,m,b+(a+c))) if mode=="add" else b+np.float32(.5)*(a+c)
                raw=encode(f,dt); moved+=int(np.count_nonzero(raw!=maps[0][j:j+CHUNK]))
                dst.write(raw.tobytes());written+=raw.nbytes
                progress("merging",written,total,k)
            del maps
        dst.flush();os.fsync(dst.fileno())
    progress("verifying",total,total,"Checking saved tensor layout and parents")
    for f in paths[0].iterdir():
        if f.name in AUX: shutil.copy2(f,out/f.name)
    if signature(inventory(out))!=signature(inv[0]): raise ValueError("Child tensor layout differs.")
    if original!=[fingerprint(p) for p in paths]: raise ValueError("Parent checkpoint changed during incubation. Retry with stable files.")
    receipt={"method":mode,"base_sha256":original[0],"mom_sha256":original[1],"dad_sha256":original[2],
             "child_sha256":digest(result),"parameters":sum(math.prod(v[3]) for v in inv[0][2].values()),
             "changed":moved,"overlap":overlap,"opposing":opposing,"meaning_test":"not run",
             "lineage":"Owner attests shared base; tensor/metadata compatibility verified."}
    (out/"nest-lineage.json").write_text(json.dumps(receipt,indent=2))
    return receipt
