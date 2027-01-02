# Z model.onnx (FP32) odtworz model.safetensors (BF16) bez pobierania. Dowodem jest zgodny SHA-256 oryginalu.
import sys,json,hashlib,shutil
from pathlib import Path
import numpy as np, onnx
from onnx import numpy_helper as nh
src,out=Path(sys.argv[1]),Path(sys.argv[2])
WANT='5af571cbf074e6d21a03528d2330792e532ca608f24ac70a143f6b369968ab8c'
g=onnx.load(str(src/'onnx/model.onnx'),load_external_data=False).graph
T={t.name:t for t in g.initializer}
names=sorted(n for n in T if 'layers.0.' in n or 'embed' in n or 'norm' in n and 'layers.' not in n or 'final' in n)
print(len(T),*names,sep='\n ')
res={}; bad=0
def put(name,a):
    global bad
    b=np.ascontiguousarray(a,'<f4').view('<u4'); bad+=int((b&0xffff).any()); res[name]=((b>>16).astype('<u2'),list(a.shape))
emb=[n for n in T if 'embed_tokens' in n]; fin=[n for n in T if 'final_norm' in n or n=='model.norm.weight']
assert len(emb)==1 and len(fin)==1,(emb,fin)
put('model.embed_tokens.weight',nh.to_array(T[emb[0]])); put('model.norm.weight',nh.to_array(T[fin[0]]))
for i in range(30):
    p=f'model.layers.{i}.'
    for n in ('input_layernorm','post_attention_layernorm'): put(p+n+'.weight',nh.to_array(T[p+n+'.weight']))
    for n in 'qkvo': put(p+f'self_attn.{n}_proj.weight',nh.to_array(T[p+f'attn.{n}_proj.MatMul.weight']).T)
    for n in ('gate','up','down'): put(p+f'mlp.{n}_proj.weight',nh.to_array(T[p+f'mlp.{n}_proj.MatMul.weight']).T)
print('tablic',len(res),'z niezerowa dolna polowa FP32:',bad)
assert not bad
head={'__metadata__':{'format':'pt'}}; pos=0
for n in sorted(res):
    size=res[n][0].nbytes; head[n]=dict(dtype='BF16',shape=res[n][1],data_offsets=[pos,pos+size]); pos+=size
h=json.dumps(head,separators=(',',':')).encode(); h+=b' '*(-len(h)%8)
f=out/'model.safetensors'
with open(f,'wb') as o:
    o.write(len(h).to_bytes(8,'little')); o.write(h)
    for n in sorted(res): o.write(res[n][0].tobytes())
got=hashlib.file_digest(open(f,'rb'),'sha256').hexdigest()
print(f.stat().st_size,got,'ZGODNY Z ORYGINALEM' if got==WANT else 'INNY SKROT')
for n in ('config.json','tokenizer.json'): shutil.copyfile(src/n,out/n); print(n,hashlib.sha256((out/n).read_bytes()).hexdigest())
