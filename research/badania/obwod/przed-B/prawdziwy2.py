import sys,hashlib,numpy as np,onnx
from onnx import numpy_helper as nh
B='<brudnopis>/'
sys.path[:0]=[B+'etapa/reader-A-ms15-d64',B+'obwod/research/debugger']
import reader,ms15; onnx.checker.check_model=lambda m:None  # tylko w tej probie
m=onnx.load(sys.argv[1],load_external_data=False); g=m.graph
keep=('layers.14.','layers.15.','layers.16.','layers.17.')
tab={}
for t in g.initializer:
    if t.name in('cos_cache','sin_cache'): tab[t.name]=nh.to_array(t).copy()
    if t.data_type==1 and not any(k in t.name for k in keep): t.CopyFrom(nh.from_array(np.zeros(1,np.float32),t.name))
raw=m.SerializeToString(); del m; sha=hashlib.sha256(raw).hexdigest()
print('zmniejszony graf',len(raw))
cfg=reader.Config(layers=30,width=576,heads=9,kv_heads=3,head_dim=64,ffn=1536,vocab=49152,epsilon=1e-5,theta=100000.)
L='/model/layers.%d/'
b=ms15.Bindings15('model.layers.14.post_attention_layernorm.weight','model.layers.14.mlp.down_proj.MatMul.weight','model.layers.15.mlp.up_proj.MatMul.weight','model.layers.15.mlp.gate_proj.MatMul.weight','position_ids','cos_cache','sin_cache','/model/attn_mask_reformat/attn_mask_subgraph/Sub/Cast/output_0','/model/attn_mask_reformat/attn_mask_subgraph/Gather/Cast/output_0',L%15+'post_attention_layernorm/output_3',L%16+'input_layernorm/output_0',0)
try:
    s=ms15.read_ms15(raw,cfg,bindings=b,expected_sha256=sha); print('ms15 OK',s.x15,s.residual_to16)
    G={t.name:t for t in onnx.ModelProto.FromString(raw).graph.initializer}
    for k,v in s.weights.items():
        n=k if 'norm' in k else k.replace('self_attn','attn').replace('.weight','.MatMul.weight')
        a=nh.to_array(G[n]); print(k,v.shape,np.array_equal(v,a.T))
except Exception as e: print('ms15 STOP',type(e).__name__,e)
gr=reader._Graph(raw,sha)
for role,name,op,pos in(('emb','model.embed_tokens.weight','Gather',(0,)),('n1 L0','model.layers.0.input_layernorm.weight','Mul',(0,1)),('n1 L16','model.layers.16.input_layernorm.weight','Mul',(0,1)),('q L17','model.layers.17.attn.q_proj.MatMul.weight','MatMul',(1,))):
    try: gr.use(name,op,pos); print('reader.use',role,'OK')
    except Exception as e: print('reader.use',role,'STOP',e)
lin={reader.key(16,r):gr.use(f'model.layers.16.attn.{r}_proj.MatMul.weight','MatMul',(1,)) for r in 'qkvo'}
try: reader._verify_attention(gr,cfg,lin,16); print('uwaga OK')
except Exception as e: print('reader uwaga STOP',e)
from netdbg import model as dm
import inspect; print(inspect.signature(dm.rope)); print(inspect.getsource(dm.rope))
pos=np.arange(64)
inv=1/100000.**(np.arange(0,64,2)/64)
for n,f in(('cos_cache',np.cos),('sin_cache',np.sin)): print(n,tab[n].shape,'max roznica do wzoru theta 1e5, pozycje 0-63:',np.abs(tab[n][:64]-f(pos[:,None]*inv)).max())
np.savez(B+'etapa/rope.npz',**{k:v[:64] for k,v in tab.items()})
