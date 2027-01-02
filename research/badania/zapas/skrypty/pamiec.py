# Siec losowa wielkosci SmolLM2: szczyt pamieci i czas jednego przebiegu dla N ciagow. Bez prawdziwych wag.
import sys,time,json,ctypes
from ctypes import wintypes as w
from pathlib import Path
dbg,folder,n=sys.argv[1],Path(sys.argv[2]),int(sys.argv[3]); sys.path[:0]=[dbg,'E:/AIM/work/dev6/tokenizers314']
import numpy as np
from tokenizers import Tokenizer
from netdbg.model import Model,Config
from netdbg.session import Session
from netdbg import backups
class P(ctypes.Structure): _fields_=[('cb',w.DWORD),('f',w.DWORD)]+[(x,ctypes.c_size_t) for x in ('peak_ws','ws','a','b','c','d','pf','peak_pf','priv')]
k=ctypes.WinDLL('kernel32'); k.GetCurrentProcess.restype=w.HANDLE; k.K32GetProcessMemoryInfo.argtypes=[w.HANDLE,ctypes.c_void_p,w.DWORD]
def mem():
    p=P(); p.cb=ctypes.sizeof(p); k.K32GetProcessMemoryInfo(k.GetCurrentProcess(),ctypes.byref(p),p.cb); return [round(x/1e9,2) for x in (p.priv,max(p.peak_ws,p.peak_pf))]
c=Config.read(json.loads((folder/'config.json').read_text('utf-8'))); r=np.random.default_rng(5)
def R(*s): return r.standard_normal(s,dtype=np.float32)*np.float32(.04)
W={'model.embed_tokens.weight':R(c.vocab,c.width),'model.norm.weight':np.ones(c.width,np.float32)}
g=c.head*c.groups
for i in range(c.layers):
    p=f'model.layers.{i}.'
    for a in ('input_layernorm','post_attention_layernorm'): W[p+a+'.weight']=np.ones(c.width,np.float32)
    for a,s in dict(q=(c.width,c.width),k=(g,c.width),v=(g,c.width),o=(c.width,c.width)).items(): W[p+f'self_attn.{a}_proj.weight']=R(*s)
    for a,s in dict(gate=(c.neurons,c.width),up=(c.neurons,c.width),down=(c.width,c.neurons)).items(): W[p+f'mlp.{a}_proj.weight']=R(*s)
s=Session(Model(c,W,Tokenizer.from_file(str(folder/'tokenizer.json')),'losowa'),None,None); print(n,'po wczytaniu',mem(),flush=True)
t0=time.time(); hist=[]
def prog(d,t,e): hist.append((e,d,t,round(time.time()-t0,1)))
a=s.map_input([],n,31001,False,None)
res=backups.Backups(s.causes).run(**a,measure=None,method='zero',pos=-1,starts=[],progress=prog,stopped=lambda: time.time()-t0>45)
print(n,'szczyt',mem(),'przebiegi',res['runs'],'sekundy',round(time.time()-t0,1)); print(hist[:2],hist[-2:])
