"""Szczyt całego przygotowania na sztucznej sieci o proporcjach Qwen (słownik 1/16, warstwy 28, te same stosunki)."""
import sys,tracemalloc; sys.path.insert(0,sys.argv[1]); import numpy as np, fixtures
H,V,L=256,37984,28; r=np.random.default_rng(0)      # pełne: 1024, 151936, 28 -> dokładnie 1/16 liczb
cfg=dict(hidden_size=H,intermediate_size=3*H,num_hidden_layers=L,num_attention_heads=4,num_key_value_heads=2,head_dim=128,vocab_size=V,has_qk_norm=True,rms_norm_eps=1e-6,eps_q24=17,rope_theta=1000000.0)
f=lambda *s:(r.standard_normal(s,dtype="f4")*.03)
tracemalloc.start()
e=f(V,H); src={"embed_tokens":e,"lm_head":e,"final_norm":abs(f(H))+1}
for i in range(L):
    p=f"layers.{i}."; q,k=512//1,256
    q,k=(H*2)//1,(H)//1
    src.update({p+"q_proj":f(q,H),p+"k_proj":f(k,H),p+"v_proj":f(k,H),p+"o_proj":f(H,q),p+"gate_proj":f(3*H,H),p+"up_proj":f(3*H,H),p+"down_proj":f(H,3*H),
      p+"in_norm":abs(f(H))+1,p+"post_norm":abs(f(H))+1,p+"q_norm":abs(f(128))+1,p+"k_norm":abs(f(128))+1})
b=tracemalloc.get_traced_memory()[0]; M=2**20
fixtures.prepare_arrays(src,cfg); p=tracemalloc.get_traced_memory()[1]
print("źródło MiB",round(b/M),"szczyt MiB",round(p/M),"-> pełny Qwen GiB",round(p*16/2**30,2),"źródło",round(b*16/2**30,2))
