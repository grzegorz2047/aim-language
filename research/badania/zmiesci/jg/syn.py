import sys,numpy as np
sys.path.insert(0,'E:/AIM/work/dev6/aim-work-25.0-dev6.60')
from tools.qwen4 import bf16_index58 as c, sycl_column60 as j
g=np.random.default_rng(60); R,C=512,64*17; w=g.integers(0,65536,(R,C)).astype('<u2'); t=0
for r in range(0,R,8):
    for k in range(0,C,64):
        n=[0,1,2,16,17,31,64,200,254,255,256,300,512][t%13]; base=int(g.integers(0,249)); t+=1
        e=base+g.integers(0,7+(n==0),512); q=g.permutation(512)[:n]; e[q]=g.integers(0,256,n)
        s=g.integers(0,65536,512)&0x807f; w[r:r+8,k:k+64]=(s|(e<<7)).reshape(8,64)
I=bytes(c.encode(w)); J=j.columnize(I,(R,C)); w.tofile('d.bin'); open('i.bin','wb').write(I); open('j.bin','wb').write(J); print(c.analyze(I,(R,C)))
