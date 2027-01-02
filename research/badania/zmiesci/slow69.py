# Niezalezny odczyt slownika z nowego extra.bin (format A wg bf16_layout.h) i porownanie z gesta tablica
import numpy as np,hashlib
from pathlib import Path
D=Path('E:/AIM/results'); pre=273152
w=np.fromfile(D/'dev6.69/weights/extra.bin','<u4',offset=pre); g=np.memmap(D/'sycl-opt-in/wagi próbne/extra.bin','<u2','r',offset=pre,shape=(576,49152))
T=72*768; desc=w[:T]; tag=desc>>24; off=(desc&0xffffff).astype(np.int64)*32; r,c=np.meshgrid(np.arange(8),np.arange(64),indexing='ij'); lane=c//2; pos=2*r+c%2
zle=0; kol=set(); ost=(off+np.where(tag==255,256,192)); print('przesuniecia ciagle',np.array_equal(ost[:-1],off[1:]),'koniec rowny rozmiarowi',ost[-1]==w.size)
for a in range(0,T,768):
    o=off[a:a+768,None,None]+lane; t=tag[a:a+768,None,None]; L=t[:,0,0]==255; out=np.empty((768,8,64),'<u2')
    out[L]=(w[o[L]+32*(pos//2)]>>(16*(pos%2)))&0xffff
    K=~L; sm=(w[o[K]+32*(pos//4)]>>(8*(pos%4)))&255; d=(w[o[K]+32*(4+pos//8)]>>(4*(pos%8)))&15
    out[K]=((sm&128)<<8)|((t[K]+d)<<7)|(sm&127)
    R0=a//768; x=out.transpose(1,0,2).reshape(8,49152); zle+=int((x!=g[8*R0:8*R0+8]).sum()); kol|=set(np.nonzero(L)[0].tolist())
print('roznych slow',zle,'z',576*49152,'| kafli doslownych',int((tag==255).sum()),'w ilu grupach 64 tokenow',len(kol),'| najwyzszy wykladnik zwartych',int(tag[tag!=255].max())+15)
