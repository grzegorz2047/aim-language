import sys,json,numpy as np,re
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
A="<dom>/Documents/<projekt>/aim/dist/claude-pointer";S="<brudnopis>"
sys.path[:0]=[A,S+"/przeglad-ptr-reimpl"]
import moje as J
POSP=set(json.load(open(A+"/pospolite.json",encoding="utf8"))["numery"])
def wcz(p):
    with np.load(p) as z: return {k:z[k] for k in z.files}
def jeden(p):
    r=wcz(p);return {k:(v[0],v[1],None) for k,v in J.cechy(r,POSP).items()}
if __name__=="__main__":
    pl=sorted(Path("d").glob("dok-*.npz"));R=[wcz(p) for p in pl];r=R[0]
    print({k:(v.shape,str(v.dtype)) for k,v in r.items()})
    print("dlugosci",{len(x["y"]) for x in R},"token 0:",sum((x["y"]==0).any() for x in R),"rozne",len({x["y"].tobytes() for x in R}))
    zr=[str(x["zrodlo"]) for x in R];m1=[x["m1"] for x in R];f=np.load("d/czestosc.npy");print("czestosc",f.sum(),"zrodla",{z:zr.count(z) for z in set(zr)})
    # M1 przy T=1: powinno byc (1-0,01)*M0+0,01*czestosc
    print("M1 z M0, najwieksza roznica",max(np.abs(.99*x["m0"]+.01*f[x["y"]]-x["m1"]).max() for x in R))
    import tabela as T
    t=T.dobor(iter(R));w=json.load(open("E:/AIM/antigravity-lab/cloud_lab/results/round2/r2-sub3-issue19-fp32/tabela.json",encoding="utf8"))
    print("moj program: te same wartosci co w chmurze",{k:(t[k]==w[k]) for k in ("lambda","okno K1","sufit","stop","błąd roboczy","miejsca w polach")},t["sufit"])
    with ProcessPoolExecutor(4) as e: C=list(e.map(jeden,pl))
    for z in sorted(set(zr)):
        i=[a for a,s in enumerate(zr) if s==z];CC=[C[a] for a in i];mm=[m1[a] for a in i];l,_=J.dobierz(CC,mm,[z]*len(i),"P")
        g=np.array([(-np.log(a)-J.nll(c,a,"P",l)).mean() for c,a in zip(CC,mm)])
        ix=np.random.default_rng(5).integers(0,len(g),(10000,len(g)));print("druga implementacja, sufit",z,g.mean(),"przedzial",np.percentile(g[ix].mean(1),[2.5,97.5]).round(5),"max dok",g.max().round(4))
        # poza proba: tabela z pozostalych dokumentow, po 5 grup
        h=np.zeros(len(i))
        for k in range(5):
            tr=[a for a in range(len(i)) if a%5!=k];l,_=J.dobierz([CC[a] for a in tr],[mm[a] for a in tr],[z]*len(tr),"P")
            for a in range(k,len(i),5):h[a]=(-np.log(mm[a])-J.nll(CC[a],mm[a],"P",l)).mean()
        print("   na odlozonych dokumentach",h.mean().round(5),np.percentile(h[ix].mean(1),[2.5,97.5]).round(5),"nad M0",np.mean([(-np.log(R[a]["m0"])).mean()-(-np.log(m1[a])).mean() for a in i]).round(5))
