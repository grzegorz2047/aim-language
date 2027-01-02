"""Szuka w modelach powtarzających się bloków (warstw) i sprawdza, które bloki mają wspólne różne modele.
python prawidlowosci.py MODEL.onnx [MODEL.onnx…]   (tylko czyta)
python prawidlowosci.py --tabela MODEL.onnx…
Graf czytany jest od wyników do wejść, więc nazwy i kolejność w pliku nie mają znaczenia. Blok = ciąg operacji powtórzony co najmniej 2 razy pod rząd."""
import sys,collections,hashlib; from pathlib import Path; import numpy as np
import graf as G
def znaki(m,kat):
    gl=sys.getrecursionlimit(); sys.setrecursionlimit(1000000)
    try: s=G.Slad(m,kat)
    finally: sys.setrecursionlimit(gl)
    Z=[]
    for i,p in enumerate(s.pod):
        if p[0] in("wyniki","funkcja"): Z.append((p[0],(),(),())); continue
        we=[]; ks=[]
        for x in p[1]:
            if x[0]=="T": t=s.miejsca[x[1]][0]; d=x[4]; maly=x[2] and int(np.prod(d))<=8; we.append(f"stała" if maly else f"waga{len(d)}"); ks.append((G.DT.get(x[3],x[3]),d) if not maly else None)
            elif x[0]=="O": we.append("•")
            elif x[0]=="we": we.append("wejście")
            else: we.append("–")
        Z.append((p[0][0] if p[0][0]!="funkcja" else "funkcja",tuple(we),tuple((a[0],a[1]) for a in p[2] if isinstance(a[1],bytes)),tuple(k for k in ks if k)))
    return s,Z
def bloki(Z,tylko=lambda z:z[:3]):
    ids={}; a=np.array([ids.setdefault(tylko(z),len(ids)) for z in Z]); wyn=[]
    def idz(l,r):
        n=r-l; best=(0,)
        if n<8: return
        q=a[l:r]
        for p in range(4,n//2+1):
            e=np.flatnonzero(np.diff(np.concatenate(([0],(q[p:]==q[:-p]).view(np.int8),[0])))); st,ko=e[::2],e[1::2]
            if len(st):
                k=(ko-st).argmax(); d=int(ko[k]-st[k]); ile=d//p+1
                if ile>=2 and (ile*p,-p)>best[:2]: best=(ile*p,-p,l+int(st[k]),p,ile)
        if best[0]<8: return
        _,_,s,p,ile=best; idz(l,s); wyn.append((s,p,ile)); idz(s+p*ile,r)
    idz(0,len(a)); return wyn
def skrot(Z): return hashlib.sha256(repr([z[:2] for z in Z]).encode()).hexdigest()[:8]
def opis(p):
    p=Path(p); m=G.lekko(p); s,Z=znaki(m,p.parent); B=bloki(Z); print(f"\n{p.parent.name}/{p.name}: {len(Z)-1} użytych operacji, {sum(int(np.prod(x[0].dims)) for x in s.miejsca if isinstance(x[0],G.TP))/1e6:.1f} mln liczb w wagach")
    print(f"  powtórzenia obejmują {100*sum(q*i for _,q,i in B)/max(1,len(Z)):.0f}% operacji")
    for st,q,ile in sorted(B,key=lambda b:-b[1]*b[2])[:4]:
        c=collections.Counter(z[0] for z in Z[st:st+q]); w=[k for z in Z[st:st+q] for k in z[3]]; print(f"  blok {skrot(Z[st:st+q])}: {q} operacji × {ile} · "+", ".join(f"{k} {v}" for k,v in c.most_common(7))+"\n    wagi: "+", ".join(f"{t}{list(d)}"+(f"×{v}" if v>1 else "") for (t,d),v in collections.Counter(w).most_common(8)))
    return {z[0] for z in Z},[Z[a:a+q] for a,q,_ in B]
def macierze(s):
    """Macierze wag używane w mnożeniach: kształt bez kwantyzacji → ile razy. Dla MatMulNBits kształt jest w atrybutach."""
    C=collections.Counter()
    for i,w in enumerate(s.wez):
        if not w or w[0].op_type not in("MatMul","MatMulInteger","MatMulNBits","Gemm"): continue
        a={x.name:x for x in w[0].attribute}
        if "K" in a: C[a["K"].i,a["N"].i]+=1; continue
        for x in s.pod[i][1]:
            if x[0]=="T" and len(x[4])==2 and min(x[4])>=16: C[tuple(x[4]) if w[0].op_type!="Gemm" else tuple(x[4][::-1])]+=1
    return C
def tabela(p):
    p=Path(p); m=G.lekko(p); s,Z=znaki(m,p.parent); B=sorted(bloki(Z),key=lambda b:-b[1]*b[2]); C=macierze(s); wsz=sum(int(np.prod(x[0].dims)) for x in s.miejsca if isinstance(x[0],G.TP)); ile=max((v for v in C.values()),default=0); w=sum(a*b*v for (a,b),v in C.items())
    print(f"{p.parent.name}: {len(Z)-1} operacji · blok {B[0][1]} × {B[0][2]} ({100*sum(q*i for _,q,i in B)/len(Z):.0f}%) · liczb {wsz/1e6:.1f} mln · macierze: "+", ".join(f"{a}×{b} ({v}×)" for (a,b),v in C.most_common(6))+f" · razem {sum(C.values())} macierzy"+(f" = {100*w/max(1,wsz):.0f}% liczb" if w<=wsz else ", upakowanych po kilka liczb w bajcie"))
if __name__=="__main__":
    if sys.argv[1]=="--tabela": [tabela(x) for x in sys.argv[2:]]; sys.exit()
    W=[(x,opis(x)) for x in sys.argv[1:]]; K=[]
    for i,(x,(_,b)) in enumerate(W):
        for y,(_,c) in W[i+1:]:
            f=lambda B:collections.Counter(tuple(z[0] for z in Z[k:k+4]) for Z in B for k in range(len(Z)-3))
            p,q=f(b),f(c); K.append((100*sum((p&q).values())/max(1,min(sum(p.values()),sum(q.values()))),Path(x).parent.name,Path(y).parent.name))
    print("\nwspólne czwórki kolejnych operacji w blokach (pary od 30%, pozostałych "+str(sum(k[0]<30 for k in K))+")"); [print(f"  {p:.0f}%  {x} – {y}") for p,x,y in sorted(K,reverse=True) if p>=30]
