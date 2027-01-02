"""Own recount from the two tables only, written apart from slabe.py."""
import numpy as np
T=lambda n:np.array([[int(x) for x in l.split()] for l in open(n,encoding="utf-8").read().split("\n")[2:] if l])
M=T("tabela-znaczniki.txt")/1000; H=T("tabela-szkoda.txt")/100; h=H.mean(1)
rk=lambda v:np.array([(v<x).sum()+((v==x).sum()+1)/2 for x in v]); sp=lambda a,b:np.corrcoef(rk(a),rk(b))[0,1]
W=((M>=.1)&(M<.25)).sum(1); S=(M>=.25).sum(1); print("harm",h.mean(),"weak",W.sum(),"all>=.1",(M>=.1).sum(),"strong",S.sum()); print("spearman weak(with note) harm",sp(W,h),"no strong L2",sp(W[S==0],h[S==0]),(S==0).sum(),"sum",sp(M.sum(1),h))
print("marks by eighth of text",M.reshape(64,8,8).mean((0,2)).round(3)); print("share >=.1 by eighth",(M>=.1).reshape(64,8,8).mean((0,2)).round(2)); print("harm by place, groups",[round(float(x.mean()),2) for x in np.array_split(H.mean(0),6)])
k=np.arange(31); cur,cop,bef=M[:,32+k],M[:,1+k],M[:,k]
fl=lambda a:a-a.mean(1,keepdims=True)-a.mean(0,keepdims=True)+a.mean()
def fit(*xs):
    X=np.stack([fl(x).ravel() for x in xs],1); y=fl(H).ravel(); b=np.linalg.lstsq(X,y,rcond=None)[0]; return (b/10).round(2),round(1-((y-X@b)**2).sum()/(y**2).sum(),3)
print("three places",fit(cur,cop,bef))
# other places as a contrast: the same distances, one and two words away
at=lambda o:np.stack([M[:,np.clip(o+k,0,63)]],0)[0]
print("neighbours: repeat prev, repeat next(=answer), first +2, first -2(k>=2 only is exact)",fit(cur,cop,bef,M[:,31+k],M[:,33+k],M[:,np.clip(2+k,0,63)],M[:,np.clip(k-1,0,63)]))
# how large is the harm of words whose own key place is marked and not, inside the same texts
for n,x in(("current",cur),("copied",cop),("before",bef)):
    d=[(H[t][x[t]>=.1].mean()-H[t][x[t]<.05].mean()) for t in range(64) if (x[t]>=.1).any() and (x[t]<.05).any()]; print(n,"marked minus unmarked",round(np.mean(d),2),"texts",len(d),"up",sum(np.array(d)>0))
q=(cur<.05)&(cop<.05)&(bef<.05); z=(cur>=.1)|(cop>=.1)|(bef>=.1); print("words with nothing at the three places",q.sum(),"harm",H[q].mean(),"with something >=.1",z.sum(),H[z].mean(),"share of all harm from them",H[z].sum()/H.sum(), "share of words",z.mean())
# are quiet words also harmed in texts with many marks?
qh=np.array([H[t][q[t]].mean() if q[t].any() else np.nan for t in range(64)]); ok=np.isfinite(qh); print("harm at quiet words against W, spearman",sp(W[ok],qh[ok]),ok.sum(),"lowest and highest third",qh[ok][np.argsort(W[ok])[:ok.sum()//3]].mean(),qh[ok][np.argsort(W[ok])[-(ok.sum()//3):]].mean())
late=M[:,32:].mean(1); print("first half",sp(M[:,:32].sum(1),h),"repeat",sp(M[:,32:].sum(1),h),"halves with each other",sp(M[:,:32].sum(1),M[:,32:].sum(1)))
c=[np.corrcoef(M[t,:32],M[t,32:])[0,1] for t in range(64)]; print("same word marked in both copies, mean r",np.mean(c), "after removing place", np.corrcoef(fl(M[:,:32]).ravel(),fl(M[:,32:]).ravel())[0,1])
