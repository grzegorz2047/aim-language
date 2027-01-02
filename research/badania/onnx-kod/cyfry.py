import numpy as np,sys; D="<dom>/Documents/<projekt>/aim/dist/digits/"; L=lambda f:np.loadtxt(D+f,delimiter=",",skiprows=1,dtype=np.int32)
a,t=L("train.csv"),L("test.csv"); X,y,T,ty=a[:,:64],a[:,64],t[:,:64],t[:,64]; r=np.random.default_rng(0)
W=[r.standard_normal((64,32))*.15,np.zeros(32),r.standard_normal((32,10))*.2,np.zeros(10)]; M=[np.zeros_like(w) for w in W]; V=[np.zeros_like(w) for w in W]; k=0
for e in range(60):
    p=r.permutation(len(X))
    for i in range(0,len(X),64):
        b=X[p[i:i+64]]/16; q=y[p[i:i+64]]; h=np.maximum(b@W[0]+W[1],0); z=h@W[2]+W[3]; s=np.exp(z-z.max(1,keepdims=True)); s/=s.sum(1,keepdims=True); s[np.arange(len(q)),q]-=1; s/=len(q); g=(s@W[2].T)*(h>0); G=[b.T@g,g.sum(0),h.T@s,s.sum(0)]; k+=1
        for j in range(4): M[j]=.9*M[j]+.1*G[j]; V[j]=.999*V[j]+.001*G[j]**2; W[j]-=.003*(M[j]/(1-.9**k))/(np.sqrt(V[j]/(1-.999**k))+1e-8)
siec=lambda Z:(np.maximum(Z/16@W[0]+W[1],0)@W[2]+W[3]).argmax(1)
st=siec(T); print("sieć 64-32-10, parametry",sum(w.size for w in W),"trafność na 1797 prawdziwych cyfrach",round((st==ty).mean()*100,2))
U=[X]                                                                      # więcej przykładów dla drzewa: mieszanki i szum, etykiety daje sieć
for i in range(9): j=r.integers(0,len(X),len(X)); m=r.random((len(X),64))<.15; U.append(np.clip(np.where(m,X[j],X)+r.integers(-2,3,X.shape)*(X>0),0,16))
U=np.concatenate(U).astype(np.int8); u=siec(U.astype(float)); 
# histogramowe drzewo: progi 0..15
def podz(ix):
    H=np.zeros((64,17,10),np.int32); 
    for c in range(10): Q=U[ix[u[ix]==c]]; H[:,:,c]=np.stack([(Q==v).sum(0) for v in range(17)],1)
    L=H.cumsum(1)[:,:16].astype(float); A=H[0].sum(0); Pq=A-L; nl=L.sum(2); nr=Pq.sum(2); g=(L**2).sum(2)/np.maximum(nl,1)+(Pq**2).sum(2)/np.maximum(nr,1)-(A.astype(float)**2).sum()/len(ix); g[(nl==0)|(nr==0)]=-1; j,v=np.unravel_index(g.argmax(),g.shape); return g[j,v],int(j),int(v)
def klasa(ix): return np.bincount(u[ix],minlength=10).argmax()
lis=[(np.arange(len(U)),np.arange(len(T)))]; pp=[podz(lis[0][0])]
for cel in (10,20,50,100,200,500,1000):
    while len(lis)<cel:
        i=max(range(len(lis)),key=lambda i:pp[i][0]); g,j,v=pp.pop(i); ix,it=lis.pop(i); m=U[ix,j]<=v; n=T[it,j]<=v
        for q in((ix[m],it[n]),(ix[~m],it[~n])): lis.append(q); pp.append(podz(q[0]))
    o=np.zeros(len(T),int)
    for ix,it in lis: o[it]=klasa(ix)
    print(f"reguł {cel}: zgodność z siecią {100*(o==st).mean():.1f}%, trafność {100*(o==ty).mean():.1f}%",flush=True)
