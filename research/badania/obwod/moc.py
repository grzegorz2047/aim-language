# Moc reguly: D/Var>=5%, S/D>=15%, N/D>=15%, S wieksze od S dwoch trojek kontrolnych; dolne granice bootstrap. Dane wymyslone.
import numpy as np
g=np.random.default_rng(20270101)
def proba(n,dv,sd,nd,ks,cv,rho=.7,B=400,R=250):
    s2=np.log(1+cv*cv); ile=dict.fromkeys(("tak","nie_D","nie_M","nie wiadomo"),0)
    for _ in range(R):
        z=g.normal(size=n); f=lambda m:m*np.exp(np.sqrt(s2)*(np.sqrt(rho)*z+np.sqrt(1-rho)*g.normal(size=n))-s2/2)
        D,S,N,K1,K2=f(dv),f(dv*sd),f(dv*nd),f(dv*sd*ks),f(dv*sd*ks); V=np.exp(.3*g.normal(size=n)-.045)
        w=g.multinomial(n,np.full(n,1/n),B)/n
        m=lambda x:w@x
        q=lambda x:np.quantile(x,(.025,.975))
        d,s,nn=q(m(D)/m(V)),q(m(S)/m(D)),q(m(N)/m(D)); k=min(q(m(S-K1))[0],q(m(S-K2))[0])
        if d[0]>=.05 and s[0]>=.15 and nn[0]>=.15 and k>0: ile["tak"]+=1
        elif d[1]<.05: ile["nie_D"]+=1
        elif d[0]>=.05 and s[1]<.15 and nn[1]<.15: ile["nie_M"]+=1
        else: ile["nie wiadomo"]+=1
    return {k:round(v/R,2) for k,v in ile.items()}
print("n  D/Var S/D N/D  kontrola/S  CV")
for n in(32,64,96):
  for a in((.10,.3,.3,.6),(.07,.25,.25,.7),(.05,.15,.15,.7),(.10,.3,.3,1.),(.03,.3,.3,.6),(.10,.08,.08,.6)):
    for cv in(.6,1.2): print(n,*a,cv,proba(n,*a,cv))
