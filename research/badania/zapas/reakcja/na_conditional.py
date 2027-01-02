"""Moje uklady z przyklady.py i kilka nowych przez netdbg/conditional.py (paczka z bus #2949)."""
import sys; sys.path.insert(0,sys.argv[1])
import numpy as np; from netdbg.conditional import from_rows
sk=lambda x:1/np.sqrt((x*x).mean()+1e-12); e=np.eye(6); x0=1.0*e[1]+e[2]; lin=lambda x:x[0]; post=lambda x:4*x[0]*sk(x); nat=lambda x:-np.logaddexp(0,-x[0])
def w(s,k,f,stala=True):
    a,b=x0+s,x0; z=sk(a); kS,kB,kF=k(a*z),k(b*sk(b)),k(b*z)
    r=dict(f00=f(a+kS),f01=f(a),f10=f(b+kB),f11=f(b),freeze=f(b+kS),replay00=f(a+kS),replay10=f(b+kB))
    if stala: r.update(fixed10=f(b+kF),fixed_freeze=f(b+kS))
    return {k:float(v) for k,v in r.items()}
def pokaz(t,r):
    o=from_rows([{'id':'t',**r}])['texts'][0]
    print(f"{t:46s} I {o['coax']:7.3f} R {o['reaction']:7.3f} P {o['frozen_coax']:7.3f} R stala skala {o['fixed_reaction']:8.4f} zapis K(S) wart {r['freeze']-r['f11']:6.2f}  -> {o['pattern']}")
pokaz('1 slepy K, sama skala',w(3*e[0],lambda y:2*max(0,y[1])*e[0],lin))
pokaz('2 czynny zapas',w(3*e[0]+2*e[3],lambda y:3*max(0,1-4*max(0,y[3]))*e[0],lin))
pokaz('3 staly K, po normalizacji',w(3*e[0],lambda y:3*e[0],post)); pokaz('3 staly K, naty',w(3*e[0],lambda y:3*e[0],nat))
pokaz('4 K przestal szkodzic',w(1*e[0]+2*e[3],lambda y:-3*min(1,max(0,y[3]))*e[0],lin))
pokaz('7 szkodzil 3, teraz pomaga 0.01',w(1*e[0]+2*e[3],lambda y:(.01-3.01*min(1,max(0,y[3])))*e[0],lin))
pokaz('8 skala 99.9%, tresc 0.1%',w(3*e[0]+.5*e[3],lambda y:(2*max(0,y[1])+.005*(1-min(1,max(0,y[3]))))*e[0],lin))
g=lambda *k:float(min(3,sum(k)))
pokaz('5 dwa zapasy, nasycenie, jeden z nich',dict(f00=3.,f01=3.,f10=g(3,3),f11=g(0,3),freeze=g(0,3),replay00=3.,replay10=3.,fixed10=3.,fixed_freeze=3.))
pokaz('9 skala znosi tresc',dict(f00=3.,f01=3.,f10=1.,f11=0.,freeze=1.,replay00=3.,replay10=1.,fixed10=2.,fixed_freeze=1.))
r=w(3*e[0]+2*e[3],lambda y:3*max(0,1-4*max(0,y[3]))*e[0],lin); r['replay10']+=2e-6; o=from_rows([{'id':'t',**r}]); print('10 replay z bledem 2e-6:',o['texts'][0]['pattern'],'podsumowanie',o['summary'])
n=3e-7; print('11 szum 3e-7:',from_rows([{'id':'t',**dict(f00=20.,f01=20.,f10=20.+n,f11=20.-n,freeze=20.-2*n,replay00=20.,replay10=20.+n,fixed10=20+n,fixed_freeze=20.-2*n)}])['texts'][0]['pattern'])
rng=np.random.default_rng(3); zle=0
for t in range(40000):
    v=rng.standard_normal(5)*10.**rng.uniform(-12,12,5 if t%2 else 1)
    try: o=from_rows([{'id':'t',**dict(zip(('f00','f01','f10','f11','freeze'),map(float,v)))}])['texts'][0]; zle+=abs(o['coax']-o['reaction']-o['frozen_coax'])>1e-14*max(map(abs,v))
    except ValueError: zle+=1
print('12 losowe tozsamosci 40000, zle:',zle)
