"""Sprawdzenie conditional 1.2 (bus #2961): przypadki A-H, trafnosc przy szumie, koszt i losowe skrajnosci."""
import sys; sys.path.insert(0,sys.argv[1]); part=sys.argv[2]
import numpy as np; from collections import Counter; from netdbg.conditional import from_rows
e=5e-6; L=dict(replay_tol=2*e,effect_tol=2*e,read_error=e,min_fixed_ratio=.5,max_fixed_ratio=2.,max_harm_share=.5); g=np.random.default_rng(5)
K=('f00','f01','f10','f11','freeze','fixed00','fixed10','fixed_freeze')
def row(v,i=0,rep=None): d=dict(id=str(i),**dict(zip(K,map(float,v)))); d['replay00'],d['replay10']=rep if rep else (d['f00'],d['f10']); return d
def t(n,a,b,c,d,z,f0,f1,f2,**l):
    lim={**L,**l}
    try: o=from_rows([row((a,b,c,d,z,f0,f1,f2))],**lim); y=o['texts'][0]; print(f"{n:40s} {y['pattern']:28s} udzial {y['fixed_ratio']} granice {y['fixed_ratio_lower']} {y['fixed_ratio_upper']}")
    except Exception as x: print(f'{n:40s} {type(x).__name__}: {x}')
def szum(R,F,H,N,P=3.):
    """Prawda: reakcja R, przy stalej skali F, wartosc czystego zapisu -H. Zwraca etykiety po dodaniu szumu do +-e."""
    c=Counter(); rs=[]
    for i in range(N):
        d=10+g.normal(); z=d-H(i); m=z+R(i); a=max(z,m)+P; f=d; v=np.array([a,a,m,d,z,a,f+F(i),f]); n=g.uniform(-e,e,8)
        rs.append(row(v+n,i))
    return Counter(x['pattern'] for x in from_rows(rs,**L)['texts'])
if part=='przypadki':
    w=dict(effect_tol=.05,read_error=0)
    t('A',21.,21.,20+e,19.,20-e,21.,20+e,20-e); t('B',12.,12.,3.051,0.,3.,12.,12.,3.,**w); t('C',1.,1.,1e-310,0.,0.,1.,1.,0.,replay_tol=0,effect_tol=0,read_error=0)
    t('D',1.,1.,1e-310,0.,0.,1.,1.,0.,**w); t('E',3.,3.,3.,0.,0.,3.,1.7e308,-1.7e308,**w); t('F',3.,3.,1.,0.,2.,3.,2.,0.,**w); t('G',3.,3.,1.,0.,1.,3.,2.,1.,**w)
    t('1 skala',4.48,3,3.47,0,1.48,4.48,1.48,1.48,**w); t('2 zapas',3.,3.,3.,0.,0.,3.,3.,0.,**w); t('7 szkodzil',-2.,1.,.01,0.,-3.,-2.,.01,-3.,**w); t('8 skala 99.9',4.465,3.,3.465,0.,1.46,4.465,1.4618,1.46,**w); t('5 dwa zapasy',3.,3.,3.,3.,3.,3.,3.,3.,**w)
    bad=row((3.,3.,3.,0.,0.,3.,1.7e308,-1.7e308),'x'); o=from_rows([row((3.,3.,3.,0.,0.,3.,3.,0.),'y'),bad],**{**L,**w}); print('E nie zabiera innych:',[x['pattern'] for x in o['texts']],o['summary'] is not None,o['checks']['overflow_ids'])
    a=20.; c=Counter()
    for i in range(20000):
        n=g.uniform(-e,e,2); o=from_rows([row((a,a,a,a-3,a-3,a,a,a-3),0,(float(a+n[0]-n[1]),float(a+n[1]-n[0])))],**{**L,'replay_tol':e})['texts'][0]; c[o['pattern']]+=1
    print('powtorka z dozwolonym szumem dwoch odczytow, replay_tol = e:',dict(c))
if part=='szum':
    N=12000; print('F/R=0, R 0..40e:',szum(lambda i:0+40*e*i/N,lambda i:0,lambda i:0,N)); q=lambda i:40*e*i/N
    print('F/R=.45:',szum(q,lambda i:.45*q(i),lambda i:0,N)); print('F/R=2.1:',szum(q,lambda i:2.1*q(i),lambda i:0,N)); print('szkoda .55 R:',szum(q,q,lambda i:.55*q(i),N)); print('R=0, F do 40e:',szum(lambda i:0,q,lambda i:0,N))
if part=='koszt':
    for k in (4,6,8,10,11.9,12.1,16): print(f'F=R={k}e:',dict(szum(lambda i:k*e,lambda i:k*e,lambda i:0,3000)))
if part=='skrajne':
    c=Counter()
    for i in range(60000):
        v=g.standard_normal(8)*10.**g.choice([-320,-310,-300,-160,-10,0,5,150,300],8 if i%2 else 1); lim={**L,'read_error':float(10.**g.choice([-320,-300,-12,-6,0,100])),'replay_tol':0.,'effect_tol':float(g.choice([0,1e-5,1]))}
        if i%3==0: v[5]=v[0]; v[6]=v[2]; v[7]=v[4]
        try: y=from_rows([row(v)],**lim)['texts'][0]; c[y['pattern']]+=1
        except ValueError as x: c['ValueError '+str(x)[:40]]+=1
        except Exception as x: c[type(x).__name__+' '+str(x)[:60]]+=1; print('!!',v.tolist(),lim)
        else:
            if y['fixed_ratio_lower'] is not None and not y['fixed_ratio_lower']<=y['fixed_ratio']<=(y['fixed_ratio_upper'] if y['fixed_ratio_upper'] is not None else np.inf): c['ZLE GRANICE']+=1
    print(dict(c))
if part=='nazwy':
    for k in (2.5,3,4,6,8): print(f'czysta naprawa F=R={k}e, K(S)=0:',dict(szum(lambda i:k*e,lambda i:k*e,lambda i:0,4000)))
    y=from_rows([row((23.,23.,20+1.2*e+e,20+e-1e-9,20+.9e-7-e+1.2*e*0,23.,20+1.2*e+e,20-e))],**L)['texts'][0]; print('przyklad',{k:y[k] for k in ('f10','f11','freeze')},y['reaction']/e,y['candidate_loss_after']/e,y['pattern'])
    for k in (11.9,12.1):
        v=[(k*e*1.)]; z=10.; r=row((13.,13.,z+k*e+e,z,z-e,13.,z+k*e-e,z+e)); y=from_rows([r],**L)['texts'][0]; r2=row((13.,13.,z+k*e-e,z,z+e,13.,z+k*e+e,z-e)); y2=from_rows([r2],**L)['texts'][0]; print('najgorszy szum',k,y['pattern'],y2['pattern'])
