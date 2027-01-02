"""Kontrprzyklady do decyzji przy R bliskim zera (bus #2955). Argument: folder research/debugger z paczki 1cac6ae6."""
import sys; sys.path.insert(0,sys.argv[1])
import numpy as np; from collections import Counter; from netdbg.conditional import from_rows
def t(n,a,b,c,d,z,f0,f1,f2,**l):
    lim=dict(replay_tol=5e-6,effect_tol=.05,min_fixed_ratio=.5,max_harm_share=.5); lim.update(l)
    try: y=from_rows([dict(id='t',f00=a,f01=b,f10=c,f11=d,freeze=z,replay00=a,replay10=c,fixed00=f0,fixed10=f1,fixed_freeze=f2)],**lim)['texts'][0]; print(f"{n:44s} R {y['reaction']:.3g} udzial {y['fixed_ratio']} szkoda {y['harm_share']} -> {y['pattern']}")
    except Exception as e: print(f'{n:44s} {type(e).__name__}: {e}')
e=5e-6; r=dict(effect_tol=e)
t('A sam szum powtorki, effect_tol=replay_tol',21.,21.,20+e,19.,20-e,21.,20+e,20-e,**r)
t('B R tuz nad progiem, stala skala 9',12.,12.,3.051,0.,3.,12.,12.,3.)
t('C R=1e-310, prog 0',1.,1.,1e-310,0.,0.,1.,1.,0.,replay_tol=0,effect_tol=0)
t('D R=1e-310, prog 0.05',1.,1.,1e-310,0.,0.,1.,1.,0.)
t('E roznica stalej skali poza zakresem',3.,3.,3.,0.,0.,3.,1.7e308,-1.7e308)
t('F R<0, przy stalej skali pomaga',3.,3.,1.,0.,2.,3.,2.,0.)
t('G R=0, stala skala 1',3.,3.,1.,0.,1.,3.,2.,1.)
t('H R rowne progowi (0.3-0.25)',1.,1.,.3,0.,.25,1.,.3,.25)
g=np.random.default_rng(1)
for k in (1,2):
    c=Counter()
    for i in range(20000):
        a=20+g.normal(); d=a-g.uniform(1,5); m=g.uniform(d+.5,a-.5); n=g.uniform(-e,e,8)   # prawdziwe R = 0
        v=dict(zip(('f00','f01','f10','f11','freeze','fixed00','fixed10','fixed_freeze'),(np.array([a,a,m,d,m,a,m,m])+n).tolist()))
        c[from_rows([dict(id='t',**v,replay00=v['f00'],replay10=v['f10'])],replay_tol=2*e,effect_tol=k*2*e/2,min_fixed_ratio=.5,max_harm_share=.5)['texts'][0]['pattern'] if k==2 else from_rows([dict(id='t',**v,replay00=v['f00'],replay10=v['f10'])],replay_tol=e,effect_tol=e,min_fixed_ratio=.5,max_harm_share=.5)['texts'][0]['pattern']]+=1
    print(f'szum +-{e}, prawdziwe R=0, effect_tol = {k} x blad jednego odczytu:',dict(c))
