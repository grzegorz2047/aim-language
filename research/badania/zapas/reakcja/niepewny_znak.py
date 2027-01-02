import sys; sys.path.insert(0,sys.argv[1])
from netdbg import conditional as c
from fractions import Fraction as Q
def one(R,F,help_,src,e,floor=0.,tol=None,**k):   # z=10
    z=10.; r=dict(id='x',freeze=z,f10=z+R,f11=z+R-help_,f00=z+R+src,f01=z+R+src-1,fixed_freeze=z,fixed10=z+F); r.update(replay00=r['f00'],replay10=r['f10'],fixed00=r['f00'])
    o=c.from_rows([r],read_error=e,replay_tol=e if tol is None else tol,effect_tol=floor or None,min_fixed_ratio=.5,max_fixed_ratio=2,max_harm_share=.5)['texts'][0]; return o['pattern'],o['signs']['fixed_reaction'],o['signs']['candidate_loss_after']
e=1e-5
print('R=5,7 F=0 (rownolegle)',one(5.7,0.,6,3,e)); print('  najwieksze mozliwe F/R',2*e/(5.7-2*e))
print('R=3e F=1,9e',one(3*e,1.9*e,1,3,e),'mozliwe F/R do',3.9/1)
print('help=1,2e, R=5',one(5,5,1.2*e,3,e)); print('help=0,1 przy progu 0,2',one(5,5,.1,3,e,.2,2e-5)); print('help=0,19999 przy progu 0,2',one(5,5,.19999,3,e,.2,2e-5)); print('help=0, e=0',one(5,5,0.,3,0.))
n=0; bad=0
import random; g=random.Random(1)
for _ in range(20000):
    v=g.uniform(1,40); a,b=v+5e-6,v-5e-6
    if Q(a)-Q(v)<=Q(5e-6) or 1:
        n+=1; bad+=abs(a-b)>2*5e-6
print('skrajne pary odczytow v+e, v-e: poza 2e w FP64',bad,'z',n)
