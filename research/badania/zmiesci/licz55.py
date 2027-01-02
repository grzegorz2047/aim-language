import json,hashlib,collections,numpy as np
from pathlib import Path
D=Path('E:/AIM/results/dev6.55'); P=json.loads((D/'plan.json').read_bytes()); G=2**30
res={s['name']:s for s in json.loads((D/'results.json').read_bytes())['samples']}
log={}
for l in (D/'ranges.jsonl').read_text().splitlines():
    r=json.loads(l)
    if 'sha256' in r: log[r['file']]=r
hdr={}
def H(k,i):
    if (k,i) not in hdr:
        b=(D/f'{k}_{i}.header').read_bytes(); hdr[k,i]=(len(b),json.loads(b))
    return hdr[k,i]
print('plan',hashlib.sha256((D/'plan.json').read_bytes()).hexdigest()[:8],'pobrane probki',sum(r['bytes'] for f,r in log.items() if f.endswith('.bf16')),'reszta',sum(r['bytes'] for f,r in log.items() if not f.endswith('.bf16')))
bad=collections.Counter(); A=collections.defaultdict(list); z=nf=words=0; X=collections.Counter()
for t in P['ranges']:
    b=(D/t['name']).read_bytes(); n,h=H(t['key'],t['shard']); v=h[t['tensor']]
    bad['sha']+=hashlib.sha256(b).hexdigest()!=log[t['name']]['sha256']; bad['rozmiar']+=len(b)!=t['size']
    bad['adres']+=not(v['dtype']=='BF16' and v['shape'][1]==t['cols'] and t['start']==8+n+v['data_offsets'][0]+t['row']*t['cols']*2 and t['row']+t['rows']<=v['shape'][0])
    w=np.frombuffer(b,'<u2').reshape(t['rows'],t['cols']); words+=w.size; z+=int((w&0x7fff==0).sum()); e=(w>>7)&255; nf+=int((e==255).sum())
    r,c=w.shape
    if r%64 or c%8: bad['gesty']+=1; continue
    q=e.reshape(r//64,64,c//8,8); lit=(q.max((1,3)).astype(int)-q.min((1,3))>15)|(q.max((1,3))-q.min((1,3))+0>15)
    k=int(lit.sum()); m=lit.size; size=768*(m-k)+1024*k+(m+31)//32*128
    s=res[t['name']]; bad['kafle']+=(s['tiles'],s['literal_tiles'])!=(m,k); bad['bajty']+=s['packed_bytes']!=size
    A[t['key'],t['role']].append((t['layer'],k/m,m))
print('slow',words,'zera',z,'nieskonczone',nf,'niezgodnosci',dict(bad))
rng=np.random.default_rng(5)
for k,M in P['models'].items():
    proj=dense=pk=tabd=tabp=0; loo=[]; roles={}; boot=np.zeros(2000)
    for r,i in M['roles'].items():
        W=i['weights']
        if not i['tiled']: dense+=2*W; proj+=2*W; pk+=2*W; roles[r]=('gesto',i['shape'],len(i['layers'])); continue
        a=np.array([x[1] for x in A[k,r]]); p=a.mean(); by=W*(12.0625+4*p)/8
        roles[r]=(round(12.0625+4*p,3),i['shape'],len(i['layers']),round(100*a.min(),1),round(100*a.max(),1))
        if i['kind']=='table': tabd+=2*W; tabp+=by
        else:
            proj+=2*W; pk+=by
            L=collections.defaultdict(list); [L[x[0]].append(x[1]) for x in A[k,r]]; g=np.array([np.mean(v) for v in L.values()])
            boot+=W/8*4*(g[rng.integers(0,len(g),(2000,len(g)))].mean(1)-p)
    o=M['other']; T=M['text_bytes']; assert proj+tabd+o==T
    print('\n##',M['repo'],'tekst BF16',T,round(T/G,3),'GiB | obraz',M['visual'],'MTP',M['mtp'],'inne',o)
    print(' projekcje bit',round(16*pk/proj,3),'+/-',round(16*1.96*boot.std()/proj,3),'| tabele bit',round(16*tabp/tabd,3))
    print(' GiB: gesto',round(T/G,3),'| tylko projekcje',round((pk+tabd+o)/G,3),f'{100*(1-(pk+tabd+o)/T):.1f}%','| z tabelami',round((pk+tabp+o)/G,3),f'{100*(1-(pk+tabp+o)/T):.1f}%')
    for r,x in roles.items(): print('  ',r,*x)
