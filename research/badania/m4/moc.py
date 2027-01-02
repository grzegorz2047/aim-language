"""Moje sprawdzenie: stałe tokeny w sztucznych sieciach oraz moc testu 4 z 4 dla progu 0,99."""
import sys, hashlib, struct, json
sys.path.insert(0,sys.argv[1]+"/pkg"); import numpy as np
print("skrót 512 jedynek:",hashlib.sha256(struct.pack("<I",1)*512).hexdigest()[:16])
j=json.load(open("E:/AIM/results/aim-m4-wt-codex/abc20/processes_avx2.json",encoding="utf8"))
print({k:v["sha256"]["tokens"][:16] for k,v in j["models"].items()})
r=np.random.default_rng(7); N=20000
def q95(n): z=r.standard_normal((200000,n),dtype="f4"); return np.quantile(z.mean(1)/(z.std(1,ddof=1)/n**.5),.95)
T={n:q95(n) for n in (8,12,16,24,32)}; print("kwantyle t:",{n:round(float(t),3) for n,t in T.items()})
for ratio in (1.0,1.05,1.1,1.2):
    for sd in (.01,.02,.05,.1):
        o=[]
        for n,t in T.items():
            z=np.log(ratio)+sd*r.standard_normal((N,4,n),dtype="f4"); lo=z.mean(2)-t*z.std(2,ddof=1)/n**.5
            o.append(round(float((lo>=np.log(.99)).all(1).mean()),2))
        print("prawdziwy iloraz",ratio,"szum bloku",sd,"szansa zaliczenia 4/4 dla",list(T),o)
