import sys,json,hashlib,struct; sys.path.insert(0,'.')
import numpy as np
from copy import deepcopy
from pathlib import Path
co=sys.argv[1]; D=Path('E:/AIM/results')
if co=='powtorka':
    from tools.qwen4 import sycl_series62 as s
    F=D/'dev6.62/full'; m=json.loads((F/'freeze.json').read_bytes()); rows=[json.loads(f.read_bytes()) for f in sorted(F.glob('row-*.json'))]
    print('raport 6.62 z nowej galezi identyczny:',s.evaluate(m['plan'],rows,expected_sha256=m['plan_sha256'])==json.loads((F/'report.json').read_bytes()))
    from tools.qwen4 import sycl_series69 as z
    try: z.evaluate(m['plan'],rows,expected_sha256=m['plan_sha256'],expected_dll=m['plan']['sycl_sha256']); print('ZLE: przyjal stara DLL')
    except ValueError as e: print('stara DLL w serii 69 odrzucona:',e)
if co=='wagi':
    n=(D/'dev6.69/weights/extra.bin').read_bytes(); o=(D/'sycl-opt-in/wagi próbne/extra.bin'); pre=273152; a=o.read_bytes()
    print('rozmiary',len(a),len(n),'roznica MiB',round((len(a)-len(n))/2**20,3),'wspolny poczatek',a[:pre]==n[:pre]); pk=n[pre:]
    print('pakiet A z 6.66',pk==(D/'dev6.66/data/head/3.bin').read_bytes(),hashlib.sha256(pk).hexdigest()[:12])
    # niezalezny odczyt formatu A z naglowka bf16_layout.h przez gotowy dekoder A dla calej tablicy
    from tools.qwen4 import sycl_tied68 as t; print([x for x in dir(t) if not x.startswith('_')][:30])
    d=np.frombuffer(a[pre:],'<u2'); print('gesta',d.size,hashlib.sha256(d.tobytes()).hexdigest()[:12]); w=np.frombuffer(pk,'<u4'); T=55296; lit=(w[:T]>>24)==255; print('dosl. kafle',lit.sum())
if co=='pary':
    from tests import test_sycl_pairs69 as t
    from tools.qwen4 import sycl_pairs69 as q
    print([x for x in dir(t) if not x.startswith('_')]); 
