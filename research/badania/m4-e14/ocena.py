"""Oceniacz M4-E14 na sztucznym raporcie w postaci produkcyjnej. Bez modeli. Dodatnia kontrola i celowe uszkodzenia."""
import sys,json,copy,hashlib
P=sys.argv[1]; sys.path.insert(0,P)
import score_e14 as sc, memory_e4 as me, inputs, fixtures, sources
from sources import canonical,sha,MODELS,ORDER,LENGTHS,STARTS,text_at
import struct, random
R=random.Random(7); dg=lambda *a: hashlib.sha256(repr(a).encode()).hexdigest()
raw={"qwen3":dict(model_type="qwen3",tie_word_embeddings=True,hidden_act="silu",attention_bias=False,use_sliding_window=False,rope_scaling=None,hidden_size=1024,intermediate_size=3072,num_hidden_layers=28,num_attention_heads=16,num_key_value_heads=8,head_dim=128,vocab_size=151936,rms_norm_eps=1e-6,rope_theta=1000000),
"smol360":dict(model_type="llama",tie_word_embeddings=True,hidden_act="silu",attention_bias=False,mlp_bias=False,rope_scaling=None,hidden_size=960,intermediate_size=2560,num_hidden_layers=32,num_attention_heads=15,num_key_value_heads=5,vocab_size=49152,rms_norm_eps=1e-5,rope_theta=100000)}
for k in raw: MODELS[k]["sha256"]["config.json"]=sha(json.dumps(raw[k]).encode())
def make(narzut=50*1024,noise=lambda i:0):
    b={};m={}
    for k in ORDER:
        cfg=inputs._config(raw[k],k); recs=[]
        for i,n in enumerate(LENGTHS):
            ids=[R.randrange(cfg["vocab_size"]) for _ in range(n)]; t=text_at(i,1)
            recs.append(dict(index=STARTS[i],parts=1,length=n,text_sha256=sha(t.encode()),ids=ids,ids_sha256=sha(struct.pack("<"+"I"*n,*ids))))
        b[k]=dict(source=MODELS[k],cfg=cfg,records=recs,raw_config=json.dumps(raw[k]))
        sh=fixtures.shapes(cfg); L=cfg["num_hidden_layers"]; g=sum(a*c//32 for a,c in sh.values())*L; rows=sum(a for a,c in sh.values())*L; hg=cfg["vocab_size"]*cfg["hidden_size"]//32
        arr,kv=me._sizes(cfg)
        e1=dict(status="pass",differences=0,cfg=cfg,AB=dg(k,"AB"),C=dg(k,"C"),arrays=arr,r4=dict(m_bits=4,real_packed_payload_bpw_mean=4.25,clamped_shift_groups=0),
          stats=dict(shapes={n:list(s) for n,s in sh.items()},projections=dict(matrices=7*L,groups=g,rows=rows,rounded=0,no_rounding=rows,sparse=0,general=0),histogram={"5":g-3,"8":3},head_int8=dict(groups=hg,rounded=0,histogram={"9":hg-1,"13":1})))
        e2=dict(status="pass",differences=0,comparisons=dict(intermediate_arrays=240*L,logit_values=3*sum(LENGTHS)*cfg["vocab_size"]),prefixes=[dict(logits=dg(k,i,1),kv=dg(k,i,2)) for i in range(8)])
        e3=dict(status="pass",differences=0,decisions_per_variant=512,feedback_per_variant=504,tokens_sha256=dg(k,"t"),logits_sha256=dg(k,"l"),per_prompt=[dict(input_tokens=n,distinct_ids=20,changes=40,tokens_sha256=dg(k,i,3),logits_sha256=dg(k,i,4),kv_sha256=dg(k,i,5)) for i,n in enumerate(LENGTHS)])
        rw=[]
        for i,v in enumerate(me.ORDER):
            h=(arr[v]+kv)//1024+narzut+noise(i)
            rw.append(dict(variant=v,pid=100+i,cpu=0,threads=1,VmHWM_KiB=h,VmRSS_KiB=h-5,VmSwap_KiB=0,AnonHugePages_KiB=0,array_bytes=arr[v],kv_bytes=kv,overhead_bytes=h*1024-arr[v]-kv,generated=512,cpu_pinned=True,thp_disabled=True,logits_sha256=e3["logits_sha256"],tokens_sha256=e3["tokens_sha256"]))
        m[k]=dict(E1=e1,E2=e2,E3=e3,E4=me.evaluate(rw,dict(cfg=cfg,**{h:e3[h] for h in sc.HASHES})))
    r=dict(protocol=sc.PROTOCOL,reference=sc.pinned.REV,synthetic=False,complete=True,libs={"abc20.so":dg(1),"ref.so":dg(2)},inputs=b,models=m)
    r=json.loads(canonical(r)); r["input_sha256"]=sha(canonical(r["inputs"])); return r
def regrade(r,k):
    c=r["inputs"][k]["cfg"]; e=r["models"][k]; e["E4"]=json.loads(canonical(me.evaluate(e["E4"]["rows"],dict(cfg=c,**{h:e["E3"][h] for h in sc.HASHES}))))
def verdict(r,pin=None):
    try: return sc.evaluate(json.loads(canonical(r)),pin or r["input_sha256"])["status"]
    except Exception as e: return "odrzucone: "+type(e).__name__+" "+str(e)[:60]
good=make(); print("dobry:",verdict(good)," duży narzut 400 MiB:",verdict(make(400*1024))," szum w A:",verdict(make(50*1024,lambda i:30000 if i==5 else 0)),{k:round(good["models"][k]["E4"]["summary"]["worst_C_over_A"],4) for k in ORDER}); assert verdict(good)=="pass"
k="qwen3"
def rows(r): return r["models"][k]["E4"]["rows"]
def eqA(r):
    for x in rows(r):
        h=1000000 if x["variant"]!="C" else 800000
        x.update(VmHWM_KiB=h,VmRSS_KiB=h,overhead_bytes=h*1024-x["array_bytes"]-x["kv_bytes"])
def over(r): eqA(r); x=[x for x in rows(r) if x["variant"]=="C"][0]; x["VmHWM_KiB"]+=1; x["overhead_bytes"]+=1024
def setr(i,**kw):
    def f(r):
        rows(r)[i].update(kw); x=rows(r)[i]; x["overhead_bytes"]=x["VmHWM_KiB"]*1024-x["array_bytes"]-x["kv_bytes"]
    return f
def cfgq(r): r["inputs"][k]["cfg"].pop("has_qk_norm"); r["input_sha256"]=sha(canonical(r["inputs"]))
def cfgf(r):
    for c in (r["inputs"][k]["cfg"],r["models"][k]["E1"]["cfg"]): c["has_qk_norm"]=False
    r["input_sha256"]=sha(canonical(r["inputs"]))
def dup(r): q=r["inputs"][k]["records"]; q[1]=q[0]; r["input_sha256"]=sha(canonical(r["inputs"]))
def dup2(r):
    q=r["inputs"][k]["records"]; q[5]["ids"][:32]=q[0]["ids"]; q[5]["ids_sha256"]=sha(struct.pack("<200I",*q[5]["ids"])); r["input_sha256"]=sha(canonical(r["inputs"]))
def swapv(r): a=rows(r); a[0],a[2]=a[2],a[0]
T=[("próg dokładnie 4/5",eqA,1,("pass",)),("próg o 1 KiB za dużo",over,1,("fail",)),("zamienione wiersze A i C",swapv,1,None),("etykieta C na danych B",setr(1,variant="C"),1,None),
("powtórzony ciąg",dup,0,None),("wspólny początek 32 i 200",dup2,0,None),("zły token w E4",setr(4,tokens_sha256=dg("x")),1,("fail",None)),("inne logity w E4",setr(8,logits_sha256=dg("x")),1,("fail",None)),
("brak has_qk_norm",cfgq,0,None),("has_qk_norm=False wszędzie",cfgf,1,None),("brak procesu",lambda r:rows(r).pop(),1,None),("brak procesu bez przeliczenia",lambda r:rows(r).pop(),0,None),("dziesiąty proces",lambda r:rows(r).append(dict(rows(r)[0],pid=999)),1,None),
("VmSwap 4",setr(3,VmSwap_KiB=4),1,None),("THP 2048",setr(3,AnonHugePages_KiB=2048),1,None),("dwa wątki",setr(3,threads=2),1,None),("inny CPU",setr(3,cpu=1),1,None),("ten sam PID",setr(3,pid=100),1,None),
("505 zamiast 512",setr(3,generated=505),1,None),("odjęty narzut bez przeliczenia",lambda r:rows(r)[2].update(VmHWM_KiB=rows(r)[2]["VmHWM_KiB"]-9999),0,None),("dopisany status pass",lambda r:(over(r),regrade(r,k),r["models"][k]["E4"].update(status="pass")),0,None),
("brak modelu",lambda r:r["models"].pop("smol360"),0,None),("E3 różnice 1",lambda r:r["models"][k]["E3"].update(differences=1),0,None),("E3 pusta lista",lambda r:r["models"][k]["E3"].update(per_prompt=[]),0,None),("E2 mniej porównań",lambda r:r["models"][k]["E2"]["comparisons"].update(logit_values=1),0,None),
("complete=False",lambda r:r.update(complete=False),0,None),("synthetic=True",lambda r:r.update(synthetic=True),0,None),("inna rewizja",lambda r:r.update(reference="0"*40),0,None),("m_bits 5",lambda r:r["models"][k]["E1"]["r4"].update(m_bits=5),0,None),
("inny model w źródle",lambda r:(r["inputs"][k]["source"].update(rev="0"*40),r.update(input_sha256=sha(canonical(r["inputs"])))),0,None),("jednakowe pakiety AB i C",lambda r:r["models"][k]["E1"].update(C=r["models"][k]["E1"]["AB"]),0,None)]
bad=0
for n,f,re_,exp in T:
    r=copy.deepcopy(good); f(r)
    if re_:
        try: regrade(r,k)
        except Exception as e: pass
    v=verdict(r); ok=(v in exp if exp else False) or (v.startswith("odrzucone") and (exp is None or None in exp)) or (exp is None and v=="inconclusive"); bad+=not ok; print("OK " if ok else "ŹLE",n,"->",v)
p=P+"/../rap.json"; d=canonical(good); h=sha(d); open(p,"wb").write(d); print("plik:",sc.evaluate(sc.load_report(p,h),good["input_sha256"]))
for n,x,hh in (("ucięty",d[:-50],h),("ucięty z własnym skrótem",d[:-50],sha(d[:-50])),("zły skrót",d,"0"*64),("spacja",d+b" ",sha(d+b" "))):
    open(p,"wb").write(x)
    try: sc.load_report(p,hh); print("ŹLE",n); bad+=1
    except Exception as e: print("OK ",n,"->",type(e).__name__,str(e)[:50])
print("zły skrót wejść:",verdict(good,"0"*64)); print("błędów",bad,"z",len(T)+4)
