"""Próba poza AIM: wpisz długości i policz z góry to, co zależy tylko od rozmiarów i stałych całkowitych. Oryginałów nie zmienia."""
import sys,time
from collections import Counter
import numpy as np, onnx, onnxruntime as ort
from onnx import helper, numpy_helper as nh, TensorProto as T
sys.path.insert(0,sys.argv[1]); from aim_lang.net.build import OPS,GRAPH_OPS
INT={T.INT64,T.INT32,T.BOOL}
def one(n,vals,ops,ir):
    c=[nh.from_array(np.asarray(vals[i]),i) for i in dict.fromkeys(x for x in n.input if x)]
    g=helper.make_graph([n],"g",[],[onnx.ValueInfoProto(name=o) for o in n.output if o],c)
    o=ort.SessionOptions(); o.log_severity_level=4; o.intra_op_num_threads=1; o.graph_optimization_level=ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    return ort.InferenceSession(helper.make_model(g,opset_imports=ops,ir_version=ir).SerializeToString(),o).run(None,{})
def fold(m,dims,floats):
    g=m.graph; init={t.name:t for t in g.initializer}
    for v in g.input:
        for k,d in enumerate(v.type.tensor_type.shape.dim):
            if not d.HasField("dim_value") or d.dim_value<1:
                x=dims.get(d.dim_param,1); d.ClearField("dim_param"); d.dim_value=x
    for v in g.output:
        for d in v.type.tensor_type.shape.dim: d.ClearField("dim_param"); d.ClearField("dim_value")
    vals={}
    for t in g.initializer:
        if t.data_location!=T.EXTERNAL and (t.data_type in INT or floats and np.prod(t.dims)<=64): vals[t.name]=nh.to_array(t)
    gone=Counter(); big=0; fl=Counter()
    for r in range(40):
        del g.value_info[:]
        try: inf=onnx.shape_inference.infer_shapes(m,data_prop=True)
        except Exception as e: return None,str(e)[:90]
        shp={}
        for v in (*inf.graph.input,*inf.graph.value_info,*inf.graph.output):
            t=v.type.tensor_type
            if t.HasField("shape") and all(d.HasField("dim_value") for d in t.shape.dim): shp[v.name]=[d.dim_value for d in t.shape.dim]
        for t in g.initializer: shp[t.name]=list(t.dims)
        keep=[]; n0=len(g.node)
        for n in g.node:
            res=None
            if n.op_type=="Shape" and n.input[0] in shp:
                a={x.name:x.i for x in n.attribute}; s=shp[n.input[0]]; res=[np.array(s[a.get("start",0):a.get("end",len(s))],np.int64)]
            elif n.op_type=="Constant": res=[nh.to_array(n.attribute[0].t)] if n.attribute[0].name=="value" else None
            elif not n.domain and all(not i or i in vals for i in n.input) and not any(a.type==5 for a in n.attribute):
                try: res=one(n,vals,m.opset_import,m.ir_version)
                except Exception as e: res=None
            if res is not None and (floats or all(np.asarray(x).dtype.kind in "iub" for x in res) or n.op_type=="Constant"):
                for o,x in zip([o for o in n.output if o],res): vals[o]=np.asarray(x); big=max(big,x.size); fl[x.dtype.kind]+=1
                gone[n.op_type]+=1
            else: keep.append(n)
        keep=[onnx.NodeProto.FromString(n.SerializeToString()) for n in keep]
        used={i for n in keep for i in n.input}|{o.name for o in g.output}; have={t.name for t in g.initializer}
        del g.node[:]; g.node.extend(keep)
        for k,v in vals.items():
            if k in used and k not in have: g.initializer.append(nh.from_array(np.asarray(v),k))
        if len(keep)==n0: break
    # usuń działania bez wpływu na wyjścia
    need={o.name for o in g.output}; live=[]
    for n in reversed(g.node):
        if need&set(n.output): live.append(n); need|=set(n.input)
    N=set(OPS.values()); bad=Counter(n.op_type if not n.domain else "ms."+n.op_type for n in live if n.op_type not in N|GRAPH_OPS or n.domain)
    dyn=sum(any(o not in shp for o in n.output if o) for n in live)
    return dict(po=len(live),gone=gone,najw=big,rodz=dict(fl),bad=bad,bez_ksztaltu=dyn,rund=r+1),None
if __name__=="__main__":
    for lab,p in (l.split("|") for l in open(sys.argv[2],encoding="utf-8").read().split("\n") if l.strip()):
        m=onnx.load(p,load_external_data=False); n0=len(m.graph.node)
        names={d.dim_param for v in m.graph.input for d in v.type.tensor_type.shape.dim if d.dim_param}
        dims={k:1 if "batch" in k else 8 if "past" in k else 16 if "total" in k else 8 for k in names}
        t=time.time(); r,e=fold(m,dims,True)
        if n0<20: continue
        print(f"{lab:13} {n0:5} ->",e or f"{r['po']:5} rund {r['rund']} największa {r['najw']} rodzaje {r['rodz']} bez kształtu {r['bez_ksztaltu']} | znikło {dict(r['gone'].most_common(30))} | zostaje obcych {dict(r['bad'].most_common(8))}",f"{time.time()-t:.0f}s",sorted(names)[:7],flush=True)
