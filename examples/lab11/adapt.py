"""Lokalny eksperyment jednoprzebiegowego dostrajania modelu z AIM Lab 10."""
import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

if __name__=="__main__":
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[key]="1"
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]))

import numpy as np
from aim_lang.records.source import compile_record
from aim_lang.core.contracts import load_tensors, save_tensors
from examples.lab10.strokes import HERE as ORIGINAL, UNKNOWN, F, GROUP, sketch, raster, examples
from aim_lang.frames.program import FrameProgram

MODES=("frozen","replace","pa")
C=0.06
MARGIN=25000.
STYLES=((.45,-.18),(-.42,.24),(.22,.31))


def shifted(writer,seed,count):
    """Trzy odmienne sposoby pochylania znaków, bez odczytu plików użytkownika."""
    slope,angle=STYLES[writer]
    rng=np.random.default_rng(seed)
    labels=np.repeat(np.arange(UNKNOWN,dtype=np.uint8),count)
    rng.shuffle(labels)
    c,s=np.cos(angle),np.sin(angle)
    matrix=np.array([[1.,slope],[0.,1.]])@np.array([[c,-s],[s,c]])
    def draw(label):
        lines=sketch(rng,int(label))
        return raster([np.asarray(p)@matrix.T for p in lines],rng.uniform(1.25,1.9))
    return np.stack([draw(i) for i in labels]),labels


@dataclass
class Profile:
    weights: np.ndarray
    bias: np.ndarray

    @classmethod
    def base(cls):
        t=load_tensors((ORIGINAL/"centers.safetensors").read_bytes())
        return cls(t["weight"].copy(),t["bias"].copy())

    def pack(self):
        return save_tensors({"weight":self.weights,"bias":self.bias})

    def scores(self,x):
        return x.astype(np.float64) @ self.weights.astype(np.float64).T+self.bias

    def correct(self,row,label,mode):
        if mode not in MODES or type(label) is not int or not 0<=label<UNKNOWN:
            raise ValueError("Potrzebna jest potwierdzona etykieta od 0 do 11 oraz znana metoda.")
        if row.shape!=(F,) or row.dtype!=np.uint8 or not row.any():
            raise ValueError("Potrzebna jest niepusta siatka 16 × 16 w bajtach.")
        scores=self.scores(row)
        wrong=int(scores.argmax())
        if wrong//GROUP==label or mode=="frozen":
            return False
        start=GROUP*label
        right=start+int(scores[start:start+GROUP].argmax())
        x=row.astype(np.float64)
        if mode=="replace":
            # Najbliższy ośrodek poprawnej klasy zastępuje nowy wzór.
            w=np.clip(np.rint(x/4),0,63)
            self.weights[right]=w
            self.bias[right]=-2*(w@w)
        else:
            # PA-I na dwóch wierszach. Bias pozostaje zamrożony.
            step=min(C,(MARGIN+scores[wrong]-scores[right])/(2*(x@x)))
            self.weights[right]+=step*x
            self.weights[wrong]-=step*x
        return True

    def compile(self):
        with TemporaryDirectory(prefix="aim-rysik-") as tmp:
            (Path(tmp)/"centers.safetensors").write_bytes(self.pack())
            return compile_record((ORIGINAL/"rysik.aim").read_text("utf8"),tmp)


def predict(pair,profile,x):
    expected=profile.scores(x).argmax(axis=1)//GROUP
    for raw,kind in zip(pair,(".safetensors",".onnx"),strict=True):
        labels,length,status=FrameProgram(raw,kind).run(x)
        if (labels.shape!=(len(x),1) or not np.array_equal(labels[:,0],expected)
                or np.any(length!=1) or np.any(status!=0)):
            raise ValueError("Rozbieżność AIM z oczekiwanym wynikiem.")
    return expected


def online(stream,mode,corrupt=False):
    x,y=stream
    profile=Profile.base()
    mistakes,changes,flips=0,0,0
    for i,(row,label) in enumerate(zip(x,y,strict=True)):
        # Ocena przed pokazaniem etykiety, nigdy po aktualizacji na tej samej próbce.
        mistakes+=int(profile.scores(row).argmax()//GROUP!=label)
        label=int(label)
        if corrupt and i%6==0:
            label=(label+2)%UNKNOWN
            flips+=1
        changes+=profile.correct(row,label,mode)
    return profile,dict(stream_errors=mistakes,updates=changes,corrupted_labels=flips)


def assess(y,guess,base):
    known=y!=UNKNOWN
    return dict(correct=int((guess==y).sum()),count=len(y),
                gained=int(((guess==y)&(base!=y)).sum()),
                lost=int(((guess!=y)&(base==y)).sum()),
                false_accept=int(((guess!=y)&~known).sum()),
                false_reject=int(((guess==UNKNOWN)&known).sum()))


def select(candidate):
    """Wybór tylko z paneli kontrolnych, bez podglądu końcowej próby."""
    def passes(m):
        old,new=m["guard"],m["validation"]
        return (old["lost"]<=2 and old["false_accept"]<=candidate["frozen"]["guard"]["false_accept"]
                and new["correct"]>candidate["frozen"]["validation"]["correct"])
    eligible=[mode for mode in ("replace","pa") if passes(candidate[mode])]
    return max(eligible,key=lambda m:candidate[m]["validation"]["correct"],default="frozen")


def experiment(output=None):
    if output is not None:
        output=Path(output)
        output.mkdir(exist_ok=False)
    guard=examples(11001,20)
    old=examples(11002,80)
    trials=[]
    for writer in range(len(STYLES)):
        stream=shifted(writer,11100+writer,8)
        valid=shifted(writer,11200+writer,10)
        test=shifted(writer,11300+writer,64)
        sets={"guard":guard,"validation":valid,"old":old,"new":test}
        features=np.vstack([d[0] for d in sets.values()])
        for corrupt in (False,True):
            results={}
            artifacts={}
            for mode in MODES:
                profile,result=online(stream,mode,corrupt)
                pair=profile.compile()
                labels=predict(pair,profile,features)
                if mode=="frozen":
                    base=labels
                start=0
                for name,(_,y) in sets.items():
                    end=start+len(y)
                    result[name]=assess(y,labels[start:end],base[start:end])
                    start=end
                results[mode]=result
                artifacts[mode]=pair
            decision=select({mode:{key:r[key] for key in ("guard","validation")}
                             for mode,r in results.items()})
            if output is not None and not corrupt:
                for raw,ext in zip(artifacts[decision],("safetensors","onnx"),strict=True):
                    (output/f"profile-{writer}.{ext}").write_bytes(raw)
            trials.append(dict(writer=writer,corrupt=corrupt,selected=decision,methods=results))
    return dict(styles=STYLES,margin=MARGIN,step_cap=C,stream_count=96,trials=trials)


def totals(report,corrupt=False):
    trials=[t for t in report["trials"] if t["corrupt"]==corrupt]
    summary={}
    for mode in (*MODES,"selected"):
        rows=[t["methods"][t["selected"] if mode=="selected" else mode] for t in trials]
        summary[mode]={key:{metric:sum(row[key][metric] for row in rows) for metric in rows[0][key]}
                       for key in ("old","new")}
    return summary


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("-o","--output",type=Path,help="nowy katalog raportu i wybranych modeli")
    args=cli.parse_args()
    if args.output and args.output.exists():
        cli.error("Wybierz nowy katalog, aby nie nadpisać wyników.")
    result=experiment(args.output)
    if args.output:
        (args.output/"results.json").write_text(json.dumps(result,indent=2)+"\n","utf8")
    for corrupt in (False,True):
        print("Błędne etykiety" if corrupt else "Prawidłowe etykiety")
        print("Wybór", [t["selected"] for t in result["trials"] if t["corrupt"]==corrupt])
        for method,r in totals(result,corrupt).items():
            print(method,r)
