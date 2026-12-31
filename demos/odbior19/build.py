"""Generuje lokalną stronę z dwiema wersjami ucznia i jednym programem AIM."""
from pathlib import Path
import base64, json, hashlib, sys, itertools
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from demos.biblioteka18.uczen import Student
from aim_lang.records.extensions import compile_pair
from aim_lang.frames.program import FrameProgram
from aim_lang.tools.wasm import compile_plan


def model(pair):
    frame=FrameProgram(pair[0], ".safetensors")
    data,meta=compile_plan(frame.plan,frame.networks)
    return dict(meta, data=base64.b64encode(data).decode("ascii"),
                sha256=hashlib.sha256(pair[0]).hexdigest())


def check(pair):
    # Niezależne wyliczenie na zbiorze wszystkich obowiązujących dni.
    rows=[]
    expected=[]
    for a,b,c,z in itertools.product((0,4,11,14,32),(0,11,14,15,32),(0,11,14,19,32),range(8)):
        active={1<<i:v for i,v in enumerate((a,b,c)) if v and not z & (1<<i)}
        days=set(active.values())
        if not days: y=[0,0,5]
        elif len(days)>1: y=[3,0,7]
        elif 32 in days: y=[0,0,4]
        else: y=[1,days.pop(),8 if z else 9 if len(active)>1 else 10]
        rows.append([1,1,1,1,a,b,c,z])
        expected.append(y+[sum(active)])
    for i,y in enumerate(([0,0,1,0],[2,0,6,0],[0,0,2,0],[0,0,3,0])):
        row=[1,1,1,1,4,11,0,1]
        row[i]=0
        rows.append(row)
        expected.append(y)
    for blob,ext in zip(pair,[".safetensors",".onnx"]):
        p=FrameProgram(blob,ext)
        out,n,s=p.run(np.array(rows+[[1,1,1,1,33,11,1,0]],np.uint8))
        assert not s[:-1].any() and s[-1]==1 and n[-1]==0 and (n[:-1]==4).all()
        assert out[:-1].tolist()==expected
    print(len(rows)+1,"cases per engine")


def build(output, *, models=None):
    src=HERE.joinpath("termin.aim").read_text("utf8")
    pair=compile_pair(src)
    check(pair)
    policy=model(pair)
    for ext,raw in zip([".safetensors",".onnx"],pair):
        if models:
            (models/("termin"+ext)).write_bytes(raw)
    classifiers=[]
    lessons=[dict(question="frakcja "+word,id=i) for i,word in enumerate(["papier","szkło","bio"],1)]
    for extra in [[],[dict(question="frakcja makulaturę", id=1)]]:
        student=Student(lessons+extra,3)
        assert [student.ask("frakcja "+w) for w in ["papier","szkło","bio","makulaturę","plastik"]]==[1,2,3,int(bool(extra)),0]
        classifiers.append(dict(model(student.pair),vocab=student.vocab))
    assert classifiers[0]["sha256"] != classifiers[1]["sha256"]
    rows=json.loads((HERE/"zrodla.json").read_text("utf8"))
    obj=json.dumps(dict(rows=rows,policy=policy,models=classifiers),ensure_ascii=False).replace("<","\\u003c")
    html=HERE.joinpath("widok.html").read_text("utf8").replace("__MODELS__",obj)
    output.parent.mkdir(exist_ok=True, parents=True)
    output.write_text(html,"utf8",newline="\n")


if __name__=="__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("dist/odbior19.html"))
    build(parser.parse_args().output)
