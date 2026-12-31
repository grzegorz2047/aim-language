"""Uczymy 16 ośrodków dla każdego znaku, potem kompilujemy rysik.aim."""
import os
import sys
from pathlib import Path

if __name__ == "__main__":
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[key] = "1"
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]))

import numpy as np
from aim_lang.core.contracts import save_tensors
from aim_lang.records.source import compile_record
from examples.lab10.strokes import HERE, F, H, GROUP, UNKNOWN, shape, raster, examples


def cluster(group, count):
    """Lloyd, najpierw punkt najbliższy średniej, potem najdalszy od dotychczasowych."""
    values = group.astype(np.float64)
    norm = (values**2).sum(axis=1)
    ids = [((values-values.mean(axis=0))**2).sum(axis=1).argmin()]
    distance = np.full(len(values),np.inf)
    for _ in range(count-1):
        distance = np.minimum(distance,((values-values[ids[-1]])**2).sum(axis=1))
        ids.append(distance.argmax())
    centers = values[ids]
    for _ in range(10):
        label = (norm[:,None]-2*values@centers.T+(centers**2).sum(axis=1)).argmin(axis=1)
        old = centers.copy()
        for i in range(count):
            if (label==i).any():
                centers[i] = values[label==i].mean(axis=0)
        if np.array_equal(old,centers):
            break
    return centers


def train(seed=1010):
    x,y = examples(seed,256)
    centers = [cluster(x[y==i],GROUP) for i in range(UNKNOWN)]
    centers += [cluster(x[y==UNKNOWN],GROUP-2),np.zeros((1,F)),np.full((1,F),252)]
    w = np.clip(np.rint(np.vstack(centers)/4),0,63).astype(np.float32)
    assert w.shape == (H,F)
    b = -2*(w**2).sum(axis=1)
    return save_tensors({"weight":w,"bias":b})


def main():
    (HERE/"centers.safetensors").write_bytes(train())
    safe,onnx = compile_record((HERE/"rysik.aim").read_text("utf8"),HERE)
    (HERE/"rysik.safetensors").write_bytes(safe)
    (HERE/"rysik.onnx").write_bytes(onnx)
    from aim_lang.frames.program import FrameProgram
    model = FrameProgram(onnx,".onnx")
    labels = [5]+[n for n in range(12) if n!=5]+[12,12]
    rows = np.stack([raster(shape(n)) for n in labels[:-2]]+
                    [np.zeros(F,np.uint8),np.full(F,255,np.uint8)])
    codes,length,status = model.run(rows)
    if not np.array_equal(codes[:,0],labels) or np.any(status) or np.any(length!=1):
        raise ValueError(f"Wzorce nie rozpoznane poprawnie. {codes[:,0]}")
    tests = [" ".join(map(str,row))+f",[{label}]" for row,label in zip(rows,labels)]
    (HERE/"rysik.test.csv").write_bytes(("\n".join(tests)+"\n").encode())
    print(len(safe),len(onnx),model.limit,labels)


if __name__ == "__main__":
    main()
