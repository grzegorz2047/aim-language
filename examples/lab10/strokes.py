"""Autorskie kontury, generowanie próbek i normalizacja do pojedynczego rekordu AIM."""
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
NAMES = ("Koło", "Prostokąt", "Trójkąt", "Romb", "Strzałka w górę",
         "Strzałka w prawo", "Strzałka w dół", "Strzałka w lewo", "Plus", "Krzyżyk",
         "Potwierdzenie", "Gwiazda", "Nie rozpoznano")
UNKNOWN = 12
F, H, GROUP = 256, 208, 16


def orbit(n, star=False):
    points = []
    for i in range(n):
        rad = .5 if not star or i % 2 == 0 else .22
        angle = math.tau*i/n
        points.append((.5+rad*math.sin(angle), .5-rad*math.cos(angle)))
    return points+[points[0]]


def shape(label):
    """Łamane we współrzędnych 0…1, osobny ślad dla każdego podniesienia pisaka."""
    if label == 0:
        return [orbit(40)]
    if label == 1:
        return [[(0,0), (1,0), (1,1), (0,1), (0,0)]]
    if label == 2:
        return [[(.5,0), (1,1), (0,1), (.5,0)]]
    if label == 3:
        return [[(.5,0), (1,.5), (.5,1), (0,.5), (.5,0)]]
    if 4 <= label <= 7:
        arrow = [[(0,.5), (1,.5)], [(.56,0), (1,.5), (.56,1)]]
        for _ in range((label-5)%4):
            arrow = [[(1-y,x) for x,y in stroke] for stroke in arrow]
        return arrow
    if label == 8:
        return [[(0,.5), (1,.5)], [(.5,0), (.5,1)]]
    if label == 9:
        return [[(0,0), (1,1)], [(1,0), (0,1)]]
    if label == 10:
        return [[(0,.56), (.32,1), (1,0)]]
    if label == 11:
        return [orbit(10, True)]
    raise ValueError("Wybierz jeden z dwunastu symboli.")


def bbox(paths):
    if not paths or any(len(path) == 0 for path in paths) or sum(map(len, paths)) > 8192:
        raise ValueError("Narysuj jeden znak. Limit to 8192 punkty.")
    points = np.concatenate(paths, axis=0).astype(np.float64)
    if points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all() or np.max(abs(points)) > 1e6:
        raise ValueError("Niepoprawne współrzędne.")
    return points.min(axis=0), points.max(axis=0)


def place(paths, x, y, width, height):
    return [np.asarray(p, np.float64)*(width, height)+(x, y) for p in paths]


_AROUND = np.asarray([(i,j) for i in range(-1,2) for j in range(-1,2)])


def raster(paths, thickness=1.6):
    """Podpróbkowanie kolejnych odcinków. Zachowujemy osobne ślady, także przecięcia."""
    start, stop = bbox(paths)
    span = stop-start
    if not span.max():
        return np.zeros(F, np.uint8)
    # Prawie płaski znak pozostaje płaski, inne rysunki korzystają z całej siatki.
    scale = 11.5 / np.maximum(span, span.max()*.28)
    a, b = [], []
    for p in paths:
        line = (np.asarray(p)-(start+stop)/2)*scale+7.5
        a.append(line[:-1] if len(line)>1 else line)
        b.append(line[1:] if len(line)>1 else line)
    a = np.concatenate(a)
    delta = np.concatenate(b)-a
    count = 1+np.ceil(np.abs(delta).max(axis=1)*3).astype(int)
    total = int(count.sum())
    if total > 25000:
        raise ValueError("Za dużo odcinków. Narysuj prostszy znak.")
    idx = np.repeat(np.arange(len(a)), count)
    fraction = (np.arange(total)-(np.cumsum(count)-count)[idx])/np.maximum(1,count[idx]-1)
    dots = a[idx]+delta[idx]*fraction[:, None]
    pixels = np.rint(dots).astype(int)[:,None,:]+_AROUND
    dx,dy = (dots[:,None,:]-pixels).transpose(2,0,1)
    light = np.clip(np.rint(255*((thickness+1)*.5-np.sqrt(dx*dx+dy*dy))),0,255)
    result = np.zeros(F, np.uint8)
    np.maximum.at(result, pixels[:,:,1]*16+pixels[:,:,0], light.astype(np.uint8))
    return result


def sketch(rng, label, hard=False):
    """Losuj styl pisaka. Trudniejsza próba dodatkowo krzywi dłuższe odcinki."""
    if label == UNKNOWN:
        count = int(rng.integers(2,9))
        xy = rng.random((count,2))
        if count == 2:
            xy[1, rng.integers(2)] = xy[0, rng.integers(2)]
        if rng.random() < .18:
            xy = np.array([(0,0), (0,1), (1,1)]) if count%2 else np.array([(0,0), (1,0), (1,1)])
        return [xy]
    amount = 1.65 if hard else 1.
    angle = rng.normal(0,.075*amount)
    c, s = math.cos(angle), math.sin(angle)
    matrix = np.array([[c,-s],[s,c]]) @ np.array([[1,rng.normal(0,.06*amount)],[0,rng.uniform(.75,1.3)]])
    result = []
    for path in shape(label):
        p = np.asarray(path)
        v = (p-.5) @ matrix
        jitter = rng.normal(0,(.014 if label==0 else .034)*amount,v.shape)
        v += jitter
        if hard and label:
            mid = (v[1:]+v[:-1])*.5 + rng.normal(0,.035,v[1:].shape)
            line = np.empty((len(v)*2-1,2))
            line[::2], line[1::2] = v,mid
            v = line
        result.append(v)
    return result


def examples(seed, per_class, hard=False, *, paths=False):
    rng = np.random.default_rng(seed)
    labels = np.repeat(np.arange(13, dtype=np.uint8),per_class)
    rng.shuffle(labels)
    strokes = [sketch(rng, int(label), hard) for label in labels]
    if paths:
        return strokes, labels
    widths = rng.uniform(.98,2.1,len(labels))
    if hard:
        widths = rng.uniform(.75,2.5,len(labels))
    return np.stack([raster(p,w) for p,w in zip(strokes,widths)]), labels
