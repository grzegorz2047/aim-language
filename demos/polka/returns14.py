"""Półka CLI. Zwrot fragmentu arkusza oraz osobna, dobrowolna ocena kolejki."""
import argparse
from collections import defaultdict
import csv
from dataclasses import dataclass
from functools import lru_cache
import hashlib
from io import StringIO
import json
from pathlib import Path
import random
import re
import secrets
import sys
import unicodedata

import numpy as np

HERE = Path(__file__).resolve().parent
if __name__ == "__main__":
    sys.path.insert(0, str(HERE.parents[1]))

from aim_lang.tools.csv_lookup import load, table
from aim_lang.records.schema import decode
from aim_lang.frames.program import FrameProgram

COLUMNS = ["raport", "pozycja", "magazyn", "sku", "ilosc", "polka"]
RANK = (4,3,1,1,0,0,2)
SMALL = 5
HEAD = 20
AUDIT = 10
PROTOCOL = "polka-1"


class Question(ValueError):
    """Nieznany raport lub niejednoznaczny wynik wstrzymuje całą operację."""


def _digest(obj):
    raw = json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",",":")).encode()
    return hashlib.sha256(raw).hexdigest()


def _quantity(text):
    if not re.fullmatch(r"[0-9]{1,8}",text) or int(text) > 16_777_215:
        raise Question("Jaka jest prawidłowa liczba sztuk w zakresie 0…16 777 215?")
    return int(text)


def _key(value):
    if (not 1 <= len(value) <= 100 or not value.isprintable() or value != value.strip()
            or value[:1] in "=+-@＝＋－＠" or "\ufffd" in value or unicodedata.normalize("NFC", value) != value):
        raise Question("Sprawdź magazyn, kod i półkę. Czy zapis jest jednoznaczny i bezpieczny dla arkusza?")
    return value


def _read(text):
    if len(text.encode("utf8")) > 2*1024**2:
        raise ValueError("Plik źródłowy przekracza 2 MiB.")
    names, rows = table(text, ";" if ";" in text.split("\n",1)[0] else ",")
    if names not in (["magazyn","sku","ilosc"], ["magazyn","sku","ilość"]) or len(rows) > 10_000:
        raise ValueError("Wymagany nagłówek magazyn;sku;ilosc i najwyżej 10 000 pozycji.")
    groups = defaultdict(list)
    for row in rows:
        groups[(_key(row["magazyn"]),_key(row["sku"]))].append(_quantity(row[names[-1]]))
    return groups


def _csv(names, rows):
    stream = StringIO(newline="")
    writer = csv.writer(stream,delimiter=";")
    writer.writerow(names)
    writer.writerows(rows)
    return "\ufeff"+stream.getvalue()


@lru_cache(maxsize=4)
def _load(data, suffix):
    return FrameProgram(data, suffix)


def _models(name):
    return tuple(_load((HERE/(name+suffix)).read_bytes(),suffix) for suffix in (".safetensors",".onnx"))


def _run(models, inputs, size):
    batch = np.frombuffer(b"".join(inputs),np.uint8).reshape(len(inputs),-1)
    results = []
    step = min(2048,*(m.limit for m in models))
    for start in range(0,len(batch),step):
        outputs = []
        for model in models:
            data, lengths, status = model.run(batch[start:start+step])
            if np.any(status) or np.any(lengths != size):
                raise ValueError("AIM odrzucił przynajmniej jeden rekord.")
            outputs.append(data[:,:size])
        if not np.array_equal(*outputs):
            raise ValueError("Różne wyniki ONNX i SafeTensors.")
        results.extend(map(bytes,outputs[0]))
    return results


def _u24(x):
    return x.to_bytes(3, "little")


@dataclass(frozen=True)
class Item:
    uid: str
    key: tuple
    book: tuple
    count: tuple

    def frame(self, new=None):
        counts = self.count if new is None else (new,)
        return (bytes([min(2,len(self.book)),min(2,len(counts))]) +
                _u24(self.book[0] if self.book else 0)+_u24(counts[0] if counts else 0))


class Report:
    """Odtworzenie tej samej kolejki wymaga tych samych wejść, progów, wersji i ziarna."""
    def __init__(self, book, count, *, absolute=3, percent=20, seed=15, nonce=None):
        for value,low,high in ((absolute,1,255),(percent,1,100),(seed,0,2**32-1)):
            if type(value) is not int or not low <= value <= high:
                raise ValueError(f"Wymagana liczba całkowita od {low} do {high}.")
        if nonce is None:
            nonce = secrets.token_hex(12)
        if not isinstance(nonce,str) or not re.fullmatch("[a-f0-9]{24}",nonce):
            raise ValueError("Niepoprawny identyfikator sesji.")
        left, right = _read(book), _read(count)
        self.stock, queue = _models("spis"), _models("kolejka")
        spec = dict(absolute=absolute,percent=percent,seed=seed,nonce=nonce)
        models = [model.digest for model in (*self.stock,*queue)]
        self.id = "R"+_digest([PROTOCOL,book,count,models,spec,HEAD,AUDIT,SMALL,RANK])[:32]
        self.manifest = dict(report=self.id,options=spec)
        self.items = {}
        for key in dict.fromkeys((*left,*right)):
            uid = "P"+_digest((self.id,key))[:24]
            self.items[uid] = Item(uid,key,tuple(left.get(key,())),tuple(right.get(key,())))
        rows = list(self.items.values())
        self.before = self._classify({})
        frames = []
        for item in rows:
            status, gap = self.before[item.uid]
            frames.append(bytes([status])+_u24(item.book[0] if item.book else 0)+_u24(gap)+bytes([absolute,percent]))
        self.reason = {x.uid:raw[0] for x,raw in zip(rows,_run(queue,frames,1),strict=True)}
        order = sorted(self.items,key=lambda uid:(RANK[self.reason[uid]],-self.before[uid][1]))
        self.queue = [uid for uid in order if self.before[uid][0] in (1,2,3,5) and len(self.items[uid].book)==1]
        # Obie metody dostają identyczny zbiór porównywalnych różnic w sztukach.
        self.pairs = [uid for uid in self.items if self.before[uid][0] in (1,2)]
        self.heads = {
            "rules":[uid for uid in order if self.before[uid][0] in (1,2)][:HEAD],
            "absolute":sorted(self.pairs,key=lambda uid:-self.before[uid][1])[:HEAD]}
        union = set(self.heads["rules"]) | set(self.heads["absolute"])
        outside = [uid for uid in self.items if uid not in union and self.before[uid][0] in (0,1,2)]
        self.sample = random.Random(seed).sample(outside,min(AUDIT,len(outside)))
        self.study = union | set(self.sample)

    @classmethod
    def restore(cls, book, count, text):
        manifest = decode(text)
        opt = manifest.get("options") if isinstance(manifest,dict) else None
        if not isinstance(opt,dict) or set(opt) != {"absolute","percent","seed","nonce"}:
            raise Question("Czy wskazano właściwy plik zlecenia?")
        report = cls(book,count,**opt)
        if report.manifest != manifest:
            raise Question("Źródła, model lub ustawienia się zmieniły. Przygotować nowy raport?")
        return report

    def _classify(self, values):
        frames = [item.frame(values.get(item.uid)) for item in self.items.values()]
        return {uid:(output[0],int.from_bytes(output[1:],"little"))
                for uid,output in zip(self.items,_run(self.stock,frames,4),strict=True)}

    def sheet(self, study=False):
        selected = [uid for uid in self.items if uid in self.study] if study else self.queue
        return _csv(COLUMNS, ((self.id,uid,*self.items[uid].key,"","") for uid in selected))

    def _answers(self, sheets, separate):
        valid = set(self.queue) | self.study
        provided = defaultdict(dict)
        for text in sheets:
            names, rows = table(text,";")
            if names != COLUMNS:
                raise Question("Czy to arkusz zwrotny CLI z oryginalnym nagłówkiem?")
            for row in rows:
                uid = row["pozycja"]
                if row["raport"] != self.id or uid not in valid:
                    raise Question("Czy wszystkie pozycje pochodzą z tego samego raportu?")
                if (row["magazyn"],row["sku"]) != self.items[uid].key:
                    raise Question("Czy zmieniono magazyn lub SKU? Sprawdź również zera wiodące.")
                shelf = row["polka"]
                if not row["ilosc"] and not shelf:
                    continue
                amount = _quantity(row["ilosc"])
                if shelf:
                    _key(shelf)
                    if not separate:
                        raise Question("Czy wpisy są z oddzielnych półek? Wymagana jawna zgoda na sumowanie.")
                group = provided[uid]
                if group and (not shelf or "" in group or shelf in group):
                    raise Question("Który wynik jest właściwy? Dwa wpisy bez rozłącznych półek.")
                group[shelf] = amount
        if not provided:
            raise Question("Które pozycje zostały ponownie policzone?")
        values = {uid:sum(group.values()) for uid,group in provided.items()}
        if max(values.values()) > 16_777_215:
            raise Question("Czy suma z osobnych półek jest prawidłowa? Przekroczono 16 777 215.")
        return values

    def merge(self, sheets, *, separate=False):
        values = self._answers(sheets,separate)
        after = self._classify(values)
        names = ["raport","pozycja","magazyn","sku","system","spis","powtorka","stan_przed","stan_po","roznica_po"]
        rows = []
        for uid,item in self.items.items():
            status, gap = after[uid]
            diff = (gap if status != 1 else -gap) if status < 3 else ""
            rows.append((self.id,uid,*item.key,json.dumps(item.book),json.dumps(item.count),
                         values.get(uid,""),self.before[uid][0],status,diff))
        summary = dict(report=self.id,rows=len(rows),returned=len(values),
                       outstanding=sum(code!=0 for code,_ in after.values()))
        return _csv(names,rows), summary

    def assess(self, sheets, *, consent, separate=False):
        if consent != self.id:
            raise Question("Czy wyrażasz zgodę na ocenę właśnie tego raportu? Podaj jego identyfikator.")
        values = self._answers(sheets,separate)
        after = self._classify(values)

        def stats(group):
            known = [uid for uid in group if uid in values]
            return dict(planned=len(group),checked=len(known),unknown=len(group)-len(known),
                        discrepancies=sum(after[u][0] in (1,2) for u in known),
                        confirmed=sum(self.before[u][0]==after[u][0] in (1,2) for u in known),
                        reversed=sum(self.before[u][0] in (1,2) and after[u][0] in (1,2) and
                                     self.before[u][0]!=after[u][0] for u in known),
                        hidden=sum(self.before[u][0]==0 and after[u][0] in (1,2) for u in known))

        def by_size(group):
            return dict(all=stats(group),small=stats([u for u in group if self.items[u].book[0]<=SMALL]))

        def measure(head):
            chosen = set(head)
            outside = [u for u in self.pairs if u not in chosen]
            return dict(first=by_size(head),missed=by_size(outside))

        return dict(report=self.id,unit="szt.",options=self.manifest["options"],small_max=SMALL,
                    comparable=len(self.pairs),limit=HEAD,random_outside=by_size(self.sample),
                    **{name:measure(head) for name,head in self.heads.items()})


def _save(path, text):
    with path.open("x", encoding="utf-8",newline="") as stream:
        stream.write(text)


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    for verb in ("issue","merge","assess"):
        p = commands.add_parser(verb)
        p.add_argument("folder", type=Path)
        p.add_argument("--system",type=Path, default=HERE/"system.csv")
        p.add_argument("--count",type=Path, default=HERE/"liczenie.csv")
        if verb == "issue":
            p.add_argument("--absolute",type=int,default=3)
            p.add_argument("--percent",type=int,default=20)
            p.add_argument("--seed",type=int,default=15)
        else:
            p.add_argument("returns",type=Path,nargs="+")
            p.add_argument("--separate-shelves",action="store_true")
            p.add_argument("-o","--output",type=Path,required=True)
            if verb == "assess":
                p.add_argument("--consent",required=True,metavar="REPORT")
    args = cli.parse_args(argv)
    try:
        book,count = load(args.system), load(args.count)
        info = args.folder/"zlecenie.json"
        if args.command=="issue":
            report = Report(book,count,absolute=args.absolute,percent=args.percent,seed=args.seed)
            args.folder.mkdir()
            _save(args.folder/"przelicz.csv",report.sheet())
            _save(args.folder/"proba.csv",report.sheet(study=True))
            _save(info,json.dumps(report.manifest,indent=2))
            summary = dict(report=report.id,recount=len(report.queue),study=len(report.study))
        else:
            report = Report.restore(book,count,load(info))
            sheets = (load(path) for path in args.returns)
            if args.command=="merge":
                text,summary = report.merge(sheets,separate=args.separate_shelves)
            else:
                summary = report.assess(sheets,consent=args.consent,separate=args.separate_shelves)
                text = json.dumps(summary,ensure_ascii=False,indent=2)
            _save(args.output,text)
        print(json.dumps(summary,ensure_ascii=False))
        return 0
    except Question as exc:
        print("ASK · "+str(exc),file=sys.stderr)
        return 2
    except (ValueError,OSError) as exc:
        print("Błąd · "+str(exc),file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
