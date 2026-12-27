"""AIM text. Analiza i akceptacja są osobnymi operacjami."""
from pathlib import Path
import json
import re

import numpy as np

from aim_text_model import STATES, digest, open_files, run, version_folder
from aim_text_profile import (POLISH, ASCII, apply_edits, editable, edits, flags, plain,
                              recase, verify, words)
from aim_text_train import default_folder, vocabulary

METHODS = ("network", "no_context", "ngram", "dictionary", "ogonek")
LETTERS = dict(zip(ASCII[:-1], POLISH[:-1]))
LABELS = ("background", "task", "decision", "question")


def _session(graph):
    import onnxruntime as rt
    options = rt.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    return rt.InferenceSession(graph, options, providers=["CPUExecutionProvider"])


class Editor:
    """Wspólne przygotowanie kandydatów i okien dla obu wykonawców i metod kontrolnych."""
    def __init__(self, model_dir=None, *, backend="safetensors"):
        if backend not in ("safetensors", "onnx"):
            raise ValueError("Wybierz onnx lub safetensors.")
        self.root = version_folder(Path(model_dir) if model_dir is not None else default_folder())
        self.params, lexicon, self.files, self.manifest = open_files(self.root)
        self.mapping, self.groups, self.context = vocabulary(lexicon)
        self.pairs = {(i, j): count for i, j, count in lexicon["pairs"]}
        self.counts = dict(lexicon["forms"])
        self.totals = {k: sum(self.counts[w] for w in v) for k, v in self.groups.items()}
        self.features = {k: frozenset(v) for k, v in json.loads(self.files["features.json"]).items()}
        self.note_model = None
        self.backend = backend
        self.version = digest(self.files["language.safetensors"])
        if backend == "onnx":
            self.model = _session(self.files["language.onnx"])
            self.letters = _session(self.files["marks.onnx"])
        else:
            from safetensors.numpy import load
            tensors = load(self.files["marks.safetensors"])
            self.letters = [tensors[f"layers.{i}.{name}"].astype(np.int32)
                            for i in (0, 1) for name in ("weight", "bias")]

    def infer(self, rows):
        if self.backend == "safetensors":
            return run(self.params, rows)
        if (not isinstance(rows, np.ndarray) or rows.dtype != np.int32 or rows.ndim != 2
                or rows.shape[1] != 12 or not 1 <= len(rows) <= 4096):
            raise ValueError("Wejście musi być tablicą int32[B,12] dla 1…4096 okien.")
        return tuple(self.model.run(None, {"input": rows}))

    def _marks(self, tokens):
        data, targets = [], []
        results = [list(t.original) for t in tokens]
        for i, t in enumerate(tokens):
            padded = [26]*4 + [ord(c)-97 for c in t.key] + [26]*4
            for j, char in enumerate(t.original):
                if char.lower() in LETTERS:
                    data.append(padded[j:j+9])
                    targets.append((i, j))
        for start in range(0, len(data), 1024):
            x = np.asarray(data[start:start+1024], dtype=np.uint8)
            if self.backend == "onnx":
                labels, length, status = self.letters.run(None, {"input": x})
                if np.any(length != 1) or np.any(status):
                    raise ValueError("Błąd klasyfikatora znakowego.")
                labels = labels[:, 0]
            else:
                w, b, head, bias = self.letters
                selected = w.T[x + np.arange(9)*27]
                h = np.maximum(0, selected.sum(axis=1, dtype=np.int32) + b)
                labels = (h @ head.T + bias).argmax(axis=1)
            for label, (i, j) in zip(labels, targets[start:start+len(x)]):
                ch = results[i][j]
                if label == 1 or label == 2 and ch.lower() == "z":
                    value = "ź" if label == 2 else LETTERS[ch.lower()]
                    results[i][j] = value.upper() if ch.isupper() else value
        return ["".join(v) for v in results]

    def _prepare(self, text):
        revision = digest(verify(text))
        tokens = list(words(text))
        letters = self._marks(tokens)
        records = []
        for t, neural in zip(tokens, letters):
            choices = [t.original]
            for word in self.groups.get(t.key, ()):
                cased = recase(t.original, word)
                if cased not in choices and editable(t.original, cased):
                    choices.append(cased)
                    if len(choices) == 8:
                        break
            if neural not in choices and editable(t.original, neural):
                choices = choices[:7] + [neural]
            context = [self.context.get(w, 0) for w in t.context]
            ids = [self.mapping.get(w.lower(), 0) for w in choices]
            records.append(dict(start=t.start, end=t.end, original=t.original, choices=choices,
                                source_hash=revision, seen=self.totals.get(t.key, 0),
                                known=sum(i > 0 for i in ids), marks=neural,
                                ids=context + ids + [-1]*(8-len(ids))))
        return records

    def _rank(self, records, method):
        if method not in METHODS:
            raise ValueError("Nieznana metoda rankingu.")
        output = []
        for start in range(0, len(records), 1024):
            batch = records[start:start+1024]
            network = method in ("network", "no_context")
            if network:
                matrix = np.asarray([r["ids"] for r in batch], dtype=np.int32)
                if method == "no_context":
                    matrix[:, :4] = 0
                rank, best, action, status = self.infer(matrix)
                if np.any(status):
                    raise ValueError("Niezgodne indeksy przygotowane dla modelu.")
            for j, row in enumerate(batch):
                choices = row["choices"]
                ids = row["ids"]
                if network:
                    scores = rank[j, :len(choices)].tolist()
                    win, state = int(best[j]), STATES[action[j]]
                    ids = matrix[j].tolist()
                else:
                    if method == "ogonek":
                        scores = [int(c == row["marks"]) for c in choices]
                    else:
                        scores = [self.counts.get(c.lower(), 0) for c in choices]
                        if method == "ngram":
                            scores = [count + 4*sum(self.pairs.get((i, k), 0) for k in ids[:4])
                                      for count, i in zip(scores, ids[4:])]
                    win = scores.index(max(scores))
                    state = ("REVIEW" if scores.count(scores[win]) > 1 else
                             "SUGGEST" if win else "KEEP")
                sorted_scores = sorted(scores, reverse=True)
                margin = sorted_scores[0] - sorted_scores[1] if len(scores) >= 2 else None
                winner = choices[win]
                if not editable(row["original"], winner):
                    raise ValueError("Niedozwolony kandydat. Żadna zmiana nie została zastosowana.")
                reason = ("no_alternative" if len(scores) == 1 else
                          "tie" if margin == 0 else "low_margin" if state == "REVIEW" else
                          "keep_original" if state == "KEEP" else "proposal")
                output.append(dict(row, ids=ids, scores=scores, state=state, reason=reason,
                                   winner=winner, margin=margin,
                                   suggestion=winner if state == "SUGGEST" else choices[0]))
        return output

    def scan(self, text, *, method="network"):
        return self._rank(self._prepare(text), method)

    def compare(self, text):
        prepared = self._prepare(text)
        return {name: self._rank(prepared, name) for name in METHODS}

    def tasks(self, accepted_text):
        """Wywołuj dopiero po zatwierdzeniu tekstu. Źródłem offsetów jest ta wersja."""
        revision = digest(verify(accepted_text))
        rows = []
        start = offset = 0
        for match in re.finditer(r"\S[^\r\n]*?(?=(?<=[.!?])\s+[A-ZĄĆĘŁŃÓŚŹŻ]|[\r\n]|\Z)",
                                 accepted_text):
            value = match.group().rstrip()
            offset += len(accepted_text[start:match.start()].encode())
            end = offset + len(value.encode())
            features = flags(value, self.features)
            rows.append(dict(start=offset, end=end, text=value, flags=features, source_hash=revision))
            offset = end
            start = match.start() + len(value)
        if not rows:
            return []
        if self.note_model is None:
            self.note_model = _session(self.files["notes.onnx"])
        results = []
        for i in range(0, len(rows), 256):
            data = rows[i:i+256]
            x = np.asarray([r["flags"] for r in data], dtype=np.uint8)
            out, size, status = self.note_model.run(None, {"input": x})
            if np.any(status) or np.any(size != 2) or np.any(out[:, 0] > 3) or np.any(out[:, 1] > 1):
                raise ValueError("Niepoprawna odpowiedź modelu notatek.")
            for row, (label, timed) in zip(data, out):
                category = LABELS[label]
                if row["flags"][9] and (label == 1 or any(row["flags"][2:6])):
                    category = "review"
                results.append(dict(row, category=category, timed=bool(timed)))
        return results


def tasks(accepted_text, model_dir=None):
    return Editor(model_dir).tasks(accepted_text)


def main(argv=None):
    from aim_text_cli import main as cli
    return cli(argv)


if __name__ == "__main__":
    raise SystemExit(main())
