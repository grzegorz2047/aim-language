"""Przenoszenie pojedynczej, sprawdzonej wersji Pytania. Bez zapisu profilu ani rozmów."""
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
from zipfile import ZIP_STORED, BadZipFile, ZipFile, ZipInfo

from aim_chat_model import (RULES, RULE_ID, SLOTS, SOURCE, WIDTH, WORDS, Version,
                            cases, encoded, revision)

MAX_ARCHIVE = 256 * 1024
MEMBERS = {"manifest.json", "features.json", "rules.json", "report.json", "pytanie.aim",
           "intencje.safetensors", "pytanie.safetensors", "pytanie.onnx"}


def _archive(model):
    if model.parent_key != (revision(model.lessons[:-1]) if model.lessons else None):
        raise ValueError("Do pakietu wybierz aktywną wersję z przyjętymi lekcjami.")
    entries = {
        "pytanie.aim": SOURCE.encode("utf-8"),
        "intencje.safetensors": model.raw,
        "pytanie.safetensors": model.pair[0],
        "pytanie.onnx": model.pair[1],
        "rules.json": encoded(RULES),
        "features.json": encoded({
            "columns": model.columns, "names": model.names, "labels": model.labels,
            "layout": ["topic", "unknown", f"words[{WIDTH}]"], "type": "uint8",
            "output": ["ask", *SLOTS],
        }),
        "report.json": encoded({
            "checks_per_format": len(cases()), "zero_based_columns": True,
            "learned_columns": list(model.columns[len(WORDS):]),
            "passed": ["safetensors", "onnx"], "participants": 0, "promotion": False,
        }),
    }
    manifest = {
        "schema": "aim.chat.bundle/1", "revision": model.key, "parent": model.parent_key,
        "rules": RULE_ID, "private_words": len(model.lessons),
        "requires": ["aim.chat.pl/1", "plan.tsv"] + (["exact-phrase/1"] if any(" " in w for w in model.names) else []), "trainable": ["weight"],
        "sha256": {name: sha256(value).hexdigest() for name, value in entries.items()},
    }
    entries["manifest.json"] = encoded(manifest)
    output = BytesIO()
    with ZipFile(output, "w") as archive:
        for name, contents in sorted(entries.items()):
            # Stałe daty, system oraz uprawnienia. Brak ścieżek z maszyny źródłowej.
            info = ZipInfo(name, (1980, 1, 1, 0, 0, 0))
            info.create_system, info.external_attr = 3, 0o100600 << 16
            archive.writestr(info, contents)
    return output.getvalue()


@dataclass(frozen=True)
class Preview:
    data: bytes
    version: Version

    @property
    def token(self):
        return sha256(self.data).hexdigest()[:16]

    def describe(self):
        words = ", ".join(f"{word} → {SLOTS[y-1]} [{i}]" for word, y, i in self.version.lessons)
        return "\n".join((
            f"Wersja {self.version.key} · rodzic {self.version.parent_key or 'brak'}",
            f"Reguły {RULE_ID} · {len(cases())} kontroli w każdym formacie",
            f"Pliki ({len(self.data)} B) · " + ", ".join(sorted(MEMBERS)),
            "Uczone kolumny weight i prywatne słowa · " + (words or "brak, publiczna baza"),
            "Aplikacja dostarcza plan TSV, kontekst i rozpoznawanie słów zgodne z aim.chat.pl/1.",
            "Bez planu, profilu, historii zgód i przykładów treningowych. Bez badania na ludziach.",
            "Kopia jest niezależna od wygaśnięcia i usunięcia wpisów w profilu.",
            f"Przed zapisem sprawdź zawartość. Potwierdzenie · --confirm-export {self.token}",
        ))


def preview(active, *, include_words=False):
    """Publiczny eksport powstaje zawsze od zera. Nawet skrót nie zależy od profilu."""
    if type(include_words) is not bool:
        raise ValueError("Wymagany jawny wybór słownika.")
    if include_words and active.provisional:
        raise ValueError("Zgoda na próbę N+1 nie obejmuje eksportu kandydata.")
    version = Version.restore(active.lessons if include_words else ())
    if include_words and (active.key != version.key or active.pair != version.pair or
                          active.raw != version.raw or active.parent_key != version.parent_key):
        raise ValueError("Wersja aktywna nie odpowiada lekcjom.")
    return Preview(_archive(version), version)


def write_preview(path, view, confirmation):
    if confirmation != view.token:
        raise ValueError("Brak potwierdzenia lub zmieniona zawartość. Użyj --preview.")
    target = Path(path)
    if target.suffix.lower() != ".zip":
        raise ValueError("Wybierz nowy plik z rozszerzeniem .zip.")
    # Tryb wyłączny chroni przed nadpisaniem, również przez dowiązanie.
    stream = open(target, "xb", opener=lambda name, flags: os.open(name, flags, 0o600))
    try:
        with stream:
            stream.write(view.data)
    except BaseException:
        target.unlink(missing_ok=True)
        raise


def open_bundle(path):
    """Nie rozpakowuj na dysk ani nie wykonuj dostarczonych grafów przed kontrolą."""
    with Path(path).open("rb") as stream:
        raw = stream.read(MAX_ARCHIVE + 1)
    if len(raw) > MAX_ARCHIVE:
        raise ValueError("Pakiet czatu może mieć do 256 KiB.")
    try:
        with ZipFile(BytesIO(raw)) as archive:
            members = archive.infolist()
            if (len(members) != len(MEMBERS) or set(archive.namelist()) != MEMBERS or
                    any(m.compress_type != ZIP_STORED or m.file_size != m.compress_size or
                        m.file_size > MAX_ARCHIVE or m.flag_bits for m in members)):
                raise ValueError
            # Jedyną zmienną częścią są przyjęte lekcje. Budujemy z nich oczekiwany pakiet.
            features = json.loads(archive.read("features.json").decode("utf-8"))
            names, labels, columns = (features[k] for k in ("names", "labels", "columns"))
            if not all(type(v) is list and len(WORDS) <= len(v) <= WIDTH
                       for v in (names, labels, columns)):
                raise ValueError
            lessons = tuple(zip(names, labels, columns, strict=True))[len(WORDS):]
        version = Version.restore(lessons)
        if _archive(version) != raw:
            raise ValueError
    except (BadZipFile, ValueError, TypeError, KeyError, RecursionError, NotImplementedError):
        raise ValueError("Niezgodny lub zmieniony pakiet czatu. Użyj zgodnej wersji AIM.") from None
    return Preview(raw, version)
