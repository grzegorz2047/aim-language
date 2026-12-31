"""Versioned catalog of local tools. Learning can choose only existing variants."""
from pathlib import Path
import re
import unicodedata
from copy import deepcopy

from aim_lang.tools.tool import Tool, decode, keys, phrase, printable, raw_file, require

_OVERRIDE = re.compile(r"(.+?)(?:,)? dziś w (warszawie|krakowie|gdańsku)\??")
_CITIES = {"warszawie":"Warszawa", "krakowie":"Kraków", "gdańsku":"Gdańsk"}


def ask():
    return dict(status="ASK", question="Wskaż konkretne narzędzie i miejsce lub potwierdź własny zwrot.")


def safe(text):
    return printable(text) and all(ch.isalpha() or ch.isdecimal() or ch in " -?" for ch in text)


class Catalog:
    def __init__(self, path):
        path = Path(path).resolve()
        data = decode(raw_file(path, 65536))
        keys(data, ("version","tools","intents"))
        require(type(data["version"]) is int and data["version"] == 1 and
                isinstance(data["tools"],list) and 1 <= len(data["tools"]) <= 16,
                "Katalog wymaga wersji 1 i listy 1–16 ustawień.")
        self.tools, self.by_phrase, self.destinations, self.intents = {}, {}, {}, {}
        for file in data["tools"]:
            require(isinstance(file,str) and re.fullmatch(r"(?:[a-zA-Z0-9_-]+/){0,5}[a-zA-Z0-9_-]+\.json", file),
                    "Podaj plik JSON wewnątrz katalogu.")
            full = path.parent/file
            require(full.resolve().is_relative_to(path.parent) and not full.is_symlink(),
                    "Plik narzędzia poza katalogiem.")
            tool = Tool(full)
            name = tool.config["tool"]
            require(name not in self.tools, "Powtórzona nazwa narzędzia.")
            self.tools[name] = tool
            for q, values in tool.questions.items():
                require(q not in self.by_phrase and safe(q), "Niejednoznaczne lub niepoprawne pytanie katalogu.")
                self.by_phrase[q] = (name, values)
        require(isinstance(data["intents"], dict), "Brak słownika zastosowań katalogu.")
        for name, words in data["intents"].items():
            require(name in self.tools and isinstance(words,list) and 1 <= len(words) <= 64,
                    "Nieznane narzędzie lub niepoprawne słowa w intents.")
            for word in words:
                require(isinstance(word,str) and word.isalpha() and phrase(word) not in self.intents,
                        "Zastosowania muszą mieć jednoznaczne słowa.")
                self.intents[phrase(word)] = name
            for variant in self.tools[name].config["variants"]:
                key = (name, variant["label"])
                require(key not in self.destinations, "Powtórzona nazwa miejsca w narzędziu.")
                self.destinations[key] = variant["args"]

    def resolve(self, text, project=None, *, source="user"):
        if source != "user" or not printable(text):
            return None
        normalized = phrase(text)
        if normalized in self.by_phrase:
            return (*self.by_phrase[normalized], dict(method="explicit", authorized=False))
        if not project:
            return None
        match = _OVERRIDE.fullmatch(normalized)
        # The suffix has exactly three words. Extract the prefix before NFC
        # normalization, which can change both character and UTF-8 lengths.
        original = text.rsplit(" ", 3)[0].removesuffix(",") if match else text
        learned = unicodedata.normalize("NFC", original)
        if not safe(learned):
            return None
        from aim_learn17 import route
        names = {self.intents[w] for w in re.findall(r"\w+",phrase(learned)) if w in self.intents}
        if len(names) != 1:
            return None
        name = names.pop()
        evidence = route(project, learned, source=source)
        if match and not learned.endswith("?"):
            alternative = route(project, learned+"?", source=source)
            # Do not combine lessons from different project states. A final
            # question mark can belong to the shortcut or the whole sentence.
            if (evidence["profile"], evidence["revision"]) != (alternative["profile"], alternative["revision"]):
                return None
            if evidence["lesson"] is None:
                evidence = alternative
            elif alternative["lesson"] is not None and alternative["value"] != evidence["value"]:
                return None
        if evidence["lesson"] is not None:
            # Offsets refer to exactly what was typed, including decomposed
            # Unicode. The stored form remains available as lesson_evidence.
            evidence["evidence"] = dict(quote=original, span=[0, len(original.encode("utf-8"))])
        city = evidence["value"]
        if (name,city) not in self.destinations:
            return None
        if match:
            dest = _CITIES[match[2]]
            # A local city override may never switch between providers or tasks.
            if (name,dest) not in self.destinations:
                return None
            city = dest
        return name, self.destinations[name,city], dict(evidence,
            method="override" if match else "lesson", selected=city, tool=name)

    def execute(self, *, text, project=None, source="user", confirm=None, **options):
        chosen = self.resolve(text, project, source=source)
        if chosen is None:
            return ask()
        name, values, evidence = chosen

        def approve(plan):
            # Recheck lesson activation after a human has read the preview.
            return (confirm(dict(plan, routing=deepcopy(evidence))) is True
                    and self.resolve(text, project, source=source) == chosen)
        result = self.tools[name].execute(values=values, confirm=approve if confirm is not None else None, **options)
        return dict(result, routing=evidence)
