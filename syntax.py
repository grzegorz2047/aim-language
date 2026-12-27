"""Tokeny i sygnatury funkcji AIM, wraz z pozycjami w pliku źródłowym."""

import json
import re
from collections import deque
from dataclasses import dataclass

from integers import bounds
from network import CompileError


TOKEN = re.compile(
    r'\s+|#[^\n]*|"(?:[^"\\\n]|\\[^\n])*"|==|!=|<=|>=|->|[a-zA-Z_]\w*|[0-9]+|.'
)
KEYWORDS = {"let", "true", "false", "if", "else", "for", "in", "input", "print"}
Type = str | tuple[int, int]  # "bool" lub zakres liczby całkowitej


def source_error(source, pos, message):
    line = source.count("\n", 0, pos) + 1
    col = pos - source.rfind("\n", 0, pos)
    return CompileError(f"{line}:{col}  {message}")


@dataclass(frozen=True)
class Function:
    name: str
    position: int
    params: tuple[tuple[str, Type], ...]
    result: Type | None
    body: list[tuple[str, int]]


class Tokens:
    def __init__(self, source, tokens):
        self.source = source
        self.tokens = iter(tokens)
        self.pending = deque()
        self.advance()

    def advance(self):
        self.token, self.pos = (self.pending.popleft() if self.pending
                                else next(self.tokens, ("", len(self.source))))

    def peek(self, distance=1):
        while len(self.pending) < distance:
            self.pending.append(next(self.tokens, ("", len(self.source))))
        return self.pending[distance-1][0]

    def error(self, message, pos=None):
        raise source_error(self.source, self.pos if pos is None else pos, message)

    def accept(self, expected):
        if self.token != expected:
            return False
        self.advance()
        return True

    def expect(self, expected):
        if not self.accept(expected):
            self.error(f"Oczekiwano {expected!r}, znaleziono {self.token!r}.")

    def identifier(self):
        name = self.token
        if not name.isidentifier() or name in KEYWORDS:
            self.error(f"Niepoprawna nazwa {name!r}.")
        self.advance()
        return name

    def declared_type(self):
        if self.accept("bool"):
            return "bool"
        if not re.fullmatch(r"[ui][1-9][0-9]?", self.token):
            self.error("Oczekiwano typu bool, u1…u64 lub i2…i64.")
        signed = self.token[0] == "i"
        width = int(self.token[1:])
        if width > 64 or (signed and width < 2):
            self.error("Typ liczbowy musi należeć do zakresu u1…u64 lub i2…i64.")
        self.advance()
        return bounds(width, signed)

    def model(self):
        self.expect("model")
        name = self.identifier()
        if name in ("fn", "main", "return", "wrap", "len", "while"):
            self.error(f"Zastrzeżona nazwa modelu {name!r}.")
        self.expect("from")
        pos = self.pos
        if not self.token.startswith('"'):
            self.error('Podaj ścieżkę do modelu w podwójnych cudzysłowach.')
        try:
            path = json.loads(self.token)
            path.encode("utf-8")
        except ValueError:
            self.error("Niepoprawna ścieżka do modelu.")
        if not path or any(ord(char) < 32 for char in path):
            self.error("Niepoprawna ścieżka do modelu. Użyj / do rozdzielania katalogów.")
        self.advance()
        self.accept(";")
        return name, path, pos

    def function(self):
        self.expect("fn")
        position = self.pos
        name = self.identifier()
        if name in ("wrap", "return", "fn"):
            self.error(f"Zastrzeżona nazwa funkcji {name!r}.", position)
        self.expect("(")
        params = {}
        if self.token != ")":
            while True:
                if self.token in params:
                    self.error(f"Powtórzony parametr {self.token!r}.")
                parameter = self.identifier()
                self.expect(":")
                params[parameter] = self.declared_type()
                if not self.accept(","):
                    break
        self.expect(")")
        result = self.declared_type() if self.accept("->") else None
        if name == "main" and (params or result is not None):
            self.error("Punkt wejścia musi mieć postać fn main() bez typu wyniku.", position)
        self.expect("{")
        body = []
        level = 1
        while self.token:
            if self.token == "{":
                level += 1
            elif self.token == "}":
                level -= 1
                if not level:
                    # Własny koniec strumienia zachowuje lokalizację błędu w ciele.
                    body.append(("", self.pos))
                    self.advance()
                    self.accept(";")
                    return Function(name, position, tuple(params.items()), result, body)
            body.append((self.token, self.pos))
            self.advance()
        self.error(f"Brak zamknięcia ciała funkcji {name!r}.")


def split_program(source):
    """Zbierz wszystkie sygnatury przed rozwijaniem wywołań, niezależnie od kolejności."""
    cursor = Tokens(source, (
        (m.group(), m.start()) for m in TOKEN.finditer(source)
        if not m.group().isspace() and not m.group().startswith("#")
    ))
    functions = {}
    models = {}
    script = []
    depth = 0
    while cursor.token:
        # W starszych programach fn może być nazwą zmiennej lub bajtu.
        following = cursor.peek()
        if (cursor.token == "model" and following.isidentifier() and following not in KEYWORDS
                and cursor.peek(2) == "from" and cursor.peek(3).startswith('"')):
            if depth:
                cursor.error("Model zadeklaruj na najwyższym poziomie.")
            name, path, pos = cursor.model()
            if name in functions or name in models:
                cursor.error(f"Zajęta nazwa modelu {name!r}.", pos)
            models[name] = (path, pos)
            if script:
                script.append(("<fn>", pos))
        elif (cursor.token == "fn" and following.isidentifier()
                and following not in KEYWORDS and cursor.peek(2) == "("):
            if depth:
                cursor.error("Funkcję zadeklaruj na najwyższym poziomie.")
            function = cursor.function()
            if function.name in models:
                cursor.error(f"Nazwa {function.name!r} jest już nazwą modelu.", function.position)
            if function.name in functions:
                cursor.error(f"Powtórzona funkcja {function.name!r}.", function.position)
            functions[function.name] = function
            # Definicja nie może łączyć dwóch fragmentów wyrażenia.
            if script:
                script.append(("<fn>", function.position))
        else:
            depth += int(cursor.token == "{") - int(cursor.token == "}")
            script.append((cursor.token, cursor.pos))
            cursor.advance()
    if "main" in functions and script:
        cursor.error("Przenieś instrukcje z poziomu pliku do fn main().", script[0][1])
    return functions, script, models
