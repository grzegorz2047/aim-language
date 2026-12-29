"""Tłumaczenia mają ten sam kod, układ i działające odnośniki co polskie oryginały."""
from pathlib import Path
import re
import unittest
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[1]
FENCE = re.compile(r"^(```+)([^\n]*)\n(.*?)^\1\s*$", re.S | re.M)
LINK = re.compile(r"(?<!!)\[(?:[^\[\]]|\[[^\]]*\])*\]\(([^)\s]+)\)")


def pairs():
    yield ROOT / "README.md", ROOT / "README.pl.md"
    for folder in sorted(p for p in (ROOT / "docs").iterdir() if re.fullmatch(r"[a-z]{2}", p.name)):
        for page in sorted(folder.glob("*.md")):
            yield page, ROOT / "docs" / page.name


def text(path):
    return path.read_text("utf-8-sig").replace("\r\n", "\n")


def prose(source):
    return FENCE.sub("", source)


def anchors(path):
    seen, found = {}, set()
    for title in re.findall(r"^#{1,6}\s+(.+?)\s*$", prose(text(path)), re.M):
        title = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", title)
        name = re.sub(r"[^\w -]", "", title.lower()).strip().replace(" ", "-")
        count = seen.get(name, 0)
        seen[name] = count + 1
        found.add(name + (f"-{count}" if count else ""))
    return found


class TranslationTests(unittest.TestCase):
    def test_same_code_and_layout(self):
        for page, original in pairs():
            with self.subTest(page=page.relative_to(ROOT).as_posix()):
                self.assertTrue(original.is_file(), "brak polskiego oryginału")
                new, old = text(page), text(original)
                self.assertEqual([m[1:3] for m in (x.groups() for x in FENCE.finditer(new))],
                                 [m[1:3] for m in (x.groups() for x in FENCE.finditer(old))], "kod")
                self.assertEqual(re.findall(r"<!--.*?-->", new, re.S), re.findall(r"<!--.*?-->", old, re.S), "oczekiwane wyniki")
                for name, rule in (("nagłówki", r"^(#{1,6}) "), ("tabele", r"^(\|)"), ("listy", r"^\s*([-*]|\d+\.) ")):
                    self.assertEqual(len(re.findall(rule, prose(new), re.M)), len(re.findall(rule, prose(old), re.M)), name)

    def test_links(self):
        for page, _ in pairs():
            for target in LINK.findall(prose(text(page)).replace(f"[Polski](../{page.name})", "")):
                if re.match(r"[a-z]+:", target):
                    continue
                with self.subTest(page=page.relative_to(ROOT).as_posix(), link=target):
                    raw, _, section = target.partition("#")
                    path = (page.parent / unquote(raw)).resolve() if raw else page
                    self.assertTrue(path.exists(), "brak pliku")
                    if page.name != "README.md" and path.parent == ROOT / "docs":
                        self.assertFalse((page.parent / path.name).exists(), "ta strona ma już tłumaczenie")
                    if section and path.suffix == ".md":
                        self.assertIn(unquote(section), anchors(path))


if __name__ == "__main__":
    unittest.main()
