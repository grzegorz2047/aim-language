"""Atomic source updates and coherent previews for AIM 22.1."""
from contextlib import nullcontext, redirect_stderr, redirect_stdout
from datetime import date, timedelta
import errno
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from aim_lang.assistant.facts import add_source, resolve
from aim_lang.assistant import replace as updater
from aim_lang.assistant import sources as facts

DEMOS = Path(__file__).resolve().parents[1] / "demos"
HEAD = (",".join(facts.COLUMNS) + "\n").encode()


def table(key, value="Rynek 8", ref="", *, scope="miasto"):
    return f"{key},{scope},punkt,paczka-a,*,2027-01-15,2027-01-15,{value},text,{ref}\n".encode()


def digest(raw):
    return sha256(raw).hexdigest()


def tree(path):
    # Include every directory and lock, including pre-existing empty or hidden files.
    return {p.relative_to(path).as_posix(): p.read_bytes() if p.is_file() else None for p in path.rglob("*")}


class ReplaceTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.dir = self.root / "project"
        self.dir.mkdir()
        for name in ("manifest.json", "paczka.csv", "punkty.csv", "zmiany.csv"):
            shutil.copyfile(DEMOS / "paczka22" / name, self.dir / name)
        self.manifest = self.dir / "manifest.json"
        self.packet = self.dir / "paczka.csv"
        self.change = self.dir / "zmiany.csv"
        self.f = self.root / "candidate.csv"
        self.g = self.root / "changes.csv"
        self.f.write_bytes(self.packet.read_bytes().replace(b"19:30", b"17:00"))
        self.g.write_bytes(HEAD)

    def metadata(self, sid, **kw):
        raw = json.loads(self.manifest.read_bytes())
        spec = next(s for s in raw["sources"] if s["id"] == sid)
        if kw:
            spec.update(**kw)
            self.manifest.write_bytes(json.dumps(raw).encode())
        return spec

    def change_file(self, raw, **kw):
        self.change.write_bytes(raw)
        self.metadata("zmiany", sha256=digest(raw), **kw)

    def update(self, **kw):
        return updater.replace(self.manifest, "paczka", self.f, **kw)

    def rejected(self, attempt, pattern=".*"):
        before = tree(self.root)
        with self.assertRaisesRegex((ValueError, OSError), pattern):
            attempt()
        self.assertEqual(tree(self.root), before)

    def test_temp_directory_with_noncanonical_path(self):
        # Windows runners may expose the short name of the temp directory.
        # An equivalent alias exercises the same check without requiring 8.3 support.
        expected = self.update()
        folder = self.root / "stage"
        (folder / "sub").mkdir(parents=True)
        alias = folder / "sub" / ".."
        with patch.object(updater, "TemporaryDirectory", return_value=nullcontext(str(alias))):
            self.assertEqual(self.update(), expected)

    def test_preview_commit_and_replay(self):
        before = tree(self.root)
        view = self.update()
        self.assertFalse(view["saved"])
        self.assertEqual(before, tree(self.root))
        self.assertEqual(len(view["changes"]), 1)
        change = view["changes"][0]
        self.assertEqual((change["source_id"], change["id"]), ("paczka", "T1"))
        self.assertIn("19:30", change["before"]["value"])
        self.assertIn("17:00", change["after"]["value"])
        self.assertTrue(view["sources"][0]["compared"])
        self.assertTrue(self.update(confirm=view["token"])["saved"])
        self.assertEqual(self.packet.read_bytes(), before["project/paczka.csv"])
        self.assertEqual((self.dir / self.metadata("paczka")["path"]).read_bytes(), self.f.read_bytes())
        self.rejected(lambda: self.update(confirm=view["token"]))

    def test_denial_changes_no_files_even_when_inputs_changed_in_place(self):
        token = self.update()["token"]
        for different in (dict(rank=self.metadata("paczka")["rank"]), dict(scopes=["miasto"]),
                          dict(days=14), dict(also=[("zmiany", self.g)])):
            self.rejected(lambda: self.update(confirm=token, **different))
        self.packet.write_bytes(self.packet.read_bytes() + b"\n")
        self.rejected(lambda: self.update(confirm=token))
        token = self.update()["token"]
        self.packet.write_bytes(self.packet.read_bytes() + b"\n")
        self.rejected(lambda: self.update(confirm=token))
        token = self.update()["token"]
        self.f.write_bytes(self.f.read_bytes() + b"\n")
        self.rejected(lambda: self.update(confirm=token))
        token = self.update()["token"]
        self.manifest.write_bytes(self.manifest.read_bytes() + b"\n")
        self.rejected(lambda: self.update(confirm=token))

    def test_changed_or_missing_predecessor_cannot_be_used_as_baseline(self):
        self.packet.write_bytes(self.f.read_bytes())
        for missing in (False, True):
            if missing:
                self.packet.unlink()
            result = self.update()
            self.assertFalse(result["sources"][0]["compared"])
            self.assertEqual(result["changes"], [])
            self.assertEqual(len(result["sources"][0]["rows"]), 2)
            self.assertIn("co znikło", str(result["messages"]))
        self.update(confirm=result["token"])
        self.assertFalse(self.packet.exists())
        self.assertTrue(self.update()["sources"][0]["compared"])

    def test_metadata_keeps_implicit_scope_and_non_default_rank(self):
        before = self.metadata("paczka", scopes=["miasto", "wies"], rank=6, expires="2098-04-04",
                               can_replace=["punkty"])
        rows = self.packet.read_bytes().splitlines()
        self.f.write_bytes(b"\r\n".join([rows[0], *reversed(rows[1:])]) + b"\r\n")
        view = self.update()
        self.assertEqual(view["changes"], [])
        self.assertEqual(view["sources"][0]["metadata_changed"], ["checked"])
        self.update(confirm=view["token"])
        after = self.metadata("paczka")
        for key in ("scopes", "rank", "expires", "can_replace"):
            self.assertEqual(before[key], after[key])
        self.assertEqual(after["checked"], date.today().isoformat())
        self.assertNotEqual(before["sha256"], after["sha256"])

    def test_move_claim_between_files_without_duplicate_intermediate_state(self):
        key = table("NEW", value="Lipowa 4")
        self.change_file(HEAD + key)
        self.f.write_bytes(HEAD + key)
        self.rejected(self.update)
        also = [("zmiany", self.g)]
        view = self.update(also=also)
        changes = {r["source_id"]: r for r in view["changes"] if r["id"] == "NEW"}
        self.assertIsNone(changes["zmiany"]["after"])
        self.assertIsNone(changes["paczka"]["before"])
        self.assertIn("nie ma żadnych wpisów", str(view["messages"]))
        self.update(also=also, confirm=view["token"])
        self.assertEqual(self.metadata("zmiany")["sha256"], digest(HEAD))
        self.assertEqual([r["source_id"] for r in facts.review(self.manifest)["claims"]
                          if r["id"] == "NEW"], ["paczka"])

    def test_two_empty_tables_have_distinct_immutable_locations(self):
        self.f.write_bytes(HEAD)
        also = [("zmiany", self.g)]
        view = self.update(also=also)
        self.update(also=also, confirm=view["token"])
        self.assertNotEqual(self.metadata("zmiany")["path"], self.metadata("paczka")["path"])
        self.assertTrue(all(s["state"] == "READ" for s in facts.review(self.manifest)["sources"]))

    def test_expiry_for_all_members_and_scope_of_options(self):
        for sid in ("paczka", "zmiany", "punkty"):
            self.metadata(sid, checked="2001-01-01", expires="2001-01-02")
        untouched = self.metadata("punkty")
        also = [("zmiany", self.g)]
        self.rejected(lambda: self.update(also=also), "paczka.*zmiany")
        self.rejected(lambda: self.update(also=also, days=30), "zmiany")
        flags = dict(also=also, days={"paczka": 30, "zmiany": 60}, rank=11, scopes=["miasto", "wies"])
        view = self.update(**flags)
        self.update(**flags, confirm=view["token"])
        for sid, n, rank, scopes in (("paczka", 30, 11, ["miasto", "wies"]), ("zmiany", 60, 8, ["miasto"])):
            spec = self.metadata(sid)
            self.assertEqual(spec["rank"], rank)
            self.assertEqual(spec["scopes"], scopes)
            self.assertEqual(spec["expires"], (date.today() + timedelta(days=n)).isoformat())
        self.assertEqual(untouched, self.metadata("punkty"))

    def test_unrelated_source_missing_changed_or_pending(self):
        self.change.write_bytes(self.change.read_bytes() + b"\n")
        self.rejected(self.update, "zmiany")
        self.change.unlink()
        self.rejected(self.update, "zmiany")
        txt = self.dir / "opis.txt"
        txt.write_bytes(b"Lokalny opis\n")
        self.metadata("zmiany", path=txt.name, sha256=digest(txt.read_bytes()))
        view = self.update()
        self.assertIn("zatwierdzenie", str(view["messages"]))
        self.rejected(lambda: self.update(also=[("zmiany", self.g)]), "zmiany")

    def test_validation_of_candidates_and_cli(self):
        for raw in (b"", HEAD.replace(b"scope", b"foo"), HEAD + table("X") * 2, HEAD + table("L2"),
                    HEAD + table("X", scope="obce"), HEAD + table("X").replace(b",text,", b",days,"),
                    HEAD + table("X").replace(b"2027-01-15", b"2027-02-29"),
                    self.f.read_bytes().replace(b",Rynek 8,2027-", b",nieznany,2027-")):
            self.f.write_bytes(raw)
            self.rejected(self.update)
        self.f.write_bytes(HEAD)
        command = [str(self.manifest), "paczka", "--file", str(self.f)]
        for flags in (["--also", f"paczka={self.g}"], ["--days", "5", "--days", "paczka=6"],
                      ["--days", "zmiany=5"], ["--days", "0"], ["--also", "bad"]):
            with redirect_stderr(StringIO()):
                self.assertEqual(updater.main(command + flags), 2)
        with redirect_stdout(StringIO()) as output:
            self.assertEqual(updater.main(command + ["--also", f"zmiany={self.g}", "--days", "30",
                                                     "--days", "zmiany=60"]), 0)
        self.assertEqual(len(json.loads(output.getvalue())["sources"]), 2)

    def test_links_after_newline_change_and_coherent_replacement(self):
        old = self.metadata("paczka")["sha256"]
        self.change_file(HEAD + table("UPDATE", ref="P1@" + old), can_replace=["paczka"])
        self.f.write_bytes(self.packet.read_bytes().replace(b"\n", b"\r\n"))
        self.rejected(self.update, "UPDATE")
        self.g.write_bytes(HEAD + table("UPDATE", ref="P1@" + digest(self.f.read_bytes())))
        flags = dict(also=[("zmiany", self.g)])
        view = self.update(**flags)
        self.assertEqual([x["id"] for x in view["changes"]], ["UPDATE"])
        self.rejected(lambda: self.update(confirm=view["token"]))
        self.update(**flags, confirm=view["token"])
        self.assertEqual(len(facts.review(self.manifest)["sources"]), 3)

    def test_report_all_bad_links_including_syntax(self):
        self.metadata("zmiany", can_replace=["paczka"])
        self.g.write_bytes(HEAD + table("FIRST", ref="P1") + table("SECOND", ref="P1@bad")
                           + table("THIRD", ref="P1@" + "0"*64))
        self.rejected(lambda: self.update(also=[("zmiany", self.g)]), "FIRST.*SECOND.*THIRD")

    def test_occupied_target_and_rollback_on_io_failure(self):
        flags = dict(also=[("zmiany", self.g)])
        result = self.update(**flags)
        targets = [self.dir / s["source"]["path"] for s in result["sources"]]
        flags["confirm"] = result["token"]
        targets[1].write_bytes(b"partial")
        self.rejected(lambda: self.update(**flags))
        targets[1].unlink()
        with patch.object(updater.os, "replace", side_effect=PermissionError("busy")):
            self.rejected(lambda: self.update(**flags))
        targets[0].write_bytes(self.f.read_bytes())
        with patch.object(updater.os, "replace", side_effect=PermissionError("busy")):
            self.rejected(lambda: self.update(**flags))
        self.assertTrue(self.update(**flags)["saved"])
        self.assertEqual(targets[0].read_bytes(), self.f.read_bytes())
        self.assertFalse((self.dir / ".aim-replace.lock").exists())

    def test_removable_drive_without_hard_links(self):
        token = self.update()["token"]
        with patch.object(updater.os, "link", side_effect=OSError(errno.EOPNOTSUPP, "unsupported")):
            with patch.object(updater.os, "replace", side_effect=PermissionError("busy")):
                self.rejected(lambda: self.update(confirm=token))
            self.assertTrue(self.update(confirm=token)["saved"])
        self.assertEqual((self.dir / self.metadata("paczka")["path"]).read_bytes(), self.f.read_bytes())

    def test_concurrent_mutation_during_publication_is_preserved(self):
        token = self.update()["token"]
        custom = self.change.read_bytes() + b"\n"
        expected = tree(self.root)
        expected["project/zmiany.csv"] = custom
        link = updater.os.link

        def race(*args):
            link(*args)
            self.change.write_bytes(custom)

        with patch.object(updater.os, "link", race), self.assertRaisesRegex(ValueError, "Projekt"):
            self.update(confirm=token)
        self.assertEqual(tree(self.root), expected)

    def test_assistant_replaces_both_ends_preserving_metadata(self):
        root = self.root / "assistant"
        shutil.copytree(DEMOS / "dojazd21", root)
        path = root / "dojazd.aim"
        old = (root / "plan.csv").read_bytes()
        new = old.replace(b"2027-01-31", b"2027-02-28")
        self.f.write_bytes(new)
        self.g.write_bytes((root / "zmiana.csv").read_bytes().replace(digest(old).encode(), digest(new).encode()))
        flags = dict(also=[("zmiana", self.g)])

        def apply(**kwargs):
            return add_source(path, "plan", self.f, **flags, **kwargs)

        self.rejected(lambda: add_source(path, "plan", self.f), "B7")
        result = apply()
        for drift in (dict(rank=1), dict(days=7), dict(scopes=["A", "B"])):
            self.rejected(lambda: apply(**drift, confirm=result["token"]))
        self.assertTrue(apply(confirm=result["token"])["saved"])
        answer = resolve(path, "sala", dict(grupa="B"), day="2027-01-12", today=date.today().isoformat())
        self.assertEqual(answer["value"], "7")


if __name__ == "__main__":
    unittest.main()
