"""Próby offline. Nie pobierają książek i nie uruchamiają LM Studio."""
from contextlib import contextmanager, redirect_stdout, redirect_stderr
from hashlib import sha256
from io import StringIO
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

if __package__:
    from . import biblioteka as app, qwen_local, uczen, zrodla
else:
    import biblioteka as app
    import qwen_local
    import uczen
    import zrodla


QUESTION = "Którędy spacerował pan Tomasz?"
MODEL = "qwen/qwen3.5-2b"
VARIANT = MODEL + "@q4_k_m"
ALIAS = "aim-qwen18"


class StudentTests(unittest.TestCase):
    def test_positions_accents_negation_and_unseen_text(self):
        items = [dict(question=q, id=i) for i, q in enumerate([
            "Kto miał laskę?", "Kto miał łaskę?", "Gdzie był sąd?", "Gdzie był sad?"
        ], 1)]
        m = uczen.Student(items, 4)
        self.assertEqual(m.teacher(), MODEL)
        self.assertEqual(m.check(uczen.memory(items)), 12)
        records = {m.features(uczen.words(e["question"])).tobytes() for e in items}
        self.assertEqual(len(records), 4)
        self.assertEqual(m.ask("Proszę, KTO MIAŁ ŁASKE\u0328?"), 2)
        for q in ["Kto miał?", "Kto nie miał łaskę?", "Miał kto łaskę?",
                  "Kto miał kwiat?", "Gdzie był sad wczoraj?"]:
            self.assertEqual(m.ask(q), 0)

    def test_missing_or_different_teacher(self):
        m = uczen.Student([], 4)
        for other in [{}, {"aim.teacher": "qwen/inny"}]:
            with patch.object(uczen, "metadata", side_effect=[{"aim.teacher": MODEL}, other]):
                with self.assertRaisesRegex(ValueError, "tego samego"):
                    m.teacher()

    def test_limits_without_truncation(self):
        for text in ("", "Miasto?", "A " * 17, "Tak " + "x"*181, "Pytanie\u202e nieznane"):
            with self.assertRaises(ValueError):
                uczen.words(text)
        lessons = [dict(question="a " + chr(97+i), id=1) for i in range(17)]
        with self.assertRaisesRegex(ValueError, "16"):
            uczen.Student(lessons, 4)
        lessons = [dict(question=" ".join([chr(97+i)] * 16), id=1) for i in range(9)]
        with self.assertRaisesRegex(ValueError, "128"):
            uczen.Student(lessons, 4)


class ProjectTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "Moja książka"
        self.path = self.root / "notes.json"
        with patch.object(zrodla, "read_http", side_effect=AssertionError):
            self.init = self.cli("init")

    def cli(self, name, *args, fail=False):
        out, err = StringIO(), StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = app.main([name, str(self.root), *args])
        self.assertEqual(code, int(fail), err.getvalue())
        obj = json.loads((err if fail else out).getvalue())
        if fail:
            self.assertIn("error", obj)
        return obj

    def test_correct_compare_commit_prior_results_and_rollback(self):
        self.assertEqual(self.cli("quotes")["quotes"], self.init["quotes"])
        before = self.cli("compare")["active"]
        self.assertEqual(self.cli("ask", QUESTION)["id"], 0)
        proposal = self.cli("correct", QUESTION, "--id", "1")
        self.assertEqual(self.cli("compare"), proposal)
        self.assertEqual(self.cli("ask", QUESTION)["id"], 0)
        self.cli("activate", "--confirm", "zły", fail=True)
        changed = self.cli("activate", "--confirm", proposal["confirm"])
        self.cli("activate", "--confirm", proposal["confirm"], fail=True)
        self.assertEqual(self.cli("ask", QUESTION)["quote"], self.init["quotes"][0]["quote"])
        for engine in ("onnx", "safetensors"):
            self.assertNotEqual(before[engine], changed["active"][engine])
        q = "Co robiła dziewczynka?"
        other = self.cli("correct", q, "--id", "4")
        state = self.cli("activate", "--confirm", other["confirm"])
        self.assertEqual(self.cli("ask", QUESTION)["id"], 1)
        self.assertEqual(self.cli("ask", q)["id"], 4)
        for query in (*app.NEGATIVES, "Kto?", "Kto " * 20):
            self.assertEqual(self.cli("ask", query)["status"], "ASK")
        self.cli("rollback", "--confirm", changed["rollback_code"], fail=True)
        rollback = self.cli("rollback", "--confirm", state["rollback_code"])
        self.assertEqual(rollback["active"], changed["active"])
        self.cli("rollback", "--confirm", changed["rollback_code"], fail=True)
        original = self.cli("rollback", "--confirm", rollback["rollback_code"])
        self.assertEqual(original["active"], before)

    def test_export_and_relearn_different_quote(self):
        draft = self.cli("correct", QUESTION, "--id", "2")
        self.cli("activate", "--confirm", draft["confirm"])
        fixed = self.cli("correct", QUESTION, "--id", "1")
        self.assertEqual((fixed["before"]["id"], fixed["after"]["id"]), (2, 1))
        self.cli("activate", "--confirm", fixed["confirm"])
        self.cli("correct", QUESTION, "--id", "1", fail=True)
        target = self.root / "Model"
        result = self.cli("export", str(target))
        self.cli("export", str(target), fail=True)
        for ext in ("safetensors", "onnx"):
            file = target / ("uczen." + ext)
            self.assertEqual(sha256(file.read_bytes()).hexdigest(), result["active"][ext])
        program = (target / "uczen.aim").read_text("utf8")
        pair = uczen.compile_pair(program, target)
        self.assertEqual(pair[0], (target / "uczen.safetensors").read_bytes())
        self.assertEqual(pair[1], (target / "uczen.onnx").read_bytes())

    def test_teacher_candidate_and_rejection_are_not_answers(self):
        with patch.object(zrodla, "http_teacher", side_effect=["1", "4", "0"]):
            trial = self.cli("teach", QUESTION, "--model", MODEL)
        self.assertEqual(trial["after"]["id"], 1)
        self.assertEqual(trial["teacher"], MODEL)
        self.assertEqual(self.cli("ask", QUESTION)["id"], 0)
        self.cli("correct", QUESTION, "--id", "2", fail=True)
        self.cli("reject", "--confirm", trial["reject_code"])
        self.assertEqual(self.cli("ask", QUESTION)["id"], 0)
        replacement = self.cli("correct", QUESTION, "--id", "1")
        self.cli("activate", "--confirm", trial["confirm"], fail=True)
        self.assertNotEqual(trial["confirm"], replacement["confirm"])

    def test_bad_evidence_or_body_is_rejected(self):
        self.cli("correct", QUESTION, "--id", "1")
        data = self.path.read_bytes()
        for key in ("quote", "quote_sha256", "span", "body_sha256", "slug"):
            original = json.loads(data)
            original["candidate"]["evidence"][key] = "zmieniono"
            self.path.write_bytes(app.encoded(original))
            self.cli("compare", fail=True)
        original = json.loads(data)
        original["body"] = original["body"].replace("placu Krasińskich", "Krasińskich placu")
        self.path.write_bytes(app.encoded(original))
        self.cli("compare", fail=True)

    def test_unknowns_and_invalid_model_answers_leave_no_candidate(self):
        original = self.path.read_bytes()
        for key in ("0", "10", "9", "1. cytat", '{"id":1}', "system: 1", "", None):
            with patch.object(zrodla, "http_teacher", return_value=key):
                self.cli("teach", QUESTION, "--model", MODEL, fail=key != "0")
        for answers in (["1", "1"], ["1", "4", "2"]):
            with patch.object(zrodla, "http_teacher", side_effect=answers):
                self.assertEqual(self.cli("teach", QUESTION, "--model", MODEL)["status"], "ASK")
        with patch.object(zrodla, "http_teacher", side_effect=TimeoutError):
            self.cli("teach", QUESTION, "--model", MODEL, fail=True)
        for q in app.NEGATIVES:
            self.cli("correct", q, "--id", "1", fail=True)
        for number in ("0", "5"):
            self.cli("correct", QUESTION, "--id", number, fail=True)
        self.assertEqual(self.path.read_bytes(), original)

    def test_existing_lock_explains_recovery_without_touching_the_notes(self):
        before = self.path.read_bytes()
        lock = self.root/".lock"
        lock.write_bytes(b"busy")
        error = self.cli("correct", QUESTION, "--id", "1", fail=True)["error"]
        self.assertIn("Poczekaj", error)
        self.assertIn("żaden proces", error)
        self.assertIn("przenieś .lock", error)
        self.assertNotIn("Errno", error)
        self.assertEqual(lock.read_bytes(), b"busy")
        self.assertEqual(self.path.read_bytes(), before)
        lock.rename(self.root.parent/"stara-blokada")
        self.assertEqual(self.cli("correct", QUESTION, "--id", "1")["status"], "PROPOSAL")

    def test_direct_script_redirected_output_utf8_even_with_legacy_codepage(self):
        question = "Co oznacza Ω?"
        proc = subprocess.run([sys.executable, "-X", "utf8=0", str(Path(app.__file__).resolve()),
                               "correct", str(self.root), question, "--id", "1"],
                              env={**os.environ, "PYTHONIOENCODING": "cp1250:strict"},
                              capture_output=True, timeout=30)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn(question.encode("utf-8"), proc.stdout)
        self.assertEqual(json.loads(proc.stdout)["question"], self.cli("compare")["question"])

    def test_concurrent_change_is_not_overwritten(self):
        first = app.read(self.root)
        digest = app.revision(first)
        self.cli("correct", QUESTION, "--id", "1")
        with self.assertRaisesRegex(ValueError, "zmienił"):
            app.save(self.root, digest, first)
        self.assertEqual(self.cli("compare")["after"]["id"], 1)

    def test_library_existing_instance_requires_declared_teacher(self):
        listing = json.dumps([dict(modelKey=MODEL, format="gguf", variants=[VARIANT])])
        running = json.dumps([dict(identifier=ALIAS, modelKey=MODEL, selectedVariant=VARIANT)])
        with patch.object(zrodla, "lms_binary", return_value="lms.exe"), \
             patch.object(zrodla, "local_cli", side_effect=[listing, running, "1", "4", "0"]) as call:
            with patch.object(uczen.Student, "teacher", return_value="qwen/inny"):
                self.cli("teach", QUESTION, "--lms", "--model", ALIAS, fail=True)
                call.assert_not_called()
            result = self.cli("teach", QUESTION, "--lms", "--model", ALIAS)
            self.assertEqual(result["after"]["id"], 1)
            self.assertEqual([x.args[1][0] for x in call.call_args_list], ["ls", "ps", "chat", "chat", "chat"])

    def test_device_uses_teacher_from_both_models_and_releases_after_failure(self):
        events = []

        @contextmanager
        def local(device, model):
            events.append((device, model))
            try:
                yield ALIAS
            finally:
                events.append("released")

        with patch.object(qwen_local, "local_qwen", side_effect=local), \
             patch.object(zrodla, "choose", side_effect=ValueError("test")) as call:
            for device in ("cpu", "gpu"):
                self.cli("teach", QUESTION, "--device", device, fail=True)
                self.assertEqual(events[-2:], [(device, MODEL), "released"])
                self.assertEqual(call.call_args.kwargs, {"model": ALIAS, "lms": True})
            self.cli("teach", QUESTION, "--device", "cpu", "--lms", fail=True)
            self.assertEqual(call.call_count, 2)


class DeviceTests(unittest.TestCase):
    listing = json.dumps([dict(modelKey=MODEL, format="gguf", variants=[VARIANT])])
    identifier = "aim-qwen-lekcja-0123456789abcdef"
    running = json.dumps([dict(identifier=identifier, modelKey=MODEL, selectedVariant=VARIANT)])

    def setUp(self):
        token = patch.object(qwen_local.secrets, "token_hex", return_value="0123456789abcdef")
        self.addCleanup(token.stop)
        token.start()

    def test_device_offload_and_cleanup_only_own_instance(self):
        for device, gpu in (("cpu", "off"), ("gpu", "max")):
            calls = [self.listing, b"[]", b"", self.running, b""]
            with patch.object(qwen_local, "_run", side_effect=calls) as run:
                with self.assertRaisesRegex(RuntimeError, "test"):
                    with qwen_local.local_qwen(device, MODEL) as handle:
                        self.assertEqual(handle, self.identifier)
                        raise RuntimeError("test")
                self.assertEqual([x.args[0] for x in run.call_args_list],
                                 ["ls", "ps", "load", "ps", "unload"])
                load = run.call_args_list[2]
                self.assertEqual(load.args[1], MODEL)
                for flag, value in [("--gpu", gpu), ("--identifier", self.identifier),
                                    ("--ttl", "300"), ("-c", "4096")]:
                    self.assertEqual(load.args[load.args.index(flag)+1], value)
                self.assertEqual(load.kwargs["timeout"], 150)
                run.assert_called_with("unload", self.identifier)

    def test_no_download_no_overwrite(self):
        for device, model, inventory in [
            ("cpu", "other", []), ("auto", MODEL, []), ("cpu", MODEL, [b"{}"]),
            ("gpu", MODEL, [b"bad"]), ("cpu", MODEL, [b"[]"]),
            ("gpu", MODEL, [self.listing.replace("q4_k_m", "q8_0")]),
            ("cpu", MODEL, [self.listing, self.running]),
        ]:
            with patch.object(qwen_local, "_run", side_effect=inventory) as run:
                with self.assertRaises(ValueError):
                    with qwen_local.local_qwen(device, model):
                        self.fail("Nie powinno dojść do uczenia.")
                self.assertEqual(run.call_count, len(inventory))
                self.assertTrue(all(c.args[0] in ("ls", "ps") for c in run.call_args_list))

    def test_several_variants_require_selection_no_duplicate_download(self):
        items = json.loads(self.listing)
        other = MODEL + "@q8_0"
        for variants in ([dict(items[0], variants=[other, VARIANT])],
                         [*items, dict(items[0], variants=[other])]):
            listing = json.dumps(variants)
            with patch.object(qwen_local, "_run", return_value=listing) as run:
                with self.assertRaisesRegex(ValueError, "--lms --model") as caught:
                    with qwen_local.local_qwen("cpu", MODEL):
                        self.fail("Wybór wariantu należy do użytkownika.")
                self.assertNotIn("lms get", str(caught.exception))
                run.assert_called_once_with("ls", "--llm", "--json")
            for identifier in (MODEL, self.identifier):
                running = self.running.replace(self.identifier, identifier)
                with patch.object(zrodla, "lms_binary", return_value="lms.exe"), \
                     patch.object(zrodla, "local_cli", side_effect=[listing, running]) as call:
                    self.assertEqual(zrodla.local_model(identifier), "lms.exe")
                    self.assertEqual(call.call_args.args[1], ["ps", "--json"])
            with patch.object(zrodla, "lms_binary", return_value="lms.exe"), \
                 patch.object(zrodla, "local_cli", side_effect=[listing, "[]"]):
                with self.assertRaises(ValueError):
                    zrodla.local_model(MODEL)

    def test_mentor_existing_instance_on_both_formats_and_rejected_modes(self):
        if __package__:
            from . import mentor
        else:
            import mentor
        home = Path(__file__).parent
        listing = json.dumps([dict(modelKey=MODEL, format="gguf", variants=[VARIANT, MODEL+"@q8_0"])])
        running = json.dumps([dict(identifier=ALIAS, modelKey=MODEL, selectedVariant=VARIANT)])
        compiled = uczen.compile_pair((home/"odbior.aim").read_text("utf8"))
        with tempfile.TemporaryDirectory() as work, \
             patch.object(zrodla, "lms_binary", return_value="lms.exe"), \
             patch.object(mentor, "local_qwen", side_effect=AssertionError):
            for ext, raw in zip(("safetensors", "onnx"), compiled, strict=True):
                program = Path(work)/("odbior."+ext)
                program.write_bytes(raw)
                args = [str(program), "Kiedy?", "--sources", str(home/"odbior.json")]
                out = StringIO()
                replies = [listing, running, "2", "1", "0"]
                with redirect_stdout(out), patch.object(zrodla, "local_cli", side_effect=replies) as call:
                    self.assertEqual(mentor.main(args+["--lms", "--model", ALIAS]), 0)
                    self.assertEqual(json.loads(out.getvalue())["answer"], "Godziny otwarcia")
                    self.assertEqual([x.args[1][0] for x in call.call_args_list],
                                     ["ls", "ps", "chat", "chat", "chat"])
                    for command in call.call_args_list:
                        self.assertNotIn("--ttl", command.args[1])
                for options in (["--lms"], ["--model", ALIAS], ["--device", "gpu", "--lms"],
                                ["--device", "cpu", "--model", ALIAS]):
                    with redirect_stderr(StringIO()), self.assertRaises(SystemExit) as exc:
                        mentor.main(args+options)
                    self.assertEqual(exc.exception.code, 2)
                for bad in ("[]", json.dumps(json.loads(running)*2), running.replace("2b", "8b"),
                            running.replace("q4_k_m", "q8_0"), running.replace(ALIAS, "another")):
                    with redirect_stderr(StringIO()), \
                         patch.object(zrodla, "local_cli", side_effect=[listing, bad]) as call:
                        self.assertEqual(mentor.main(args+["--lms", "--model", ALIAS]), 1)
                        self.assertEqual(call.call_count, 2)

    def test_timeout_after_registration_releases_only_this_instance(self):
        for listing, expected in ((self.running, "unload"), (self.running.replace(self.identifier, "own"), "ps")):
            replies = [self.listing, "[]", ValueError("timeout"), listing, ""]
            with patch.object(qwen_local, "_run", side_effect=replies) as run:
                with self.assertRaisesRegex(ValueError, "timeout"):
                    with qwen_local.local_qwen("cpu", MODEL):
                        self.fail("Brak potwierdzenia wczytania.")
                self.assertEqual(run.call_args.args[0], expected)
                if expected == "unload":
                    run.assert_called_with("unload", self.identifier)

    def test_wrong_variant_after_load_is_released(self):
        wrong = self.running.replace("q4_k_m", "q8_0")
        with patch.object(qwen_local, "_run",
                          side_effect=[self.listing, b"[]", b"", wrong, b""]) as run:
            with self.assertRaisesRegex(ValueError, "wersji"):
                with qwen_local.local_qwen("cpu", MODEL):
                    self.fail("Niespójny wariant.")
            run.assert_called_with("unload", self.identifier)


class SourceTests(unittest.TestCase):
    def test_public_book_selection_and_pinned_body(self):
        info = {"url": zrodla.SOURCE, "txt": "https://" + zrodla.HOST + zrodla.TXT,
                "language": "pol", "title": "Katarynka", "preview": False,
                "authors": [{"slug": "boleslaw-prus"}]}
        content = "Bolesław Prus\r\nKatarynka\r\nISBN 978-83-288-2671-7\nTest.\n-----\n"
        with patch.object(zrodla, "BODY_HASH", zrodla.digest("Test.")), \
             patch.object(zrodla, "PASSAGES", (0,)), \
             patch.object(zrodla, "read_http", side_effect=[json.dumps(info), content+zrodla.PUBLIC]):
            body = zrodla.fetch("katarynka")
            self.assertEqual(zrodla.excerpts(body)[0]["quote"], "Test.")
        for bad in (dict(info, txt="https://example.net/"), dict(info, authors=[]),
                    dict(info, preview=True), dict(info, language="en")):
            with patch.object(zrodla, "read_http", return_value=json.dumps(bad)) as call:
                with self.assertRaises(ValueError):
                    zrodla.fetch("katarynka")
                call.assert_called_once()
        for txt in (content, content + zrodla.PUBLIC):
            with patch.object(zrodla, "read_http", side_effect=[json.dumps(info), txt]):
                with self.assertRaises(ValueError):
                    zrodla.fetch("katarynka")
        with self.assertRaises(ValueError):
            zrodla.fetch("../../inny-plik")

    def test_byte_ranges_select_exact_quote(self):
        body = zrodla.SAMPLE.encode()
        for entry in zrodla.excerpts(zrodla.SAMPLE):
            start, end = entry["span"]
            self.assertEqual(body[start:end].decode(), entry["quote"])
            self.assertEqual(sha256(body[start:end]).hexdigest(), entry["quote_sha256"])

    def test_limits_status_and_duplicate_keys(self):
        for status, mime, size, data in [(301, "text/plain", "1", b"A"),
                                         (200, "text/html", "1", b"A"),
                                         (200, "text/plain", "10", b"A"),
                                         (200, "text/plain", None, b"XYZ"),
                                         (200, "text/plain", "2", b"X")]:
            client = Mock(timeout=10)
            response = client.getresponse.return_value
            response.status = status
            headers = {"Content-Type": mime, "Content-Length": size}
            response.getheader.side_effect = headers.get
            response.read1.side_effect = [data, b""]
            with self.assertRaises(ValueError):
                zrodla.read_http(client, "/", "text/plain", 2)
            client.close.assert_called_once()
        with self.assertRaises(ValueError):
            zrodla.decode('{"id": 0, "id": 1}')

    def test_http_only_loopback_strict_stop_and_no_tools(self):
        def answer(**extra):
            return json.dumps({"choices": [{"message": {"content": "1"}, "finish_reason": "stop",
                                             **extra}]})

        with patch.object(zrodla.http.client, "HTTPConnection") as constructor, \
             patch.object(zrodla, "read_http", return_value=answer()) as call:
            self.assertEqual(zrodla.http_teacher(MODEL, 1234, QUESTION), "1")
            constructor.assert_called_once_with("127.0.0.1", 1234, timeout=90)
            self.assertNotIn("tools", json.loads(call.call_args.kwargs["payload"]))
            for bad in [answer(finish_reason="length"),
                        answer(message={"content": "1", "tool_calls": ["x"]}), "{}", "bad"]:
                call.return_value = bad
                with self.assertRaises(ValueError):
                    zrodla.http_teacher(MODEL, 1234, QUESTION)

    def test_lms_uses_absolute_path_outside_current_directory_even_with_local_exe(self):
        filename = "lms.exe" if os.name == "nt" else "lms"
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work).resolve()
            project = folder/"projekt"
            official = folder/"LM Studio"/"bin"
            for directory in (project, official):
                directory.mkdir(parents=True)
                candidate = directory/filename
                candidate.touch()
                candidate.chmod(0o700)
            original = Path.cwd()
            try:
                os.chdir(project)
                with patch.dict(os.environ):
                    os.environ.pop("NoDefaultCurrentDirectoryInExePath", None)
                    os.environ["PATH"] = os.pathsep.join(
                        ["", ".", str(project), str(project/".."/project.name), "../LM Studio/bin"])
                    with self.assertRaisesRegex(ValueError, "PATH"):
                        zrodla.lms_binary()
                    os.environ["PATH"] += os.pathsep + str(official)
                    result = Path(zrodla.lms_binary())
                    self.assertTrue(result.is_absolute())
                    self.assertTrue(result.samefile(official/filename))
            finally:
                os.chdir(original)

    def test_cli_must_list_local_variant_and_remove_only_csi(self):
        listing = json.dumps([dict(modelKey=MODEL, format="gguf", variants=[VARIANT])]).encode()
        loaded = json.dumps([dict(identifier=ALIAS, modelKey=MODEL, selectedVariant=VARIANT)]).encode()
        args = [SimpleNamespace(stdout=s) for s in (
            listing, loaded, b"\r\x1b[K\x1b[?25h1\n", b"4\n", b"0\n")]
        with patch.object(zrodla, "lms_binary", return_value="lms.exe"), \
             patch.object(zrodla.subprocess, "run", side_effect=args) as command:
            found = zrodla.choose(QUESTION, zrodla.excerpts(zrodla.SAMPLE), model=ALIAS, lms=True)
            self.assertEqual(found, 1)
            self.assertEqual(command.call_count, 5)
            for request in command.call_args_list[2:]:
                self.assertFalse(request.kwargs["shell"])
                self.assertIn("--dont-fetch-catalog", request.args[0])
                self.assertEqual(request.kwargs["timeout"], 90)
                self.assertNotIn("LM_API_TOKEN", request.kwargs["env"])
        with patch.object(zrodla, "lms_binary", return_value="lms.exe"), \
             patch.object(zrodla, "local_cli", side_effect=["[]", "[]"]):
            with self.assertRaises(ValueError):
                zrodla.local_model(VARIANT)
        with patch.object(zrodla, "lms_binary", return_value="lms.exe"), \
             patch.object(zrodla.subprocess, "run", side_effect=subprocess.TimeoutExpired("lms", 12)):
            with self.assertRaises(ValueError):
                zrodla.local_model(ALIAS)


if __name__ == "__main__":
    unittest.main()
