"""Cross-platform checks for the local SYCL build contract. No compiler or GPU."""
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tools.qwen4 import sycl_build as build


class BuildTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory(prefix="zażółć gęślą ")
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.dll = self.root / "próba 1" / "smol.dll"
        self.manifest = build.manifest_path(self.dll)
        self.runtime = self.root / "bin"
        self.runtime.mkdir()
        (self.runtime / "clang++.exe").touch()
        expected = {}
        for name in build.RUNTIMES:
            data = name.encode("ascii")
            (self.runtime / name).write_bytes(data)
            expected[name] = sha256(data).hexdigest()
        self.enter_patch(patch.object(build, "RUNTIMES", expected))
        self.enter_patch(patch.object(build, "_check_environment"))
        self.tool = self.enter_patch(patch.object(build.subprocess, "run", side_effect=self.compile))

    def enter_patch(self, change):
        result = change.start()
        self.addCleanup(change.stop)
        return result

    @staticmethod
    def compile(command, **kwargs):
        if command[1] == "--version":
            return subprocess.CompletedProcess(command, 0,
                b"DPC++ compiler 7.2.1 build based on:\nTarget: x86_64-pc-windows-msvc\n")
        Path(command[-1]).write_bytes(b"synthetic build")
        return subprocess.CompletedProcess(command, 0)

    def test_build_exact_flags_and_no_paths(self):
        record = build.build(self.dll, self.runtime)
        self.assertEqual(self.tool.call_count, 2)
        args = self.tool.call_args.args[0]
        flags = ["-fsycl", "-O3", "-Werror", "-std=c++17", "-ffp-contract=off",
                 "-fno-fast-math", "-shared"]
        self.assertEqual(args[1:-3], flags + [f"-ffile-prefix-map={build.KERNELS}=.",
                                              "-Xlinker", "/Brepro"])
        self.assertEqual(record["flags"], flags + ["-ffile-prefix-map=<source>=.",
                                                    "-Xlinker", "/Brepro"])
        self.assertEqual(args[-3], build.KERNELS / build.ENTRY)
        self.assertEqual(record, json.loads(self.manifest.read_bytes()))
        self.assertEqual(record["compiler"], "DPC++ compiler 7.2.1")
        self.assertEqual(set(record["library"]), {"smol.dll"})
        self.assertEqual(set(record["sources"]), {p.name for p in build.KERNELS.iterdir()
                                                  if p.suffix in (".cpp", ".h")})
        self.assertEqual(len(record["runtimes"]), 4)
        self.assertNotRegex(self.manifest.read_text(encoding="utf-8").replace("/Brepro", ""), r"[/\\]")
        self.assertEqual(set(self.dll.parent.iterdir()), {self.dll, self.manifest})

    def test_unicode_output_and_checkout_use_fixed_ascii_linker_target(self):
        source = self.root / "źródła z odstępem"
        shutil.copytree(build.KERNELS, source)
        dll = self.dll.with_name("żółty model.dll")
        with patch.object(build, "KERNELS", source):
            record = build.build(dll, self.runtime)
        args, kwargs = self.tool.call_args
        command = args[0]
        self.assertIn(f"-ffile-prefix-map={source}=.", command)
        self.assertEqual(command[-3], source / build.ENTRY)
        self.assertEqual(command[-2], "-o")
        tmp = kwargs["cwd"]
        self.assertTrue(str(tmp).isascii())
        self.assertEqual((kwargs["env"]["TMP"], kwargs["env"]["TEMP"]), (tmp, tmp))
        self.assertEqual(command[-1], Path(tmp) / "smol.dll")
        self.assertFalse(Path(tmp).exists())
        self.assertEqual(set(record["library"]), {dll.name})
        self.assertEqual(dll.read_bytes(), b"synthetic build")
        self.assertFalse(build.validate(dll, self.runtime, unverified=True))

    def test_no_ascii_directory_refuses_before_compiling(self):
        with patch.object(build, "gettempdir", return_value=str(self.root)):
            with self.assertRaisesRegex(ValueError, "ASCII.*TMP.*TEMP"):
                build.build(self.dll, self.runtime)
        self.assertEqual(self.tool.call_count, 1)
        self.assertEqual(self.tool.call_args.args[0][1], "--version")
        self.assertEqual(list(self.dll.parent.iterdir()), [])

    def test_missing_temporary_directory_has_actionable_diagnostic(self):
        with patch.object(build, "gettempdir", side_effect=FileNotFoundError):
            with self.assertRaisesRegex(ValueError, "ASCII.*--dll"):
                build.build(self.dll, self.runtime)
        self.assertFalse(self.dll.exists())
        self.assertFalse(self.manifest.exists())

    def test_unknown_self_consistent_build_needs_explicit_override(self):
        build.build(self.dll, self.runtime)
        with self.assertRaisesRegex(ValueError, "--unverified-build"):
            build.validate(self.dll, self.runtime)
        self.assertFalse(build.validate(self.dll, self.runtime, unverified=True))
        with patch.object(build, "VERIFIED_DLL", sha256(self.dll.read_bytes()).hexdigest()):
            self.assertTrue(build.validate(self.dll, self.runtime))

    def test_override_does_not_skip_checks(self):
        build.build(self.dll, self.runtime)
        for file in (self.dll, self.manifest, *(self.runtime / n for n in build.RUNTIMES)):
            with self.subTest(file=file.name):
                saved = file.read_bytes()
                file.write_bytes(saved[:-1] + b"!")
                with self.assertRaises(ValueError):
                    build.validate(self.dll, self.runtime, unverified=True)
                file.unlink()
                with self.assertRaises(OSError):
                    build.validate(self.dll, self.runtime, unverified=True)
                file.write_bytes(saved)
        record = json.loads(self.manifest.read_bytes())
        record["sources"][build.ENTRY] = "0"*64
        self.manifest.write_text(json.dumps(record), encoding="utf-8")
        with self.assertRaises(ValueError):
            build.validate(self.dll, self.runtime, unverified=True)

    def test_v1_library_rejected_even_with_new_manifest_and_override(self):
        record = build.build(self.dll, self.runtime)
        digest = record["library"][self.dll.name]
        self.assertEqual(record["schema"], "smol-sycl-build-v2")
        with patch.object(build, "_DENSE_DLL", digest):
            with self.assertRaisesRegex(ValueError, "build and prepare.*new directory"):
                build.validate(self.dll, self.runtime, unverified=True)
        record["schema"] = "smol-sycl-build-v1"
        self.manifest.write_text(json.dumps(record), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "build and prepare.*new directory"):
            build.validate(self.dll, self.runtime, unverified=True)

    def test_no_overwrite_of_either_file(self):
        self.dll.parent.mkdir()
        for file in (self.dll, self.manifest):
            file.write_bytes(b"existing")
            with self.assertRaises(FileExistsError):
                build.build(self.dll, self.runtime)
            self.assertEqual(file.read_bytes(), b"existing")
            self.tool.assert_not_called()
            file.unlink()

    def test_compiler_and_target_checks(self):
        for banner in (b"DPC++ compiler 7.2.11 build\nTarget: x86_64-pc-windows-msvc\n",
                       b"DPC++ compiler 7.2.1 build\nTarget: aarch64-pc-windows-msvc\n"):
            self.tool.side_effect = [subprocess.CompletedProcess([], 0, banner)]
            with self.assertRaisesRegex(ValueError, "7.2.1"):
                build.build(self.dll, self.runtime)
        (self.runtime / "clang++.exe").unlink()
        with self.assertRaisesRegex(ValueError, "runtime-dir"):
            build.build(self.dll, self.runtime)
        self.assertFalse(self.dll.exists())

    def test_interrupted_build_has_no_published_files(self):
        version = self.compile(["clang", "--version"])
        self.tool.side_effect = [version, KeyboardInterrupt]
        with self.assertRaises(KeyboardInterrupt):
            build.build(self.dll, self.runtime)
        self.assertEqual(list(self.dll.parent.iterdir()), [])
