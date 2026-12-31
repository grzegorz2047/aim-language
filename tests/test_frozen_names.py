"""Zamrożone próby i oznaczenia lekcji: po cofnięciu nowych nazw kod jest ten sam co w AIM 25.0.1."""
from hashlib import sha256
from pathlib import Path
import unittest

from aim_lang.learn.project import GUARD, RULES

ROOT = Path(__file__).resolve().parents[1]
# Plik: skrót z dnia próby i wiersze, w których zmieniły się nazwy (obecny, dawny).
FROZEN = {
    "aim_lang/learn/reader.py": ("0d334ccf3fb3bd1327cd9347b0f9760eea029afa6087c7eaaa5fba4245b71bf8", [
        ('from aim_lang.records.extensions import compile_pair',
         'from aim_extensions import compile_pair'),
        ('from .generations_model import models, execute',
         'from aim_generations_model import models, execute'),
        ('from .notes import skeleton',
         'from aim_notes15 import skeleton'),
    ]),
    "aim_lang/learn/guard.py": ("af071e13678fe8c258a8b86d99f524f403dcb53a6499d2bce3ded4ee35f9e6a9", [
        ('from .reader import Policy as ObservedPolicy, fold',
         'from aim_reader17 import Policy as ObservedPolicy, fold'),
    ]),
    "aim_lang/learn/notes.py": ("195c2a25e1b8fe8fd10b38dd1dae9a6c487baac9a9ebfdf4b8104ac50f5ce7db", []),
    "demos/uczenie17/reader.py": ("25c994ad993855f9a939815451518dfa7cacb6a4fc14a6592bcd1653aa6d23e3", [
        ('from aim_lang.records.extensions import compile_pair',
         'from aim_extensions import compile_pair'),
        ('from aim_lang.learn.generations_model import models, execute',
         'from aim_generations_model import models, execute'),
        ('from aim_lang.learn.notes import skeleton',
         'from aim_notes15 import skeleton'),
    ]),
    "demos/uczenie17/ocena.py": ("5b1e646c89ccbb20db5d4cfbd004cf49a6a0d931eeaafbb273f963f6be92a313", [
        ('from aim_lang.learn.notes import Observer, skeleton',
         'from aim_notes15 import Observer, skeleton'),
    ]),
    "demos/lekcje/ocena.py": ("e86f8091df60b1abf7dcfe1f407475174dddc4619e768c31fd00857817d996f1", [
        ('from aim_lang.learn.notes import Observer, skeleton',
         'from aim_notes15 import Observer, skeleton'),
        ('    "notes.py": "195c2a25e1b8fe8fd10b38dd1dae9a6c487baac9a9ebfdf4b8104ac50f5ce7db",',
         '    "aim_notes15.py": "195c2a25e1b8fe8fd10b38dd1dae9a6c487baac9a9ebfdf4b8104ac50f5ce7db",'),
        ('    frozen(ROOT/"aim_lang/learn/notes.py")',
         '    frozen(ROOT/"aim_notes15.py")'),
    ]),
    "demos/naglowki18/naglowki.py": ("b1d0f0759849914ab6d0ba7b5457f1cf834804145c04fa4ce2b6e64f99149163", [
        ('from aim_lang.learn.project import Project',
         'from aim_learn17 import Project'),
        ('from aim_lang.learn.reader import canonical, span',
         'from aim_reader17 import canonical, span'),
    ]),
    "demos/role20/role.py": ("83e26a3ccbcdf052b2c6ad697f54f10b127eb73396e4c1103b11f0f437b645ab", [
        ('from aim_lang.assistant.semantic import SemanticStudent, normalize',
         'from aim_semantic20 import SemanticStudent, normalize'),
        ('        for path in [Path(__file__), ROOT/"aim_lang/assistant/semantic.py", ROOT/"demos/semantyka20/odbior_proba.py"]:',
         '        for path in [Path(__file__), ROOT/"aim_semantic20.py", ROOT/"demos/semantyka20/odbior_proba.py"]:'),
    ]),
    "demos/semantyka20/odbior_proba.py": ("9673a8e74a775cca58b7af65e813b3b3edc83fa3a5ffce6378e214f70e7053d6", [
        ('from aim_lang.assistant.semantic import SemanticStudent',
         'from aim_semantic20 import SemanticStudent'),
        ('        for file in (__file__, sys.modules["aim_lang.assistant.semantic"].__file__):',
         '        for file in (__file__, sys.modules["aim_semantic20"].__file__):'),
    ]),
    "demos/lab17/build_windows.py": ("973855f106a9a9fca5bf072f133708f0556a38341ba170007ad31d4d1bc62ccb", [
        ('from aim_lang.records.source import compile_record',
         'from aim_records import compile_record'),
        ('from aim_lang.tools.wasm import compile_plan',
         'from aim_wasm import compile_plan'),
        ('from aim_lang.frames.program import FrameProgram',
         'from frame_io import FrameProgram'),
    ]),
    "aim_lang/assistant/semantic.py": ("d4df3603434ba38e395076f13618ef12c5bcf10e27844618a974a1d83744ad37", [
        ('from aim_lang.core.contracts import Contract',
         'from contracts import Contract'),
        ('from aim_lang.frames.ir import logits',
         'from frame_ir import logits'),
        ('from aim_lang.core.models import export_classifier, load_classifier',
         'from models import export_classifier, load_classifier'),
    ]),
    "demos/uczenie17/freeze.json": ("85eb45fb83b15898b3c2df4de0bc6999a2d454585d6b9d8c0c8cb95d5985ebea", [
        ('  "demos/uczenie17/reader.py": "b6eb8b44594ec638f6a692578141ad82c221ed393993fcd0347dfcd7c262b4c7",',
         '  "demos/uczenie17/reader.py": "25c994ad993855f9a939815451518dfa7cacb6a4fc14a6592bcd1653aa6d23e3",'),
        ('  "demos/uczenie17/ocena.py": "5609d021edd03e516c40d1870d535093e8b23cbe6f050b19fee0705aab1ab49c",',
         '  "demos/uczenie17/ocena.py": "5b1e646c89ccbb20db5d4cfbd004cf49a6a0d931eeaafbb273f963f6be92a313",'),
        ('  "aim_lang/learn/notes.py": "195c2a25e1b8fe8fd10b38dd1dae9a6c487baac9a9ebfdf4b8104ac50f5ce7db",',
         '  "aim_notes15.py": "195c2a25e1b8fe8fd10b38dd1dae9a6c487baac9a9ebfdf4b8104ac50f5ce7db",'),
        ('  "demos/lekcje/ocena.py": "abb9e950c854a6ec0584bb16e76ef4cc1d0c32be538840f784d716d86237d96b",',
         '  "demos/lekcje/ocena.py": "e86f8091df60b1abf7dcfe1f407475174dddc4619e768c31fd00857817d996f1",'),
    ]),
}


def original(name):
    """Treść pliku z dawnymi nazwami modułów."""
    text = (ROOT / name).read_text("utf8")
    for now, before in FROZEN[name][1]:
        if text.count(now) != 1:
            raise AssertionError(f"{name}: {now}")
        text = text.replace(now, before)
    return text.encode()


class FrozenNames(unittest.TestCase):
    def test_only_names_changed(self):
        for name, (digest, _) in FROZEN.items():
            with self.subTest(file=name):
                self.assertEqual(sha256(original(name)).hexdigest(), digest)

    def test_saved_lessons_keep_their_rules(self):
        # Inne oznaczenie zażądałoby migracji każdego projektu z lekcjami. Zmiana zasad czytania wymaga nowego.
        self.assertEqual(RULES, FROZEN["aim_lang/learn/reader.py"][0])
        self.assertEqual(GUARD, FROZEN["aim_lang/learn/guard.py"][0])


if __name__ == "__main__":
    unittest.main()
