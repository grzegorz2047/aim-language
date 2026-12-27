import unittest

from examples.use11.zegar import demo


class ClockDemo(unittest.TestCase):
    def check_run(self, action, engine="safetensors"):
        result = demo(action, engine)
        self.assertIn("08:15", result["12:00 UTC · Wyjazd?"])
        warning = result["10:00 UTC · Wyjazd?"]
        self.assertIn("Zegar", warning)
        self.assertNotIn("08:15", warning)
        self.assertIn("Gdańsk", result["/pamiec"])
        self.assertIn("2026-12-27 12:00:00 UTC", result["/pamiec"])
        self.assertIn("08:15" if action == "zostaw" else "O który wyjazd",
                      result["12:01 UTC · Wyjazd?"])
        self.assertIn("O który wyjazd", result["Po dobie · Wyjazd?"])
        return result

    def test_clock_restored_without_extending_expiration(self):
        for engine in ("onnx", "safetensors"):
            with self.subTest(engine=engine):
                self.check_run("zostaw", engine)

    def test_forget_while_clock_is_behind(self):
        self.assertIn("Usunięto wpis", self.check_run("zapomnij")["/zapomnij domyslny"])

    def test_withdraw_by_id(self):
        result = self.check_run("wycofaj")
        command = next(k for k in result if k.startswith("/wycofaj "))
        self.assertIn(command.split()[1], result["/pamiec"])
        self.assertIn("Usunięto wpis", result[command])

    def test_confirm_profile_deletion(self):
        result = self.check_run("usun")
        self.assertIn("/usun profil", result["/wyczysc"])
        self.assertIn("Usunięto profil", result["/usun profil"])
