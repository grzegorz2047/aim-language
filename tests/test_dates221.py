"""Calendar, field collisions and browser parity for Polish dates in AIM 22.1."""
from datetime import date, timedelta
import json
import shutil
import subprocess
import unittest

from aim_lang.assistant.dialog import turn
from aim_lang.assistant.dialog_js import JS
from aim_lang.assistant.facts import parse


PLAN = parse("""assistant Terminarz {
    scope grupa: [S, R]
    field sala: [7, 12, 15, 29, 31]
    field tydzien: [01, 02, 13]
    field rocznik: [26, 27, 2027]
    goal plan: text "Plan" = fact("termin", "kurs")
    goal kod: text "Kod" = fact("numer", sala, tydzien)
    goal rok: text "Rok" = fact("rok", rocznik)
}""")
LEX = {"forms": {"sala": {"12": ["12.1", "12/1"]}}}
TODAY = "2027-01-11"
MONTHS = "stycznia lutego marca kwietnia maja czerwca lipca sierpnia września października listopada grudnia".split()
MALFORMED = (
    "15.01", "15.01.", "15.01.27", "15/01/2027", "15/01", "15.01.2027.3",
    "15. 01. 2027", "15 . 01 . 2027", "31.02.2027", "29.02.2027", "00.01.2027",
    "15.13.2027", "15.00.2027", "15.01.0000", "31.04.2027", "15.01.2027r",
    "15.01.2027 r. r.", "15 stycznia r.", "15 stycznia 27 r.", "15 stycznia 27",
    "do 15.01.2027", "do 15 stycznia 2027 r.", "nie 15.01.2027", "１５.０１.２０２７",
    "١٥.٠١.٢٠٢٧", "15.01.2027-16.01.2027", "2027.01.15", "01.15.2027",
)


def conversation(lines):
    results, state = [], {}
    for line in lines:
        result = turn(PLAN, LEX, state, line, TODAY)
        results.append(result)
        state = result["state"]
    return results


def calendar_cases():
    current = date(2027, 1, 1)
    while current < date(2028, 3, 2):
        numeric = current.strftime("%d.%m.%Y")
        named = f"{current.day} {MONTHS[current.month-1]} {current.year}"
        for variant in (numeric, numeric + " r.?", named + " r.", named + " roku"):
            yield ["Plan S " + variant], current.isoformat()
        current += timedelta(days=1)


class DateTests(unittest.TestCase):
    def test_calendar_including_every_month_end_and_leap_day(self):
        for lines, iso in calendar_cases():
            result = conversation(lines)[0]
            self.assertEqual(result["decision"], "READY", lines)
            self.assertEqual(result["state"]["day"], iso, lines)
            self.assertEqual(result["state"]["fields"], {"grupa": "S"}, lines)

    def test_variants_are_equivalent_in_the_same_position(self):
        for pattern in ("Plan S {}", "{} Plan S", "Plan na {} S", "W dniu {} Plan S"):
            baseline = conversation([pattern.format("2027-01-15")])
            self.assertEqual(baseline[0]["decision"], "READY")
            for value in ("15.01.2027", "15.1.2027", "15 stycznia 2027 r.", "15.01.2027 R.", "15 stycznia 2027 roku"):
                self.assertEqual(conversation([pattern.format(value)]), baseline, (pattern, value))
        _, moved, tomorrow = conversation(["Plan S", "A w dniu 15.01.2027 r.?", "A jutro?"])
        self.assertEqual(moved["inherited"], ["grupa"])
        self.assertEqual(tomorrow["options"], ["2027-01-12", "2027-01-16"])

    def test_suffix_neither_fills_a_missing_group_nor_replaces_it(self):
        missing, selected, new_date, changed = conversation(
            ["Plan 15 stycznia 2027 r.", "S", "29.02.2028 r.?", "R."])
        self.assertEqual(missing["missing_field"], "grupa")
        self.assertEqual(selected["decision"], "READY")
        self.assertEqual(new_date["state"]["fields"], {"grupa": "S"})
        self.assertEqual(changed["state"]["fields"], {"grupa": "R"})
        self.assertEqual(changed["state"]["day"], "2028-02-29")

    def test_invalid_numeric_runs_never_inherit_or_supply_a_complete_answer(self):
        for malformed in MALFORMED:
            for prefix in ("Plan S", "Rok S 26", "Kod S 7 02"):
                with self.subTest(prefix=prefix, text=malformed):
                    refused = conversation([prefix, malformed])[-1]
                    self.assertNotEqual(refused["decision"], "READY")
                    self.assertNotEqual(refused["state"]["fields"].get("rocznik"), "27")

    def test_explicit_alias_and_separate_numbers_still_work(self):
        for pair in ("15, 01", "15 01"):
            result = conversation(["Kod S " + pair + " 12.02.2027 r."])[-1]
            self.assertEqual(result["decision"], "READY")
            self.assertEqual(result["state"]["fields"], {"grupa": "S", "sala": "15", "tydzien": "01"})
        for alias in ("12.1", "12/1"):
            result = conversation(["Kod S " + alias + " 02"])[-1]
            self.assertEqual(result["state"]["fields"]["sala"], "12")
            self.assertEqual(result["state"]["day"], TODAY)
            self.assertEqual(result["decision"], "READY")

    def test_two_different_days_require_an_explicit_choice(self):
        several, waiting, choice = conversation(
            ["Plan S 15.01.2027 r. i 16 stycznia 2027 r.", "R.", "16.01.2027"])
        self.assertEqual(several["reason"], "AMBIGUOUS_DAY")
        self.assertEqual(several["options"], ["2027-01-15", "2027-01-16"])
        self.assertEqual(waiting["decision"], "CLARIFY")
        self.assertEqual(choice["decision"], "READY")
        self.assertEqual(choice["state"]["day"], "2027-01-16")
        self.assertEqual(choice["state"]["fields"]["grupa"], "R")

    @unittest.skipUnless(shutil.which("node"), "Porównanie z HTML wymaga Node.js")
    def test_script_matches_every_turn(self):
        cases = [lines for lines, _ in calendar_cases()]
        cases.extend([["Rok S 26", text] for text in MALFORMED])
        cases.extend([["Plan S", "15.01.2027 r.", "A jutro?", "16.01.2027"],
                      ["Plan S 15.01.2027 i 16 stycznia 2027 r.", "R.", "16.01.2027"],
                      ["Kod S 12.1 01", "A 29.02.2028 r.?", "15 stycznia 27"],
                      ["Plan 15 stycznia 2027 r.", "S", "29.02.2028 r.?", "R."]])
        script = JS + "\nconst data=" + json.dumps([PLAN, LEX, TODAY, cases]) + """;\n
        const [plan,lex,today,scenarios] = data;
        const result = scenarios.map(lines => {
            let state = {};
            return lines.map(line => {
                const out = dialogTurn(plan,lex,state,line,today);
                state = out.state;
                return out;
            });
        });
        process.stdout.write(JSON.stringify(result));
        """
        proc = subprocess.run(["node", "-"], input=script, capture_output=True, encoding="utf-8", timeout=30)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        for lines, actual in zip(cases, json.loads(proc.stdout), strict=True):
            self.assertEqual(actual, conversation(lines), lines)
