"""AIM 20.3. Test the same paths in the CLI and the script packed into HTML."""
from copy import deepcopy
import json
import shutil
import subprocess
import unittest

from aim_lang.assistant.dialog import turn
from aim_lang.assistant.dialog_js import JS


TODAY = "2027-01-11"
PLAN = {
    "name": "Zwroty", "scope": "filia",
    "fields": {"filia": ["rynek", "park"], "rzecz": ["ksiazka", "gra"],
               "pora": ["w_godzinach", "po_zamknieciu"], "kanal_zwrotu": ["wrzutnia", "pracownik"]},
    "goals": {
        "kanal": {"label": "Sposób zwrotu", "needs": ["filia", "rzecz"]},
        "gdzie": {"label": "Gdzie oddać", "needs": ["filia", "rzecz", "pora"]},
    },
}
LEX = {
    "forms": {"rzecz": {"ksiazka": ["książka"], "gra": ["grę", "gry"]},
              "pora": {"w_godzinach": ["w godzinach pracy"], "po_zamknieciu": ["po zamknięciu"]}},
    "candidates": {"rzecz": {"ksiazka": ["książkę"]}},
    "goals": {"gdzie": ["gdzie zwrócić"], "kanal": ["jak oddać"]},
    "guards": ["nie pytam o termin", "pomiń mnie"],
    "unknown_goals": ["czy mogę przedłużyć"],
    "volatile": ["osoba"],
}
START = "Gdzie oddać grę po zamknięciu?"
FULL = START + " Rynek."


def conversation(lines, *, plan=PLAN, lex=LEX, today=TODAY):
    results, state = [], {}
    for line in lines:
        if isinstance(line, tuple):
            line, today = line
        before = deepcopy((plan, lex, state))
        result = turn(plan, lex, state, line, today)
        if before != (plan, lex, state):
            raise AssertionError("turn zmodyfikował argumenty")
        results.append(result)
        state = result["state"]
    return results


class DialogTests(unittest.TestCase):
    def test_candidate_removes_old_item_until_explicit_choice(self):
        start, answered, proposed, chosen = conversation(
            [START, "Rynek.", "A KSIĄŻKĘ?", "/pole rzecz ksiazka"])
        self.assertEqual((start["decision"], start["missing_field"], start["options"]),
                         ("CLARIFY", "filia", ["rynek", "park"]))
        self.assertEqual(answered["decision"], "READY")
        self.assertEqual(answered["inherited"], ["pora", "rzecz"])
        self.assertEqual(proposed["reason"], "CONFIRM_FORM")
        self.assertEqual(proposed["candidate"], {"field": "rzecz", "value": "ksiazka", "form": "książkę"})
        self.assertEqual(proposed["state"]["fields"], {"filia": "rynek", "pora": "po_zamknieciu"})
        self.assertEqual(chosen["decision"], "READY")
        self.assertEqual(chosen["state"]["fields"]["rzecz"], "ksiazka")
        self.assertEqual(chosen["inherited"], ["filia", "pora"])
        self.assertIsNone(chosen["candidate"])

    def test_approval_is_local_and_reversible(self):
        approved = deepcopy(LEX)
        approved["forms"]["rzecz"]["ksiazka"].append("książkę")
        lines = [FULL, "A książkę?"]
        self.assertEqual(conversation(lines, lex=approved)[-1]["decision"], "READY")
        self.assertEqual(conversation(lines)[-1]["reason"], "CONFIRM_FORM")
        approved["forms"]["rzecz"]["gra"].append("książkę")
        collision = conversation(lines, lex=approved)[-1]
        self.assertEqual(collision["reason"], "AMBIGUOUS_FIELD")
        self.assertIsNone(collision["candidate"])
        self.assertNotIn("rzecz", collision["state"]["fields"])

    def test_complete_followups_and_date_choice(self):
        first, second, third, fourth, fifth, sixth = conversation(
            [FULL, "A w filii Park 15 stycznia?", "A jutro?", "A w godzinach pracy?",
             "2027-01-16", "A dziś?"])
        self.assertEqual(first["decision"], "READY")
        self.assertEqual(second["state"]["day"], "2027-01-15")
        self.assertEqual(second["state"]["fields"]["filia"], "park")
        self.assertEqual(second["inherited"], ["pora", "rzecz"])
        self.assertEqual(third["options"], ["2027-01-12", "2027-01-16"])
        self.assertEqual(fourth["decision"], "CLARIFY")
        self.assertEqual(fourth["missing_field"], "day")
        self.assertEqual(fifth["state"]["day"], "2027-01-16")
        self.assertEqual(fifth["state"]["fields"]["pora"], "w_godzinach")
        self.assertEqual(fifth["decision"], "READY")
        self.assertEqual(sixth["state"]["day"], TODAY)

    def test_known_other_action_is_never_an_alias_for_previous_goal(self):
        approved = deepcopy(LEX)
        approved["forms"]["rzecz"]["ksiazka"].append("książkę")
        _, different, followup = conversation([FULL, "Czy mogę przedłużyć książkę?", "A jutro?"], lex=approved)
        self.assertEqual(different["reason"], "MISSING_GOAL")
        self.assertIsNone(different["state"]["goal"])
        self.assertEqual(different["state"]["fields"]["rzecz"], "ksiazka")
        self.assertEqual(followup["decision"], "CLARIFY")

    def test_date_change_invalidates_incomplete_confirmation(self):
        _, proposal, new_day, choice = conversation([FULL, "A książkę?", "A jutro?", "/pole rzecz ksiazka"])
        self.assertEqual(proposal["reason"], "CONFIRM_FORM")
        self.assertEqual(new_day["missing_field"], "rzecz")
        self.assertIsNone(new_day["candidate"])
        self.assertEqual(choice["state"]["day"], "2027-01-12")
        self.assertEqual(choice["decision"], "READY")

    def test_malformed_dates_and_overflow_never_return_ready(self):
        for text in ["/dzien 2027-02-29", "A 31 kwietnia?", "A 0000-01-01?", "A 2027-13-01?"]:
            with self.subTest(text=text):
                result = conversation([FULL, text])[-1]
                self.assertEqual((result["decision"], result["reason"]), ("ASK", "INVALID_DAY"))
        self.assertEqual(conversation([FULL, "A jutro?"], today="9999-12-31")[-1]["decision"], "ASK")
        leap = conversation([FULL, "A 29 lutego 2028?"])[-1]
        self.assertEqual(leap["state"]["day"], "2028-02-29")

    def test_past_month_and_deadline_have_different_meanings(self):
        _, ambiguous, chosen = conversation([FULL, "A 5 stycznia?", "5 stycznia 2027"], today="2026-12-28")
        self.assertEqual(ambiguous["reason"], "AMBIGUOUS_DAY")
        self.assertEqual(ambiguous["options"], ["2026-01-05", "2027-01-05"])
        self.assertEqual(chosen["state"]["day"], "2027-01-05")
        self.assertEqual(chosen["decision"], "READY")
        deadline = conversation([FULL, "A do 20 stycznia?"])[-1]
        self.assertEqual((deadline["decision"], deadline["reason"]), ("ASK", "UNKNOWN"))

    def test_leap_day_requires_a_year_except_today(self):
        for today in ["2027-01-11", "2028-01-11", "2028-03-01"]:
            result = conversation([FULL, "A 29 lutego?"], today=today)[-1]
            self.assertEqual((result["decision"], result["reason"]), ("ASK", "YEAR_REQUIRED"))
        same = conversation([FULL, "A 29 lutego?"], today="2028-02-29")[-1]
        self.assertEqual(same["decision"], "READY")
        self.assertEqual(same["state"]["day"], "2028-02-29")
        self.assertEqual(conversation([FULL, "A 29 lutego 2027?"])[-1]["reason"], "INVALID_DAY")
        self.assertEqual(conversation([FULL, "A 29 lutego 2028?"])[-1]["decision"], "READY")

    def test_midnight_updates_only_the_default_day(self):
        first = conversation([FULL])[0]["state"]
        second = turn(PLAN, LEX, first, "Park", "2027-01-12")
        self.assertEqual(second["state"]["day"], "2027-01-12")
        explicit = conversation([FULL, "/dzien 2027-01-11"])[-1]["state"]
        for state in (explicit, {k: v for k, v in explicit.items() if k != "day_explicit"}):
            self.assertEqual(turn(PLAN, LEX, state, "Park", "2027-01-12")["state"]["day"], TODAY)

    def test_only_approved_value_may_start_with_bez(self):
        approved = deepcopy(LEX)
        approved["forms"]["rzecz"]["gra"].extend(["bez zniżki", "bez brata", "nie teraz"])
        approved["candidates"]["rzecz"]["ksiazka"].append("bez karty")
        approved["goals"]["gdzie"].append("bez biletu")
        valid = conversation([FULL, "A bez zniżki?"], lex=approved)[-1]
        self.assertEqual(valid["decision"], "READY")
        self.assertEqual(valid["state"]["fields"]["rzecz"], "gra")
        for text in ["bez brata", "bez karty", "bez biletu", "bez", "bez, nie", "nie teraz",
                     "nie bez zniżki", "bez zniżki bez gry", "bez zniżki dla brata"]:
            with self.subTest(text=text):
                self.assertEqual(conversation([FULL, text], lex=approved)[-1]["decision"], "ASK")

    def test_bez_inside_approved_phrase_cannot_authorize_a_partial_match(self):
        approved = deepcopy(LEX)
        approved["forms"]["rzecz"]["ksiazka"].append("zwrot bez karty")
        approved["goals"]["gdzie"].append("zwrot bez opłaty")
        approved["candidates"]["rzecz"]["gra"] = ["zwrot bez pudełka"]
        complete = conversation([FULL, "A zwrot bez karty?"], lex=approved)[-1]
        self.assertEqual(complete["decision"], "READY")
        self.assertEqual(complete["state"]["fields"]["rzecz"], "ksiazka")
        for text in ["bez karty", "zwrot bez", "zwrot bez opłaty", "zwrot bez pudełka",
                     "nie zwrot bez karty", "zwrot bez karty bez gry", "zwrot bez karty dla brata"]:
            with self.subTest(text=text):
                refused = conversation([FULL, text], lex=approved)[-1]
                self.assertEqual(refused["decision"], "ASK")
                self.assertEqual(refused["state"]["fields"], {})

    def test_negation_unknown_text_and_other_people_discard_context(self):
        for text, reason in [
            ("A dla brata?", "PERSON_CHANGE"), ("A dla siostry?", "PERSON_CHANGE"),
            ("A w filii gra?", "UNKNOWN"), ("A rzecz Park?", "UNKNOWN"),
            ("Nie, pytam o termin.", "NEGATION"), ("A NIE grę!", "NEGATION"),
            ("Gdzie oddać grę? Pomiń, mnie.", "GUARD"), ("A w Parku z psem?", "UNKNOWN"),
            ("Rynek i", "UNKNOWN"), ("A rynekXYZ?", "UNKNOWN"),
        ]:
            with self.subTest(text=text):
                _, result, friday, tomorrow, short = conversation([FULL, text, "A w piątek?", "A jutro?", "Park"])
                self.assertEqual((result["decision"], result["reason"]), ("ASK", reason))
                self.assertEqual(result["state"], {"goal": None, "fields": {}, "day": TODAY, "day_explicit": False})
                self.assertEqual(result["inherited"], [])
                for step in (friday, tomorrow, short):
                    self.assertNotEqual(step["decision"], "READY")
                    self.assertNotIn("rzecz", step["state"]["fields"])
                direct = conversation([FULL, text, "A jutro?"])[-1]
                self.assertEqual(direct["missing_field"], "goal")

    def test_two_goals_two_values_and_reset(self):
        _, both, goal, items, item, reset = conversation(
            [FULL, "Jak oddać i gdzie zwrócić?", "/cel kanal", "A książka lub gra?", "Gra.", "/nowy"])
        self.assertEqual((both["reason"], both["missing_field"]), ("MULTIPLE_GOALS", "goal"))
        self.assertEqual(goal["state"]["goal"], "kanal")
        self.assertEqual((items["reason"], items["missing_field"]), ("AMBIGUOUS_FIELD", "rzecz"))
        self.assertNotIn("rzecz", items["state"]["fields"])
        self.assertEqual(item["decision"], "READY")
        self.assertEqual(reset["decision"], "RESET")
        self.assertEqual(reset["state"], {"goal": None, "fields": {}, "day": TODAY, "day_explicit": False})

    def test_output_type_is_not_a_user_input(self):
        lines = [FULL, "/pole kanal_zwrotu wrzutnia", "/pole __proto__ x", "/cel toString",
                 "/pole filia park extra", "/usun filia", "/pole filia park"]
        results = conversation(lines)
        for reply in results[1:5]:
            self.assertEqual(reply["reason"], "INVALID_COMMAND")
            self.assertEqual(reply["state"], results[0]["state"])
        self.assertEqual(results[-2]["missing_field"], "filia")
        self.assertEqual(results[-1]["decision"], "READY")

    def test_group_a_as_value_and_as_connective(self):
        plan = {"fields": {"grupa": ["A", "B"]}, "goals": {"sala": {"label": "Gdzie?", "needs": ["grupa"]}}}
        results = conversation(["Gdzie?", "B", "A grupa A?", "A jutro?"], plan=plan, lex={})
        self.assertEqual([x["state"]["fields"].get("grupa") for x in results], [None, "B", "A", "A"])
        self.assertEqual(results[-1]["inherited"], ["grupa"])

    def test_pasted_whitespace_and_invalid_field_prefix(self):
        expected = conversation([FULL])[0]
        for prefix in ("\ufeff", "\x1c", "\x1d", "\x1e", "\x1f", "\x85"):
            self.assertEqual(conversation([prefix + FULL.replace(" ", prefix)])[0], expected)
            self.assertEqual(conversation([prefix + "/nowy"])[0]["decision"], "RESET")
            self.assertEqual(conversation([FULL, "A dla" + prefix + "brata?"])[-1]["reason"], "PERSON_CHANGE")
        self.assertEqual(conversation(["W filii 31 kwietnia gdzie oddać?"])[0]["reason"], "UNKNOWN")

    @unittest.skipUnless(shutil.which("node"), "Porównanie z HTML wymaga Node.js")
    def test_browser_and_python_match_on_every_turn(self):
        cases = []
        for line in [
            "Rynek.", "A grupa A?", "A książkę?", "A dla brata?", "A jutro?", "Nie pytam o termin.",
            "Gdzie zwrócić w filii Park?", "A 15 stycznia?", "Gdzie oddać i jak oddać?", "A książka i gra?",
            "2027-02-29", "A 29 lutego 2028?", "Wczoraj.", "/cel kanal", "/dzien 2027-01-15", "/usun rzecz",
            "/pole rzecz gra", "/nowy", "/pole __proto__ foo", "/cel constructor", "A w filii Park?",
            "A Park i", "Pomiń mnie", "w godzinach pracy", "A dziś?", "KSIĄŻKĘ", "A Rynek i Park?", "",
            "A jutro i pojutrze?", "A po zamknie\u0328ciu?", "❎" * 1025,
        ]:
            cases.append([PLAN, LEX, [START, "Rynek", "15 stycznia", line, "A jutro?", "2027-01-16", "Książka."]])
        approved = deepcopy(LEX)
        approved["forms"]["rzecz"]["ksiazka"].append("książkę")
        cases.append([PLAN, approved, [FULL, "A książkę?", "Czy mogę przedłużyć książkę?", "A jutro?"]])
        collision = deepcopy(approved)
        collision["forms"]["rzecz"]["gra"].append("książkę")
        cases.append([PLAN, collision, [FULL, "A książkę?"]])
        person_plan = deepcopy(PLAN)
        person_plan["fields"]["osoba"] = ["ala", "ola"]
        person_plan["goals"]["gdzie"]["needs"].append("osoba")
        cases.append([person_plan, LEX, [FULL, "Ala", "Ola", "A jutro?", "/pole osoba ala", "/pole osoba ola"]])
        cases.append([PLAN, LEX, [FULL, ("Park", "2027-01-12"), "/dzien 2027-01-12",
                                  ("Rynek", "2027-01-13"), "A do 20 stycznia?"]])
        cases.append([PLAN, LEX, [(FULL, "2026-12-28"), "A 5 stycznia?", "5 stycznia 2027"]])
        approved = deepcopy(LEX)
        approved["forms"]["rzecz"]["gra"].extend(["bez zniżki", "bez brata"])
        cases.append([PLAN, approved, [FULL, "A bez zniżki?", "bez brata", "bez biletu"]])
        approved["forms"]["rzecz"]["ksiazka"].append("zwrot bez karty")
        cases.append([PLAN, approved, [FULL, "zwrot bez karty", "bez karty", "zwrot bez", "zwrot bez karty bez gry"]])
        cases.append([PLAN, LEX, [FULL, "A 29 lutego?", "29 lutego 2027", "29 lutego 2028",
                                  ("29 lutego", "2028-02-29"), ("29 lutego", "2028-03-01")]])
        cases.append([PLAN, LEX, ["\ufeff" + FULL, "A\x1cPark", "A\x85dla brata?", "\ufeff/nowy",
                                  "/pole\x85rzecz\x1fgra", "W filii 31 kwietnia gdzie oddać?"]])
        script = "'use strict';\n" + JS + "\nconst cases=" + json.dumps(cases) + ";\n" + """
        const result = cases.map(([plan,lex,lines]) => {
            let state = {}, today = "2027-01-11";
            return lines.map(line => {
                if (Array.isArray(line)) [line,today] = line;
                const out = dialogTurn(plan,lex,state,line,today);
                state = out.state;
                return out;
            });
        });
        process.stdout.write(JSON.stringify(result));
        """
        proc = subprocess.run(["node", "-"], input=script, capture_output=True, encoding="utf-8", timeout=15)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        actual = json.loads(proc.stdout)
        for (plan, lex, lines), result in zip(cases, actual, strict=True):
            with self.subTest(lines=lines):
                self.assertEqual(result, conversation(lines, plan=plan, lex=lex))
