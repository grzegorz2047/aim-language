import unittest

if __package__:
    from . import shadow as s
else:
    import shadow as s


class Shadow(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old, cls.new = s.forecasts()
        cls.regular = s.scenario(cls.old, cls.new, s.simulator)
        cls.exception = s.scenario(cls.old, cls.new, s.special)

    def test_domain_and_unasked_errors(self):
        for result, before, after in ((self.regular, 67, 41), (self.exception, 66, 42)):
            self.assertEqual(result["all"]["size"], 342)
            self.assertEqual(result["all"]["n0_errors"], before)
            self.assertEqual(result["all"]["n1_errors"], after)
            self.assertEqual(result["changed"]["size"], 26)
            self.assertEqual(result["unchanged"]["size"], 316)
            self.assertEqual(result["unchanged"]["n1_false_yes"], 41)
            self.assertEqual(result["unchanged"]["n0_errors"], 41)

    def test_zero_budget_retains_old_model_without_accessing_truth(self):
        for mode in (False, True):
            questions, result = s.observe(self.old, self.new, self.fail, budget=0, monotone=mode)
            self.assertEqual(questions, [])
            self.assertEqual(result, self.old)
            _, result = s.observe(self.old, self.new, lambda x: None, budget=26, monotone=mode)
            self.assertEqual(result, self.old)

    def test_only_disclosed_measurements_and_no_double_count(self):
        for mode, expected in ((False, 5), (True, 14)):
            queries = []

            def measure(x):
                queries.append(x)
                return s.simulator(x)

            log, result = s.observe(self.old, self.new, measure, budget=5, monotone=mode)
            self.assertEqual(len(set(queries)), 5)
            self.assertEqual(queries, [row["order"] for row in log])
            approved = [x for row in log for x in row["supported"]]
            self.assertEqual(len(approved), expected)
            self.assertEqual({x for x in s.ORDERS if result[x] != self.old[x]}, set(approved))

    def test_monotonicity_really_holds_only_for_first_process(self):
        self.assertTrue(all(s.simulator(x) <= s.simulator(y)
                            for x in s.ORDERS for y in s.ORDERS if s.dominates(y, x)))
        self.assertGreater(s.special((0, 4, 2)), s.special(s.EXCEPTION))

    def test_same_transcript_can_hide_regression(self):
        good = self.regular["strategies"]["monotone_26"]
        bad = self.exception["strategies"]["monotone_26"]
        self.assertEqual(good["log"], bad["log"])
        self.assertEqual(good["questions"], 17)
        self.assertEqual(good["repaired"], 26)
        self.assertEqual(bad["repaired"], 25)
        self.assertEqual(bad["regressions"], [s.EXCEPTION])
        self.assertEqual(bad["errors_unasked"], 42)
        direct = self.exception["strategies"]["direct_26"]
        self.assertEqual((direct["questions"], direct["retained"], direct["errors"]), (26, 1, 41))
        self.assertEqual(direct["regressions"], [])

    def test_five_measurements_and_deadline_tie(self):
        for case, direct, extrapolate in ((self.regular, 62, 53), (self.exception, 61, 54)):
            self.assertEqual(case["strategies"]["direct_5"]["errors"], direct)
            self.assertEqual(case["strategies"]["monotone_5"]["errors"], extrapolate)
        _, result = s.observe(self.old, self.new, lambda x: 15, budget=26, monotone=True)
        self.assertEqual(result, self.old)


if __name__ == "__main__":
    unittest.main()
