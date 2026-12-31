"""Własne funkcje tekstowe w programach sekwencyjnych, także po eksporcie."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from aim_lang.core.compiler import CompileError, Program, compile_source
from aim_lang.core.program_tests import _sequential
from aim_lang.core.streaming import Stream
from tests.test_streaming import session


LIB = 'import "std:text"\n'
ECHO = """
fn echo(s: text) -> u16 {
    let n: u16 = 0
    for b in s {
        print b
        n = wrap(n + 1)
    }
    return n
}
"""
CHOOSE = """
fn wybierz(s: text, t: text, opcja: u8) -> text {
    if opcja == 0 { return s }
    if opcja == 1 { return t }
    return digits_only(s)
}
"""


class TextFunctionTests(unittest.TestCase):
    def both(self, source, samples):
        _, safe, onnx = _sequential(Program(source))
        for data, expected in samples:
            for run in (safe, onnx):
                with self.subTest(data=data, runtime=run.__name__):
                    self.assertEqual(run(data.encode()), expected.encode())

    def test_literal_and_stream_agree_through_branch_filter_and_loop(self):
        import json
        for raw in ("", "A", "Ę\tX \n 0", "🙂\0 \v 1", "a\u00a0 b", "Ł" * 128):
            name = json.dumps(raw, ensure_ascii=False)
            source = LIB + CHOOSE + ECHO + f"""
                print echo(normalize_spaces(wybierz({name}, "-", 0)))
                print "|"
                print echo(normalize_spaces(wybierz(input, "-", 0)))
            """
            normalized = b" ".join(raw.encode().split())
            part = normalized.decode() + str(len(normalized))
            self.both(source, [(raw, part + "|" + part)])

    def test_for_checks_u8_even_when_unused_or_given_a_literal(self):
        src = "fn f(s:text)->u8 { let n:u8 = 0 for b in s { n = b + 100 } return n }"
        for suffix in ("", 'print f("")', 'print f("A")', 'print f("AB")', 'print f(input)'):
            with self.subTest(suffix=suffix), self.assertRaisesRegex(CompileError, "100…355"):
                compile_source(src + suffix)

    def test_loop_variable_is_not_in_scope_in_the_source_expression(self):
        src = 'fn znak(x:u8)->text { if x == 65 {return "X"} return "Y" } '
        loop = 'for b in znak(b) {print b}'
        for code in (loop, 'fn f() {' + loop + '}', 'fn f() {' + loop + '} f()',
                     'for b in remove_spaces(znak(b)) {print b}',
                     'for b in "A" {print b} ' + loop, loop + 'print input'):
            with self.subTest(code=code), self.assertRaisesRegex(CompileError, "Nieznana zmienna 'b'"):
                compile_source(LIB + src + code)
        self.both(src + 'for b in znak(65) {print b} print input',
                  [("", "X"), ("A0", "XA0"), ("B0", "XB0")])

    def test_literal_loop_handles_256_bytes_and_resets_its_index(self):
        data = "Łać!" * 42 + "abcd"
        self.assertEqual(len(data.encode()), 256)
        self.both(ECHO + f'let i:u8=0 while i < 2 limit 2 {{ print echo("{data}") i=wrap(i+1) }}',
                  [("", (data + "256") * 2)])
        with self.assertRaisesRegex(CompileError, "256 bajtów.*257.*input"):
            compile_source(ECHO + f'print echo("{data}!")')
        self.both(ECHO + 'print echo(input)', [(data + "!", data + "!257")])

    def test_return_is_lazy_and_can_be_composed(self):
        src = LIB + """
            fn numer(kopia: text) -> text {
                let wiersz: text = normalize_spaces(kopia)
                return remove_spaces(wiersz)
            }
            fn oczysc(dane: text) -> text { return numer(dane) }
            let wynik: text = oczysc(input)
            print "[" print(wynik) print "]"
        """
        self.both(src, [("  Za\tżółć 🚲\n  ", "[Zażółć🚲]"), ("", "[]")])
        self.both(src.split('print "["')[0] + "print(input)", [(" A B ", " A B ")])

    def test_return_choice_is_fixed_at_call_time(self):
        for option, expected in [(0, "A02"), (1, "domyślny"), (2, "02")]:
            source = LIB + CHOOSE + f"""
                let x: u8 = {option}
                let wynik = wybierz(input, "domyślny", x)
                x = 1
                print remove_spaces(wynik)
            """
            self.both(source, [("A 02", expected)])

    def test_nested_choice_in_while_resets_selectors(self):
        source = LIB + CHOOSE + """
            fn opis(x: u8, dlugi: bool) -> text {
                if dlugi { return wybierz("AB", "CD", x) }
                else { return "!" }
            }
            let n: u8 = 0
            while n < 3 limit 3 {
                print opis(n, n < 2)
                n = wrap(n + 1)
            }
        """
        self.both(source, [("", "ABCD!")])

    def test_text_parameter_in_procedure_and_reusable_literal(self):
        source = LIB + """
            fn pokaz(x: text) { print "[" print x print "]" }
            fn pusty() -> text { return "" }
            let t = remove_spaces(" Ł 1 ")
            pokaz(t) pokaz(pusty()) pokaz(input) pokaz(t)
        """
        self.both(source, [("A\nB", "[Ł1][][A\nB][Ł1]")])

    def test_text_param_in_numeric_function_runs_once(self):
        self.both(ECHO + 'let n = echo(input) print "|" print n print n',
                  [("A1", "A1|22"), ("Łódź", "Łódź|77"), ("", "|00"), ("\0", "\0|11")])

    def test_iteration_after_normalization_includes_inserted_space(self):
        source = LIB + ECHO + 'let ile = echo(normalize_spaces(input)) print "|" print ile'
        self.both(source, [(" A  B ", "A B|3"), ("Ł\tX\n", "Ł X|4"), ("", "|0")])
        self.both(source.replace("input", r'" A\t B "'), [("", "A B|3")])

    def test_find_byte_in_literal_and_filtered_input_with_early_return(self):
        source = LIB + """
            fn ma_x(s: text) -> bool {
                for b in s { if b == "X" { return true } }
                return false
            }
            if ma_x("") { print "!" }
            if ma_x("aX") { print "x" }
            if ma_x(remove_spaces(input)) { print "T" } else { print "F" }
        """
        self.both(source, [("Xabc", "xT"), ("abc X", "xT"), ("x", "xF"), ("", "xF")])

    def test_local_imports_contextual_names_and_shadowing(self):
        with TemporaryDirectory() as folder:
            Path(folder, "m.aim").write_text(
                'fn kopiuj(text: text) -> text { return text }', encoding="utf-8"
            )
            program = Program('import "m.aim" let text = "ok" print kopiuj(text) print kopiuj(input)', folder)
            _, safe, onnx = _sequential(program)
            for run in (safe, onnx):
                self.assertEqual(run(b"X"), b"okX")

    def test_both_streaming_formats_split_inside_unicode_and_whitespace(self):
        source = LIB + CHOOSE + 'print normalize_spaces(wybierz(input,"?",0))'
        data = "Ł  \tódź\n 🚲 ".encode()
        for optimized in (False, True):
            w = compile_source(source, optimize=optimized)
            for stream in (Stream(w), Stream(session(w))):
                for i in range(len(data) + 1):
                    stream.reset()
                    output = stream.feed(data[:i]) + stream.feed(data[i:]) + stream.feed(final=True)
                    self.assertEqual(output, "Ł ódź 🚲".encode())

    def test_hidden_effects_fail_even_in_unused_functions_and_arguments(self):
        for source, problem in (
            ('fn f(s:text)->text { print s return s }', "print"),
            ('fn g() { print "x" } fn f(s:text)->text { g() return s }', "print"),
            ('fn f()->text { return input }', "input"),
            ('fn f(s:text)->text { for b in s {} return s }', "pętli"),
            ('fn g()->u8 {print "x" return 1} print wybierz(input,"y",g())', "print"),
            ('fn f(s:text)->text { if true {return s} }', "return"),
            ('fn f(s:text)->text {return f(s)}', "Rekurencja"),
            ('fn f(s:text)->text {return 1}', "tekstu"),
            ('fn f(s:text)->text {return s} print f(true)', "tekstu"),
            ('fn f(s:text)->text {return s} print f()', "Brak argumentu"),
            ('fn f(s:text)->text {return s} f("A")', "wyniku tekstowego"),
            ('fn f(s:text)->text {s = "X" return s}', "niezmienny"),
            ('fn f(s:text)->text {let s = "X" return s}', "Zajęta nazwa"),
            ('fn f(s:text)->text {return unknown}', "tekstu"),
            ('for b in "" {print literowka}', "literowka"),
            ('print echo(input) print input', "ponownie"),
            ('fn f(s:text){print s print s} f(input)', "ponownie"),
            ('while echo(input) > 0 limit 1 {}', "bezpośrednio"),
        ):
            with self.subTest(source=source), self.assertRaisesRegex(CompileError, problem):
                compile_source(LIB + ECHO + CHOOSE + source)
