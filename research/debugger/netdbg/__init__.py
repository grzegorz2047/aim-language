"""Debugger sieci: krokowanie, podgląd, zmiany, ślad odpowiedzi i widok samych wag.

model      wagi, tokenizer i nazwy części (L3.H1, L10.N17 itd.)
runner     przejście przez sieć krok po kroku, z zapisem stanu i ze zmianami
paths      którędy zmiana głowic jednej warstwy dociera do głowicy dalszej warstwy
trail      rozkład odpowiedzi na części i ślad wstecz
static     widok samych wag: słowa, kopiowanie, partnerzy, powtórki
aimview    wybrana część jako kod AIM i porównanie z siecią
findings   import znalezisk z pliku findings.json
synthetic  mała sieć z ukrytą, znaną odpowiedzią oraz sieć losowa do kontroli
server     lokalna strona
"""
