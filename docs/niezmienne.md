# AIM 2.7 • Zachowanie reguł i wag odniesienia

[Przykład policy.aim](../examples/adaptive/policy.aim) zawiera dwa początkowo identyczne klasyfikatory czujnika i regułę odrzucania pomiarów od 250 wzwyż. Klasa 1 oznacza ruch. Przykład symuluje potwierdzanie ruchu przez operatora przy każdym dopuszczonym pomiarze.

```powershell
.\aim.cmd verify examples/adaptive/policy.aim --bytes 100 100 251
```

Oczekiwany wynik po [instalacji](cli.md) jest następujący.

```text
001
011
INVALID
```

W każdym wierszu liczbowym pierwsza cyfra jest wynikiem odniesienia. Druga i trzecia pokazują wynik lokalnego modelu przed korektą i po niej. Reguła odrzuca pomiar 251 przed klasyfikacją i uczeniem.

## Wybór deklaracji

| Deklaracja | Korekty w trakcie działania | [Wymiana](wymiana.md) w kopii programu |
|---|---|---|
| `model` | Wyłączone | Wszystkie warstwy zgodnego klasyfikatora |
| `immutable model` | Wyłączone | Zablokowana |
| `adaptive model` | [learn](uczenie.md) zmienia ostatnią warstwę | Tylko ostatnia warstwa. Pozostałe wartości muszą się zgadzać bajt po bajcie. |

Zasady obowiązują również po imporcie z innego modułu i dla składników zespołu. Wagi można zainicjować przez `train` albo `from`. Trening początkowy odbywa się w trakcie kompilacji. Do wymiany oraz kontroli po nazwie potrzebny jest opis klas i cech.

## Jak odizolować funkcję

`immutable fn` pozwala oznaczyć funkcję, która przy tych samych argumentach nie powinna zależeć od uczonych lub wymienialnych sieci. Kompilator sprawdza również wywołania pośrednie. W takiej funkcji można użyć modelu `immutable` albo zespołu złożonego wyłącznie z takich modeli. Niedozwolone jest uczenie. Wywołujący nadal może przekazać wynik dowolnego klasyfikatora jako argument. W takim przypadku chroniona reguła działa na zmieniających się danych.

```aim
immutable fn valid(level: u8) -> bool { return level < 250 }
if valid(251) { print "OK" } else { print "INVALID" }
```
<!-- output: "INVALID" -->

## Jak sprawdzić kopię

```powershell
.\aim.cmd build examples/adaptive/policy.aim
.\aim.cmd audit examples/adaptive/policy.onnx examples/adaptive/policy.onnx --model reference --json
```

Dla sieci odniesienia `allowed_tensors` jest puste. [Audyt](audyt.md) odrzuci zmianę dowolnego tensora. Przy modelu adaptacyjnym zaakceptuje wyłącznie modyfikację parametrów ostatniej warstwy. Skontroluje też opis reguł zmiany wag.

Wszystkie macierze sterujące programem są stałe podczas uczenia. Pliki wag są otwarte i można je edytować zewnętrznymi narzędziami. Do porównania zachowaj zaufaną kopię pierwotnego programu. Ochrona w kompilatorze i narzędziach AIM nie potwierdza pochodzenia pliku, poprawności etykiet ani trafności decyzji.

[Testy niezmienności](../tests/test_immutable.py) uruchomisz przez `python -m unittest tests.test_immutable`.
