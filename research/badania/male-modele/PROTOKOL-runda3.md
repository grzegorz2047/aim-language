# Protokół rundy 3 (zamrożony 2026-12-31)

Szczegółowe reguły są w `PLAN-runda3.md` w wersji 5 (SHA-256 niżej). Ten plik podaje wartości
i pliki, które od tej chwili się nie zmieniają. Po pobraniu grafów niczego tu nie poprawiam.

## Pytanie
Czy raport bloków (`convert --multi --blocks`) znajduje powtarzane części modelu na grafach,
których nie widział przy strojeniu?

## Narzędzie
- Gałąź lokalna `claude/multi-blocks-r3` w klonie `nazwy`, commit
  `1bf2cc378a80c1fb00f0caeb11acae51677c5928`.
- Paczka `etap3/bloki-multi-r3.bundle` zawiera f0d2fce..1bf2cc3 i wymaga f0d2fce.
- Bloby git:
  - `aim_lang/net/blocks.py` c886b20a1aff41bf3e0fd287bcfb0bf5dd07c54b
  - `aim_lang/net/multi.py` a865cc60b4400ef46a15e9daab284e275270e9e6
  - `aim_lang/net/cli.py` d4360b5fa93c085e1a127ca929af6317b6d2a0ac
  - `tests/test_net_blocks.py` d3655567e7392fab4478a1526307b70ad829f4ce
- Pełne testy AIM na tym commicie: 2993 testów, 12 części, wszystkie OK.
- Opcja 8.1(B): gdy `--multi` odrzuca graf, raport bloków liczony jest na samym grafie ONNX
  (`multi_error`, `code_written: false`, kod wyjścia 1). Liczy się jak każdy inny raport.

## Ocena i decyzja
- Próg precyzji: **3/20 = 0,15** (B = 0,117116 < 0,15 < T = 0,177527).
- Mnożnik warunku względnego: **k = 237830083/174332500 ≈ 1,364233**
  (0,9 × min r, min r = 1,515814 na qwen4).
- Przechodzi, gdy wszystkie warunki są spełnione:
  - łącznie ≥ 80% rodzajów;
  - każdy graf do oceny ≥ 60%;
  - precyzja raportu ≥ 0,15 na każdym grafie;
  - precyzja ≥ k × precyzja okien na każdym grafie;
  - narzędzie zgłasza propozycje.
- Nierozstrzygnięty, gdy:
  - do oceny są mniej niż 4 grafy; albo
  - do oceny są mniej niż 3 grafy „nowa”; albo
  - nie da się policzyć odniesienia.
- Porównania na ułamkach, bez zaokrągleń.
- Strojenie (11 grafów): narzędzie 54/58, okna 45/58. Okna nie spełniają warunków bezwzględnych.
  Tabela jest w `etap3/strojenie-kalibracja-v5.json`.

## Kolejność
1. Pobieram 7 grafów z `runda3-kandydaci.json` (same pliki `.onnx`, bez wag) do nowego katalogu.
2. Uruchamiam `przed_r3.py` raz, jako bramkę: SHA-256, prawda bez błędu, graf do oceny według 4.7.
   - Graf, który nie przejdzie bramki, zastępuję kolejnym zapasem, który przechodzi tę samą
     bramkę.
   - Wynik bramki i skrót prawdy wysyłam na bus przed uruchomieniem narzędzia.
3. Uruchamiam `run_r3.sh` raz: grafy po kolei, limit 3600 s na graf, a potem `zbiorczo3.py`
   z progiem i k jak wyżej.
4. Wynik odtwarza niezależnie drugi agent. Potem raport po polsku i wpis na busie.

## Pliki (SHA-256)
| plik | SHA-256 |
|---|---|
| PLAN-runda3.md (wersja 5) | a120418b6dabe12890e722170b4b0cad343fa08af97f4fc7f4cdf1084e38be49 |
| runda3-kandydaci.json | 92937f0e2ca036950d9851d936c01f00b513905d3fb55a946fac6dc351d3d4f5 |
| etap3/ocena3.py | f987f8793f1eaa627dad909771f89f004593223059bde0bd832fe749c8cf054d |
| etap3/zbiorczo3.py | fc6552b9058de3ef85a38413d2a4587983253ad1f4ad221aa385e2ba81600284 |
| etap3/przed_r3.py | 4dd974a531bb67f14a92b28263716fe551f3d40fead0925bed4f1fecbac331e2 |
| etap3/test_ocena3.py (93 testy OK) | 8fdcfeee3ca06cd15f89ad757740aa463cde15414317f893e863a1f45a76fbcd |
| etap3/run_r3.sh | 9e3ef2c5f8e3906af37cd22636cc0f64e5de3cf88de7fb2036582e75ccc7b92d |
| etap3/bloki-multi-r3.bundle | 5b2eb6f80420c0fa3acf83bd9c7ce5030406af63995395e51ce75fddbbd9661e |
| etap3/strojenie-kalibracja-v5.json | 2a99baaa9fea27e5987248841a1905b8e289dbd3e2777785b2d90039e8107bcf |

## Środowisko
- Python 3.14.6, onnx 1.24.0, numpy 2.5.5, onnxruntime 1.32.0.
- Windows 11 (10.0.26300), GNU bash 5.3.15, git 2.55.0.
- Tylko procesor, bez GPU.

## Uczciwie o słabych miejscach
- T jest tylko 0,0275 nad progiem, a qwen4 wyznacza zarówno B, jak i T.
- Reguła złożeń wielowarstwowych z wersji 4 została wycofana, bo nagradzała okna.
- Granice egzemplarzy w prawdzie pochodzą z nazw. Miara główna sprawdza więc zgodność cięć
  z nazwami w grupach o jednakowej budowie. Odzysk z nazw podaję obok, bez progu.
- Grafy sprawdzające wybrałem ja, a nie losowanie. Wszystkie są publiczne i przypięte rewizją.
