# AIM Lab • Czy lepiej dopytać niż dodawać kolejne lekcje?

**W nowych pytaniach o odbiór odpadów wspólna decyzja reguł i ucznia trafiała w 8 z 12 rozwiązywalnych pytań. Po trzech idealnych doprecyzowaniach wynik wzrósł do 11 z 12.** Na ręcznie przygotowanej próbie granicznej nawet ten wariant udzielił czterech niepotrzebnych odpowiedzi. Dlatego traktujemy go jako eksperyment.

Przykład dotyczy rozumienia **celu pytania**. Oceniamy, czy rozmówca chce poznać dzień odbioru odpadów, termin wystawienia pojemnika czy limit ilości. Odpowiedź `ASK` jest wymagana dla pytań z nieobsługiwanego okresu, ulicy lub dziedziny, dla zaprzeczeń i kilku celów jednocześnie. Odpowiedź modelu nie jest jeszcze datą ani limitem wydobytym ze źródła.

## Co zmieniliśmy

W pierwszej próbie [asystenta kursu](../../docs/semantyka-20.md) kolejne dziesięć lekcji nie poprawiło wyniku. Antigravity zauważył, że przy podobieństwie zdań tło potrafi być ważniejsze od celu. Claude zaproponował nową reprezentację i pomiar skuteczności po jednym wyborze użytkownika. Przygotowałem [wariant 2](role.py) z tymi samymi [20 lekcjami o odpadach](../../demos/semantyka20/odbior_proba.py).

1. `frozen` korzysta z oryginalnego ucznia AIM 20.0.
2. `rules` wykorzystuje ręczne reguły dziedzinowe. Ustala zakres oraz sygnały pytania o czas, odbiór, wystawienie, ilość i rodzaj przedmiotu.
3. `roles` podaje te sześć cech i stałą składową do warstwy uczonej przez AIM. Poza zakresem obowiązuje dodatkowa ręczna blokada. Wektory powstają lokalnie. Pytania testowe nie wchodzą do nauki.
4. `agree` udziela odpowiedzi tylko przy zgodności `rules` i `roles`.
5. `one_choice` w razie braku wspólnej odpowiedzi proponuje dwie opcje, jeśli kontrola zakresu na to pozwala. Symulujemy, że użytkownik **zawsze** rozpozna poprawny cel i w razie potrzeby odrzuci obie opcje. To górna granica skuteczności po jednym pytaniu. Nie przeprowadziliśmy badania z ludźmi.

Metody 2–5 korzystają z dodatkowej pracy programisty, m.in. prefiksów czasowników, nazw ulic, nazw miesięcy i synonimów. Nie wolno przypisywać całego wzrostu jakości warstwie uczonej.

## Wynik na 24 pytaniach nieznanych podczas budowania modelu

Antigravity i Claude dostarczyli niezależnie po 12 pytań. W każdym zbiorze było po 6 próśb z jednym celem i 6 kontroli, które należało odrzucić. Dane są syntetyczne. Nie było powtórek z lekcji. Na samych lekcjach wszystkie metody osiągnęły 20 z 20. Kod i wagi wariantu 2 zamrożono przed otrzymaniem nowych pytań.

| Metoda | Trafienia z 12 | Błędne cele | Pominięte | Odpowiedzi na 12 pułapek |
|---|---:|---:|---:|---:|
| Pierwszy uczeń | 2 | 1 | 9 | 4 |
| Reguły | 8 | 0 | 4 | 0 |
| Wektory ról + blokada | 11 | 0 | 1 | 0 |
| Zgoda reguł i ucznia | 8 | 0 | 4 | 0 |
| Zgoda i maksymalnie jedno idealne doprecyzowanie na pytanie | 11 | 0 | 1 | 0 |

W pytaniu „Na którą godzinę worki z papierem mają już stać przed domem na Lipowej?” po usunięciu polskich znaków „mają” zmieniło się w „maja”. Ręczna kontrola zakresu uznała to za inny miesiąc i zablokowała dopytanie. Do dalszej pracy potrzebna jest kontrola dat na oryginalnej wypowiedzi przed uproszczeniem pisowni.

[Zestaw Antigravity](ag2.json) i [zestaw Claude](claude2.json) są jawne od pierwszego pomiaru. Zobacz poniżej, jak odtworzyć odpowiedź każdego wariantu na każde pytanie.

## Co nadal zawodzi

Po zobaczeniu wyniku pierwszego zbioru sam ułożyłem [12 par kontrolnych](kontrasty.json). Ta próba celowo dotyczy luk w ręcznych warunkach. Nie jest niezależnym oszacowaniem skuteczności.

| Metoda | Trafienia z 12 | Błędne cele | Odpowiedzi na 12 pułapek |
|---|---:|---:|---:|
| Pierwszy uczeń | 6 | 1 | 3 |
| Reguły | 10 | 0 | 4 |
| Wektory ról + blokada | 11 | 0 | 5 |
| Zgoda reguł i ucznia | 10 | 0 | 4 |
| Zgoda i cztery idealne doprecyzowania | 11 | 0 | 4 |

Na „Dzień odbioru paczki?” zarówno reguła, jak i ulepszony uczeń wybrały termin odbioru odpadów. Podobnie zachowały się przy nazwie ulicy spoza projektu. System powinien sprawdzić, czy użytkownik rzeczywiście pyta o właściwy przedmiot i zakres. Wspólny błąd w rozpoznawaniu domeny wpływa jednocześnie na oba mechanizmy.

## Spróbuj w Pythonie

```python
from demos.role20.role import predict

wynik = predict(["Jak wcześnie rano muszę wynieść pojemnik na szkło przy Lipowej?"])[0]
print(wynik["roles"])    # termin_wystawienia
print(wynik["agree"])    # None
print(wynik["choices"])  # ['termin_wystawienia', 'termin_odbioru']
```

Wybór `termin_odbioru` oznacza dzień przyjazdu, `termin_wystawienia` dotyczy przygotowania odpadów, a `ilosc` limitu ilości. Odrzucenie oznaczamy w danych testowych jako `ASK`, podczas obliczeń jako `None`. `predict` nie potrzebuje etykiet. `score` służy wyłącznie do oceny, bo pole `one_choice` powstaje przy użyciu znanej odpowiedzi. Nie uruchamiaj go jako czatu.

## Powtórzenie

W katalogu źródłowym AIM z aktywnym środowiskiem Python uruchom poniższe polecenia. Pliki nie wymagają sieci ani GPU. Skrypt jest samodzielnym doświadczeniem na danych przykładowych. Nie włącza żadnej z tych metod do odpowiedzi domyślnego asystenta.

```sh
python demos/role20/role.py
python demos/role20/role.py demos/role20/ag2.json demos/role20/claude2.json
python demos/role20/role.py demos/role20/kontrasty.json
python -B -W error -m unittest discover -s tests -p test_role20.py -v
```

Pierwsze wywołanie pokazuje skróty kodu i wag. Kolejne wypisują podsumowanie i predykcję każdej metody. Sekcja `summary` podaje liczbę trafień (`correct`), pomylonych celów (`wrong_intent`), niepotrzebnych odpowiedzi na pułapki (`false_positive`) i pominiętych celów (`missed`). Pole `report` zawiera pytania i surowe wyniki. Zbiory są już jawne i nadają się do sprawdzania regresji. Pliki skryptów i pytań zapisano w UTF-8 z LF.

| Przedmiot zamrożenia | SHA-256 |
|---|---|
| `role.py` | `83e26a3ccbcdf052b2c6ad697f54f10b127eb73396e4c1103b11f0f437b645ab` |
| `aim_lang/assistant/semantic.py` | `d4df3603434ba38e395076f13618ef12c5bcf10e27844618a974a1d83744ad37` |
| `odbior_proba.py` | `9673a8e74a775cca58b7af65e813b3b3edc83fa3a5ffce6378e214f70e7053d6` |
| Wagi pierwszego ucznia | `cf13336fcc7bbe721f070efefbe1407da226798350fbc47a110c047b04c75a42` |
| Wagi wariantu z rolami | `9ddac45bbcf8a7b3352a743c1ac09780efd70bd7aeaa7a3fce6d8ab5e3a916b8` |

Tabela podaje skróty kodu z dnia próby. Później w tych trzech plikach zmieniły się tylko [nazwy modułów](../../docs/nazwy-modulow.md#zamrożone-próby), dlatego pierwsze wywołanie wypisuje dla nich inne skróty. Skróty wag są takie same.

**Wniosek** — warto rozdzielić rozpoznawanie czynności i sprawdzanie dopuszczalnego zakresu. W następnym doświadczeniu można mierzyć, czy użytkownik po jednym pytaniu zauważa błędnie rozpoznany przedmiot i potrafi poprawić wybór. Wymaga to udziału ludzi, ich zgody i nowego materiału.
