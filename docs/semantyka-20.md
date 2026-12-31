# AIM Lab 19.1 i 19.2 • Jak rozpoznać cel pytania

Masz pytanie „Na którym przystanku mam wysiąść?”. Najpierw ustal, czy chodzi o przystanek, czy o salę. Potem pobierz **aktualne** miejsce zajęć z planu. Sprawdź dojazd do tej sali w innym dokumencie. Lekcja języka pozostaje przydatna także po przeprowadzce zajęć do innego budynku.

**Status w AIM 20.0** — dobieranie celu na podstawie podobieństwa jest eksperymentem. W próbie na nowych pytaniach proste reguły dały tyle samo trafień i dwa błędy mniej. Dlatego w przykładzie dla nowej wypowiedzi o celu decydujesz samodzielnie.

## Zobacz, jak działa asystent dojazdu

W katalogu źródłowym AIM z aktywnym środowiskiem Python uruchom poniższe polecenia. Wystarczy CPU i [zależności AIM](../requirements.txt). Dane kursu są fikcyjne. Przykład odtwarza stan sprawdzenia źródeł z 3 stycznia 2027, niezależnie od daty komputera.

```sh
python demos/semantyka20/dojazd.py
python demos/semantyka20/dojazd.py --grupa B
python demos/semantyka20/dojazd.py --grupa A
python demos/semantyka20/dojazd.py --grupa B --dzien 2027-01-13
```

Pierwsze wywołanie prosi o grupę. Drugie pokazuje wynik dla 12 stycznia.

```text
Fikcyjny kurs ceramiki · grupa B · 2027-01-12
Przystanek Stawowa
  zmiana / B7 → 7
  przystanki / S7 → Stawowa
```

[Plan](../demos/semantyka20/zrodla/plan.csv) wskazuje salę 12. [Zmiana](../demos/semantyka20/zrodla/zmiana.csv) przenosi grupę B do sali 7 na jeden dzień. Dopiero wtedy [wykaz przystanków](../demos/semantyka20/zrodla/przystanki.csv) podaje „Stawowa”. Grupa A tego dnia oraz grupa B następnego dnia wysiadają przy Ratuszu. Wagi rozpoznawania celu pozostają identyczne.

Dodaj `--json`, aby zobaczyć obie decyzje, wykorzystane wpisy i zastąpioną pozycję. Gdy drugi dokument jest niedostępny, program wstrzymuje odpowiedź. Ponowny odczyt sali pozwala wykryć zmianę pierwszej decyzji między krokami.

Wypróbuj sformułowanie spoza lekcji.

```sh
python demos/semantyka20/dojazd.py "Na którym przystanku mam wysiąść?" --grupa B
python demos/semantyka20/dojazd.py "Na którym przystanku mam wysiąść?" --grupa B --cel przystanek
```

W pierwszym poleceniu model może pokazać sugestię. Drugie używa Twojego jawnego wyboru. Grupę i dzień podajesz osobno. Przykład nie wydobywa ich z wypowiedzi. [Kod demonstracji](../demos/semantyka20/dojazd.py) korzysta z [mechanizmu źródeł AIM 19](zrodla-19.md).

## 19.1 • Porównaj metody na tych samych pytaniach

```sh
python demos/semantyka20/porownaj.py
python demos/semantyka20/porownaj.py --measure
python demos/semantyka20/porownaj.py --json
```

Wariant `--measure` mierzy czas przygotowania metody i obsługi całego zestawu w mikrosekundach. Ostatnia kolumna podaje szczyt pamięci śledzonej przez `tracemalloc` w bajtach. Pomiar obejmuje koszt śledzenia i nie obejmuje wszystkich alokacji bibliotek natywnych. Wariant `--json` dopisuje odpowiedź na każde pytanie w kolejności z pliku.

Przekaż własny zestaw, na przykład `python demos/semantyka20/porownaj.py moje.json`. Każdy tekst musi być różny. Próba dotyczy trzech celów kursu. Dopuszczalne są `sala`, `termin`, `koszt` i JSON `null` dla odmowy.

```json
[
  {"text": "Gdzie odbywa się spotkanie?", "intent": "sala"},
  {"text": "Jaka jest opłata?", "intent": "koszt"},
  {"text": "Kiedy odbędą się warsztaty?", "intent": "termin"},
  {"text": "Kiedy kończą się zapisy?", "intent": null}
]
```

Nie używaj pytań testowych do nauki ani wyboru progu. Własne lekcje i progi ustal przed pierwszym odczytem nowego zbioru. [Skrypt porównawczy](../demos/semantyka20/porownaj.py) zawiera lekcje w `LESSONS` i mierzy stan po 0, 1, 5, 10 i 20 wpisach. Do budżetu wlicza też lekcje odmowy.

### Wynik po 20 lekcjach

Dwa niezależne zestawy po 12 pytań przygotowali Claude i Antigravity bez znajomości kodu ucznia. Kod, progi i wagi zamrożono przed otwarciem obu zestawów. Każdy zawierał sześć próśb z jednym celem oraz sześć pułapek. Łącznie 24 pytania, bez dokładnych powtórek z lekcji. Tekstową etykietę „null” z jednego pliku odczytaliśmy jako JSON `null`. [Zestaw pytań](../demos/semantyka20/pytania.json) jest odtąd jawny. Kolejny pomiar na nim to test regresji.

| Metoda | Trafienia z 12 | Błędny cel z 12 | Odmowa mimo poprawnego pytania | Odpowiedź na pułapkę z 12 |
|---|---:|---:|---:|---:|
| `exact`, znany zapis | 0 | 0 | 12 | 0 |
| `rules`, ręczne reguły | 4 | 0 | 8 | 2 |
| `tfidf`, podobieństwo znaków | 0 | 0 | 12 | 2 |
| `bm25`, wyszukiwanie słów | 3 | 2 | 7 | 6 |
| `vector`, 16 par kontekstów PL i EN | 1 | 0 | 11 | 0 |
| `aim`, uczona warstwa z małym słownikiem | 4 | 2 | 6 | 2 |

W danych Claude uczeń AIM trafił 0 z 6, w danych Antigravity 4 z 6. W obu grupach po razie pomylił cel i raz odpowiedział na pułapkę. Właściwe pytania o „pokój” przypisał do terminu zajęć. Po 5, 10 i 20 lekcjach utrzymały się cztery trafienia, a błędnych odpowiedzi było odpowiednio 3, 4 i 4. To wynik na syntetycznych pytaniach. Nie dowodzi uogólnienia na wypowiedzi użytkowników. Liczba lekcji nie uwzględnia czasu ręcznego opracowania reguł i słownika.

### Drugi eksperyment • Jak zapytać o właściwy cel

[Jawna lekcja o rolach w zdaniu](../demos/role20/README.md) porównuje pierwszego ucznia z ręcznymi regułami, nowym opisem zdania i symulacją wyboru spośród dwóch celów. Na odłożonych pytaniach nowy opis pomógł. Na osobnej próbie granicznej nadal dał 5 niepotrzebnych odpowiedzi na 12 pułapek.

### Jak odtworzyć zamrożenie

[Test](../tests/test_semantic20.py) sprawdza między innymi wspólny skrót dziesięciu zestawów wag. Dla każdej wielkości nauki 0, 1, 5, 10 i 20 w tej kolejności obliczamy najpierw skrót `aim` i zaraz potem `vector`. Łączymy surowe bufory float32 little-endian warstw `W0,b0,W1,b1` i liczymy SHA-256. Dziesięć skrótów zapisanych małymi literami łączymy separatorem LF bez końcowego LF. SHA-256 tego tekstu wynosi `c0a2dfa9bb287aa07471921be1bb2fa382ba1e0ba5edf256965857b6e96b334f`. Przetworzenie dodatkowych tekstów przez stały enkoder `vector` zmienia tabelę w manifeście, a nie wagi.

## 19.2 • Naucz własnego ucznia

W Pythonie zaimportuj `SemanticStudent` z zainstalowanego AIM albo z katalogu źródłowego projektu.

```python
from aim_lang.assistant.semantic import SemanticStudent

lekcje = [
    {"text": "Kiedy odbiorą makulaturę?", "intent": "data"},
    {"text": "Ile zapłacę za papier?", "intent": "cena"},
    {"text": "Kiedy wystawić papier?", "intent": None},
]
uczen = SemanticStudent(lekcje)
pytanie = "Którego dnia zabiorą papier?"
print(uczen.exact(pytanie))       # None
print(uczen.predict(pytanie))     # data
print(uczen.predict("Którego dnia wystawić papier?"))  # None
```

`exact` sprawdza znane sformułowanie po normalizacji Unicode NFC, zmianie wielkości liter przez `casefold` i scaleniu odstępów. Znaki interpunkcyjne mają znaczenie. `None` może oznaczać brak wzorca lub jawną odmowę. `predict` zwraca eksperymentalną sugestię celu albo `None`. `predict_many` przyjmuje listę tekstów. W aplikacji nie zamieniaj odmowy wynikającej ze sprzecznych źródeł na odpowiedź modelu.

Przekaż do 128 różnych lekcji i 32 nazw celów. Tekst może mieć od 1 do 512 znaków widocznych. Nazwa celu może mieć do 96 znaków. Sprzeczne etykiety tego samego pytania są błędem. Do korekty usuń starą etykietę, zbuduj ucznia ponownie i sprawdź wcześniejsze przykłady przed przyjęciem zmiany.

**Co się uczy?** Python zamienia tekst na wektor. Enkoder używa małego jawnego słownika grup znaczeniowych PL i EN, słów i trójek znaków. Nie wymaga pobierania zewnętrznego modelu. Sieć porównuje składowe ze wzorcami, obcina słabe dopasowania funkcją ReLU i przez cztery rundy zwiększa wagę trudnych przykładów. Głos za konkurencyjnym celem lub odmową odejmuje punkty. Podobieństwo wymaga iloczynu skalarnego powyżej 1843 przy normie do 64 i przewagi ponad 320 punktów. Punkty nie są prawdopodobieństwem.

Znane lekcje mają silniejszą ścieżkę z dokładnym numerem przykładu. Dla nowych pytań wybrane negacje i warunki wyłączają głos podobieństwa. Wykrywa je jawna lista słów. To niepełne zabezpieczenie. Wspólne słowa z tła potrafią przeważyć cel. Kilka celów w jednym zdaniu również wymaga ostrożności.

### Własne wektory bez serwera

Jeśli wcześniej obliczyłeś wektory dla swoich zdań, przekaż je jako słownik. Przykład pokazuje format na sztucznych wartościach.

```python
wektory = {
    "Kiedy odbiorą makulaturę?": [1, 0],
    "Ile zapłacę za papier?": [-1, 0],
    "Kiedy wystawić papier?": [0, 1],
    "Jaka jest opłata?": [-1, 0.1],
}
inny = SemanticStudent(lekcje, vectors=wektory)
print(inny.predict("Jaka jest opłata?"))  # cena
```

Wymagany jest wspólny rozmiar od 1 do 96, wartości skończone z zakresu −1 000 000…1 000 000 oraz niezerowy kierunek. Tabela przyjmuje maksymalnie 2048 unikalnych tekstów, w tym każdą lekcję. Brak wektora nowego pytania oznacza brak sugestii. Program niczego nie wysyła. W przykładzie `vector` reprezentację oblicza lokalny model współwystąpień w 16 krótkich dwujęzycznych kontekstach z dodatkową współrzędną na nieznane słowa. Tabela jest przygotowana przed uczeniem, bez czytania etykiet testowych.

### Eksport i import w AIM

```python
uczen.export("wagi-celu")
kopia = SemanticStudent.load("wagi-celu")
assert kopia.fingerprint == uczen.fingerprint
assert kopia.predict(pytanie) == "data"
```

Wskaż nowy lub pusty katalog. Eksport zapisuje `intencje.safetensors`, `intencje.onnx` i `manifest.json`. Manifest wiąże kolejność etykiet i przykładów z wersją enkodera, wektorami oraz skrótami wag. Import sprawdza, czy odtworzenie warstw daje taki sam wynik w obu plikach. Skróty pozwalają wykryć przypadkowe zmiany. Nie potwierdzają tożsamości autora. Nawet przy braku surowego tekstu traktuj skróty pytań, wektory i wagi jako potencjalnie prywatne.

Obok wag możesz zapisać poniższy plik `cel.aim`.

```aim-module
import "intencje.safetensors" as cel

record Pytanie { dane: [u8; 256] }

frame p: Pytanie output 1 {
    emit cel(p.dane)
}
```

Podaj `uczen.features(pytanie)` jako 256 bajtów ramki. Wynik to indeks w `uczen.labels`, gdzie zero oznacza odmowę. Korzystaj z enkodera i etykiet z tej samej wersji wag. Pełny przykład w Pythonie, który sam przygotowuje bajty wejścia, znajdziesz w [teście eksportu](../tests/test_semantic20.py).

```sh
python -B -W error -m unittest discover -s tests -p test_semantic20.py -v
```

## Jak przenieść pytania z Biblioteki 18.0

Uruchom [narzędzie przenoszenia](../demos/semantyka20/przenies.py) z katalogu źródłowego AIM. Potrzebujesz oryginalnego katalogu z plikiem `notes.json`. Sam eksport wag z 18.0 nie zawiera historii zgód i nie wystarczy do odtworzenia lekcji. Pracuj lokalnie. Podgląd zawiera treść pytań i cytaty.

Przykład zakłada, że wcześniej utworzyłeś projekt `Czytelnik` według [instrukcji Biblioteki](nauka-18.md) i aktywowałeś w nim co najmniej jedną lekcję. Wybierz **nowy** katalog obok poprzedniego, przykładowo `Czytelnik20`.

1. Wyświetl listę aktywnych pytań z numerami i cytatami.

   ```sh
   python demos/semantyka20/przenies.py Czytelnik Czytelnik20
   ```

   Pole `active` zawiera ostatnią zatwierdzoną postać każdego pytania według zasad 18.0. W `replaced` zobaczysz, które wcześniejsze wpisy zmieniła późniejsza korekta. `candidate_skipped` informuje o pominięciu propozycji oczekującej na zgodę.

2. Po sprawdzeniu wykazu wstaw kod z pola `prepare` zamiast `KOD_PROJEKTU`. Powstanie oddzielny projekt z kopiami wskazanych cytatów, opisem wydania i **zerem zatwierdzonych pytań**. Nowy projekt sprawdzi dostępność źródła przez rok od utworzenia. Po tym okresie trzeba ponownie sprawdzić wydanie.

   ```sh
   python demos/semantyka20/przenies.py Czytelnik Czytelnik20 --prepare KOD_PROJEKTU
   ```

3. Wybierz numer z `active`, na przykład `1`. Obejrzyj powiązanie pytania z cytatem oraz wyniki kontroli. Jeżeli je akceptujesz, w ostatnim poleceniu użyj kodu z pola `confirm`. Powtórz osobno dla każdego wybranego pytania.

   ```sh
   python demos/semantyka20/przenies.py Czytelnik Czytelnik20 --lesson 1
   python demos/semantyka20/przenies.py Czytelnik Czytelnik20 --lesson 1 --confirm KOD_LEKCJI
   ```

4. Sprawdź dokładne pytanie z wybranej lekcji. Przykład poniżej dotyczy trzeciego cytatu w wersji demonstracyjnej.

   ```sh
   python aim.py assistant ask Czytelnik20 "Od ilu lat dziewczynka była niewidoma?" --scope katarynka --json
   ```

Narzędzie zachowuje dotychczasowe pytania, historię, pominięte propozycje oraz dawne zgody w **pierwotnym katalogu**. Nie modyfikuje tego katalogu. Zmienione przypisania i wygodne skróty z 18.0, takie jak pomijanie słowa „proszę”, nie są osobnymi aktywnymi lekcjami w 20.0. Sprawdź docelowe sformułowanie przed akceptacją. W nowym projekcie możesz użyć `assistant undo`, aby cofnąć ostatnią zgodę, albo `assistant forget`, by usunąć pytanie. Zmiana wskazanych źródeł lub mapy celów w trakcie przenoszenia zatrzymuje dalsze wpisy. Narzędzie nie łączy automatycznie dwóch istniejących projektów.

Każda lekcja przechodzi również bieżące kontrole asystenta. Pytanie zawierające nazwę miesiąca, negację lub oznaczenie grupy może wymagać przeredagowania i osobnego zgłoszenia przez `assistant learn`. Odrzucenie takiej lekcji pozostawia pozostałe wpisy bez zmian.
