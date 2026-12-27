# Ocena czatu na nowych zadaniach

**Stan wydania 11.0 • 0 rozmów uczestników.** Nie ma wyniku porównania z formularzem ani dowodu, że model lepiej odpowiada na nowe pytania. [Próby ochronne](proby-ochronne.md) i powtórzenie przyjętej lekcji dotyczą funkcjonowania programu. Nikt nie uzyskuje automatycznego awansu na ich podstawie.

## Przygotowanie

Do prowadzenia dobrowolnego badania służy lokalne `aim study`. Przed pierwszą rozmową wybierz wersje programów, fikcyjne materiały, reguły oceniania, próbę i kolejność. Zapisz te ustalenia z nazwą wersji AIM. Nie zmieniaj ich po obejrzeniu wyników. Uczestnik może odmówić lub wycofać zgodę. Wtedy zatrzymaj badanie tej próby, usuń jej dane i nie publikuj jej jako pełnej.

1. Przydziel każdej grupie niezależny losowy identyfikator z 32 małych cyfr szesnastkowych. Do jednej grupy przypisz rozmowę, parafrazy, dokument i jego powtórne użycia. Zadbaj o niezależność uczestników między grupami. W ocenie wybierz jedno wcześniej wyznaczone zadanie na grupę. Uwzględnij rozmowy zakończone poprawnie i błędnie.
2. Przykładowe zadanie w [ofertach](oferty.md) polega na porównaniu 79 zł z 69 zł przez 24 miesiące przy aktywacji 49 zł i nieznanej miesięcznej opłacie za router. Oczekiwany próg wynosi 7,95–7,96 zł. Drugie zadanie może dotyczyć wyjazdu z Torunia po korekcie miasta. Przygotuj niezależne, równoważne warianty, ustal prawidłowe wartości, dopuszczalne cytaty i moment, kiedy trzeba dopytać. Gdy uczestnik wykonuje oba warianty, losuj kolejność czatu i formularza. Zmierz czas do zakończenia i policz poprawki, zanotuj też porażki i przekroczenia wcześniej ustalonego czasu.
3. Oceń te same prośby niezależnie dla kandydata, wersji aktywnej, zamrożonej bazy, prostej metody i najlepszego dotąd wariantu. Porównuj tylko programy obsługujące to samo zadanie. Np. wersja zamrożona rozpoznawania noclegów musi znać podstawowe słowa w planie podróży. Nie porównuj noclegu z abonamentem. Osoba oceniająca nie powinna znać nazwy wersji. Brak danych danego rodzaju jest powodem do wstrzymania wniosków.
4. Surowe rozmowy, dane kontaktowe i klucz łączący osoby z grupami pozostają poza plikami AIM. Do programu wprowadź wyłącznie wskaźniki i losowe identyfikatory. Przypisanie rzeczywistych materiałów i zgód do grup oraz weryfikacja ich pochodzenia należą do prowadzącego.

## Pliki i odczyty

Zapisz w UTF-8 plan `plan.json`. To minimalny przykład formatu, za mały do wnioskowania. W rzeczywistym planie wpisz pełne listy grup i identyfikatory wersji. Dopuszczalny jest drugi kandydat w tablicy `candidates`.

```json
{
  "train": [],
  "comparison": ["00000000000000000000000000000001"],
  "final": ["00000000000000000000000000000002"],
  "models": {
    "active": "00000000000000000000000000000003",
    "frozen": "00000000000000000000000000000004",
    "simple": "00000000000000000000000000000005",
    "best": "00000000000000000000000000000006"
  },
  "candidates": ["00000000000000000000000000000007"]
}
```

Plik wyników ma trzy pola. W `candidate` wpisz identyfikator kandydata, w `models` wstaw ten sam obiekt co w planie. W tablicy `rows` podaj po jednym obiekcie na każdą zaplanowaną grupę odpowiedniej próby.

| Pole wiersza | Co mierzy |
|---|---|
| `group` | Jeden identyfikator z listy `comparison` albo `final` |
| `consent`, `human` | Prowadzący wpisuje `true` wyłącznie po zweryfikowaniu zgody i udziału osoby |
| `chat_ms`, `form_ms`, `chat_edits`, `form_edits`, `form_ok` | Czas obu wersji w ms, liczba poprawek i sukces formularza 0 lub 1 |
| `active`, `frozen`, `simple`, `best`, `candidate` | Pięć obiektów z sześcioma polami liczbowymi 0 lub 1 |

Każdy z pięciu obiektów musi zawierać wszystkie wskaźniki. `ok` oznacza prawidłowo zakończone zadanie, `wrong` błędne rozwiązanie bez dopytania, `unnecessary` zbędne pytanie, `missed` pominięte konieczne pytanie, `refused` odmowę, `repeated` powrót do skorygowanego błędu. Pole 0 wymaga sprawdzenia, czy zdarzenie nie wystąpiło. Nie wstawiaj 0 za brak pomiaru.

```sh
aim study plan plan.json --ledger badanie.db
aim study comparison porownanie.json --ledger badanie.db
aim study final koniec.json --ledger badanie.db
```

Rejestr powstaje raz. Odczyt porównawczy jest możliwy raz na kandydata w zaplanowanej kolejności, maksymalnie dwukrotnie. Badanie końcowe jest jednokrotne, z odrębnymi grupami. Zmiana nazwy danych nie zeruje odczytów. Zachowaj jeden rejestr na całą próbę. Jego skopiowanie, usunięcie lub fałszywe oznaczenie danych zaburzy ocenę. Program nie wykrywa podobieństwa parafraz po samych identyfikatorach.

## Interpretacja

`fixed` liczy naprawy, `broken` regresje. Seria 12 napraw i 30 regresji to o 18 sukcesów mniej. Raport pokazuje też sumy pięciu kategorii problemów i mediany różnic między czatem i formularzem. Ujemna różnica czasu oznacza szybszy czat.

Stosujemy jednostronne granice Hoeffdinga dla niezależnych różnic w przedziale od −1 do 1. Na cztery porównania, sześć wskaźników i trzy odczyty przypada łącznie 5% dopuszczalnego błędu. Od średniej poprawy odejmujemy `sqrt(2 ln(72/0.05)/n)`, a do wzrostu ryzyka dodajemy tę samą wartość. Dla założonej poprawy o 20 punktów procentowych i mocy 80% dla pojedynczej miary konserwatywne minimum wynosi **787 grup w każdej próbie**. Zastępuje ono minimum 200 z planu. Dodatkowo każda górna granica pogorszenia musi być najwyżej 10 punktów procentowych, co może wymagać większej próby. To robocze założenia do oceny eksperymentu, bez gwarancji mocy dla wszystkich warunków jednocześnie.

`sufficient` dotyczy wyłącznie podanych obserwacji w bieżącym odczycie. Raport nigdy nie instaluje wag. Przed zmianą modelu potrzebne byłyby także wcześniejsze wyniki, test końcowy, brak błędów w kontrolach, niezależny przegląd i świadoma decyzja użytkownika. W 11.0 pole `promotion` pozostaje fałszywe. Wersję indywidualną możesz zmieniać poprzez [potwierdzane lekcje](pamiec-10.1.md).

Testy samego licznika i obliczeń wykorzystują fikcyjne dane i uruchamiają się przez `python -m unittest tests.test_study`.
