# A książkę? Jak dopowiadać w rozmowie

W [wypożyczalni](../demos/zwroty21/zwroty.aim) zacznij od pytania „Gdzie oddać grę po zamknięciu?”. Podaj filię „Rynek”. Po odczytaniu odpowiedzi zmień tylko przedmiot.

| Twoja wiadomość | Co robi asystent |
|---|---|
| Gdzie oddać grę po zamknięciu? | Zna już cel, przedmiot i porę. Pyta o filię. |
| Rynek. | Ma komplet danych. Odczytuje sposób zwrotu i instrukcję dla filii. |
| A książkę? | Prosi o potwierdzenie odmiany. Zachowuje filię i porę. Usuwa grę z pytania. |
| Książka. | Ponownie sprawdza źródła dla książki. |
| A w filii Park? | Zmienia filię i ponawia odczyt. |

Wybór książki dotyczy bieżącej rozmowy. Zapisanie odmiany „książkę” wymaga osobnej zgody. Jeżeli odmówisz, asystent ponownie zapyta o potwierdzenie przy następnej takiej formie. Zapisanej odmiany użyje także przy innym pytaniu. Na „Czy mogę przedłużyć książkę?” rozpozna przedmiot i zapyta o cel, bo wypożyczalnia opisuje tylko zwroty.

## Jak zmienić pojedyncze pole

| Wpisz | Wynik |
|---|---|
| `/cel gdzie` | Wybierasz instrukcję zwrotu. |
| `/pole rzecz ksiazka` | Wskazujesz książkę po identyfikatorze z programu. |
| `/pole filia park` | Zmieniasz filię. |
| `/usun filia` | Usuwasz filię. Asystent zapyta o nią, jeśli wymaga jej cel. |
| `/dzien 2027-01-15` | Ustawiasz dzień sprawdzenia. |
| `/nowy` | Czyścisz pola i cel. Datą ponownie jest dzień bieżący. |

Podawać można tylko wartości pól wymaganych na wejściu przynajmniej jednego celu. Polecenie `/pole kanal_zwrotu wrzutnia` zostanie odrzucone. Sposób zwrotu ustala pierwszy odczyt.

## Co znaczy „jutro”?

Możesz wpisać „A 15.01.2027 r.?” albo „A 15 stycznia 2027 r.?”. Oba pytania wskazują ten sam dzień. [Daty w rozmowie](daty-221.md) pokazują, jak odróżnić datę od numeru sali, grupy lub tygodnia.

Załóżmy, że dziś jest 11 stycznia 2027 r. Wiadomość „A 15 stycznia?” przeniesie rozmowę na 15 stycznia bieżącego roku. Możesz również podać rok, np. „15 stycznia 2027”. Teraz „A jutro?” ma dwa możliwe znaczenia. Asystent zaproponuje 12 i 16 stycznia. Wpisz `2027-01-16` lub `/dzien 2027-01-16`. Dopóki nie wybierzesz, zmiana samej filii nie uruchomi odczytu. „A dziś?” przywraca bieżącą datę.

Gdy dzień bez roku już minął, wybierz rok. Dnia 28 grudnia 2026 r. pytanie „A 5 stycznia?” da wybór między `2026-01-05` i `2027-01-05`. Jeśli nie podałeś żadnej daty, po północy asystent użyje nowego dnia. Dzień wskazany świadomie zachowa do kolejnej zmiany. Program obsługuje pojedyncze daty. Wyrażenie „do 20 stycznia” oznacza termin graniczny, więc wstrzyma odczyt.

Przy dacie „29 lutego” podaj też rok, np. „29 lutego 2028”. Bez roku asystent wstrzyma odczyt z powodem `YEAR_REQUIRED`, chyba że dzisiaj jest właśnie 29 lutego. Przy nieistniejącej dacie „29 lutego 2027” zobaczysz `INVALID_DAY`.

## Kiedy trzeba powtórzyć pytanie

- „Gra lub książka?” wymaga wyboru jednego przedmiotu. „Jak oddać i gdzie zwrócić?” wymaga wyboru jednego celu.
- „Nie pytam o termin” i „A dla brata?” zatrzymują odczyt i czyszczą rozmowę. Następne „A jutro?” nie przejmuje poprzedniej filii ani uprawnień.
- Autor może jawnie zdefiniować w `forms` wartość „bez zniżki” lub „zwrot bez karty”. Asystent rozpozna ją w całości. Sama końcówka „bez karty”, dodatkowe „nie” lub zmiana adresata nadal zatrzyma odczyt.
- Asystent działa na określonych wyrażeniach. Jeżeli nie rozpoznaje całej wypowiedzi, np. „A w piątek?”, wyczyści kontekst. Podaj pełne pytanie z datą.
- Błędne polecenie rozpoczynające się od `/` pozostawia poprzednie ustawienia i wstrzymuje odczyt. Popraw identyfikator lub datę.

## Jak dodać sformułowanie w projekcie

W [lexicon.json](../demos/zwroty21/lexicon.json) frazy celu mogą zawierać kilka słów. Ten skrócony przykład pokazuje różnicę między zatwierdzoną a proponowaną odmianą.

```json
{
  "goals": {"gdzie": ["gdzie oddać", "gdzie zwrócić"]},
  "unknown_goals": ["czy mogę przedłużyć"],
  "forms": {"rzecz": {"ksiazka": ["książka"], "gra": ["grę"]}},
  "candidates": {"rzecz": {"ksiazka": ["książkę"]}},
  "guards": ["po terminie"],
  "volatile": ["osoba"]
}
```

Wartości z deklaracji pól i etykiety celów są dostępne od początku. `forms` dodaje zatwierdzone określenia, a `candidates` wymaga potwierdzenia. Gdy wyrażenie pasuje do kilku wartości, trzeba wybrać jedną. `unknown_goals` oznacza rozpoznane pytanie spoza programu. Usuwa poprzedni cel. `guards` zatrzymuje rozmowę po rozpoznaniu chronionej frazy. W projekcie z polem osoby dodaj je do `volatile`, aby zmiana adresata wyczyściła kontekst. W wypożyczalni można pominąć to ustawienie.

### Test dla autora integracji

Uruchom w katalogu repozytorium `python -m unittest discover -s tests -p test_dialog21.py`. Przy zainstalowanym Node.js test porówna także wszystkie tury z osadzonym skryptem przeglądarki.

Funkcje `turn(plan, lexicon, state, text, today)` w Pythonie i `dialogTurn(plan, lexicon, state, text, today)` w HTML przyjmują początkowo pusty stan `{}`. Data `today` to dzień lokalny projektu w formacie `RRRR-MM-DD`. Do kolejnego wywołania przekaż wyłącznie `state` z wyniku. `inherited` wymienia przejęte pola. `candidate` jest propozycją tylko z aktualnej tury. Po zmianie dnia lub celu odrzuć oczekującą zgodę.

Tylko `READY` pozwala rozpocząć nowy odczyt dla wskazanego celu, pól i dnia. `CLARIFY` zwraca nazwę brakującego pola i opcje. `ASK` wstrzymuje odczyt, a `RESET` potwierdza rozpoczęcie od nowa. Odpowiedź użytkownikowi wolno wyświetlić po sprawdzeniu danych i dowodów przez mechanizm odczytu.
