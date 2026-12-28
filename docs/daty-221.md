# Daty w rozmowie

W [wypożyczalni](../demos/zwroty21/zwroty.aim) zapytaj „Gdzie oddać grę po zamknięciu w filii Rynek 15.01.2027 r.?”. Następnie wpisz „A w dniu 16 stycznia 2027 r. w filii Park?”. Asystent sprawdzi nowy dzień i filię. Przedmiot i porę przejmie z rozmowy.

## Jak zapisać dzień

Te zapisy w pytaniu oznaczają 15 stycznia 2027 r. Zarówno w terminalu, jak i w pliku HTML możesz umieścić datę w środku wypowiedzi albo dopowiedzieć ją w kolejnej wiadomości.

| Zapis | Jak go czytać |
|---|---|
| `15.01.2027` lub `15.1.2027` | Dzień, miesiąc, rok. Wpisz cyfry od 0 do 9 i kropki bez odstępów. |
| `15.01.2027 r.` | Skrót po roku należy do daty. |
| `15 stycznia 2027 r.` lub `15 stycznia 2027 roku` | Miesiąc słownie. Końcówkę po roku można pominąć. |
| `2027-01-15` | Zapis ISO. Polecenie `/dzien 2027-01-15` również przyjmuje ten format. |

Gdy wpiszesz „15.01.2027 i 16.01.2027”, asystent zaproponuje dwa dni do wyboru. Wpisz jedną datę, zanim poprosisz o odczyt. Wyrażenie „do 15.01.2027” wskazuje granicę przedziału. Asystent obsługuje pojedynczy dzień i wstrzyma taki odczyt.

## Kiedy powtórzyć pytanie

| Wpisano | Jak poprawić |
|---|---|
| `15.01`, `15.01.27`, `15/01/2027` | Wpisz `15.01.2027`. W zapisie liczbowym podaj cztery cyfry roku. |
| `15 stycznia r.` | Wpisz rok przed skrótem albo usuń skrót. [Dzień bez roku](rozmowa-21.md#co-znaczy-jutro) może wymagać wyboru. |
| `29.02.2027` | Sprawdź datę. W lutym 2027 r. jest 28 dni. Data `29.02.2028` jest poprawna. |
| `01.15.2027` | W polskim zapisie miesiąc jest drugi. Wpisz `15.01.2027`. |

Po odmowie odczytu z powodu błędu w wypowiedzi podaj pełne pytanie ponownie. W ten sposób wcześniejszy wybór filii lub przedmiotu nie zostanie omyłkowo użyty.

## Co zrobić z grupą R i numerem sali

Załóżmy, że w projekcie masz grupy S i R, salę 15 i tydzień 01. Po „Plan S” dopowiedzenie „15 stycznia 2027 r.” zachowa grupę S. Oddzielna wiadomość „R.” zmieni grupę na R. Liczby `15 01` lub `15, 01` mogą wybrać dwa pola. Ciąg `15.01` pozostaje w całości. Asystent nie rozłoży go na salę i tydzień.

Jeżeli `12.1` to rzeczywiste oznaczenie sali, zadeklaruj je jawnie w `lexicon.json`. Ten fragment zakłada, że w programie istnieje pole `sala` z wartością `12`.

```json
{
  "forms": {
    "sala": {"12": ["12.1"]}
  }
}
```

Wówczas `12.1` wybierze salę 12. Pełny zapis kalendarzowy, np. `12.01.2027`, pozostaje datą. Do jawnego wyboru sali możesz też użyć polecenia `/pole sala 12`.

## Jak sprawdzić zgodność

W katalogu repozytorium wykonaj `python -m unittest discover -s tests -p test_dates221.py`. Zainstalowany Node.js pozwoli sprawdzić również skrypt używany w HTML. Test porównuje każdą turę, w tym pola, datę, decyzję i proponowane opcje.
