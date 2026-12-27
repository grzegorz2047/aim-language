# AIM 2.8 • Przekazywanie wiedzy między klasyfikatorami

Dwa urządzenia mogą korzystać z sieci o różnych rozmiarach. W [przykładzie](../examples/adaptive/transfer.aim) nauczycielem jest zespół dwóch klasyfikatorów znających warunki na miejscu. Jeden jest liniowy, drugi ma warstwę ukrytą. Uczeń startuje z ustawieniami fabrycznymi. Wskaźnik na miejscu może zareagować na ruch przy słabszym sygnale.

## Uruchom przykład

Po [instalacji](cli.md) w katalogu AIM wykonaj poniższe polecenie.

```powershell
.\aim.cmd verify examples/adaptive/transfer.aim --bytes 60 100 100
```

| Pomiar | Wynik | Co się wydarzyło |
|---:|---|---|
| 60 | `010` | Uczeń wskazuje 0. Zespół wskazuje 1 z oceną 67 na 100. Próg 90 zatrzymuje korektę. |
| 100 | `011` | Uczeń wskazuje 0. Zespół wskazuje 1 z oceną 99. Po korekcie uczeń wskazuje 1. |
| 100 | `111` | Uczeń już przed podpowiedzią wskazuje 1. |

## Dodaj przekazywanie decyzji

Zadeklaruj ucznia jako `adaptive model local`. Przygotuj nauczyciela jako pojedynczy model lub [zespół](hybrydy.md). Następnie wpisz w miejscu odczytu `teach local from reference(b) threshold 90`. Zamiast `b` można przekazać kilka wartości albo tablicę. Kompilator oblicza argumenty jeden raz. Te same cechy trafiają do obu sieci.

- Nauczyciel i uczeń muszą mieć zgodny opis cech i klas. Przy treningu podaj nagłówek CSV oraz `classes`. Niezgodność kolejności zmienia znaczenie danych i powoduje błąd kompilacji.
- Próg to obowiązkowa liczba całkowita od 0 do 100. Decyzja o ocenie co najmniej równej progowi staje się etykietą [learn](uczenie.md). Zespół uśrednia rozkłady klas. Efekt korekty zależy od cech ostatniej warstwy ucznia.
- Uczeń nie może należeć do zespołu, od którego w tej instrukcji dostaje etykietę. W innych zespołach jego wywołania od razu widzą zmienione wagi.
- Aby nauczyciel pozostał stałym punktem odniesienia, oznacz go jako [immutable](niezmienne.md). Aby zachować aktualizacje ucznia pomiędzy procesami, użyj [pliku stanu](wznawianie.md).

Nauczyciel przekazuje numer klasy. Uczeń zachowuje własną architekturę i może powielać błędy nauczyciela. Oceń wynik na osobnym zbiorze z etykietami od człowieka. Dane w przykładzie są syntetyczne.

[Testy transferu](../tests/test_transfer.py) uruchomisz przez `python -m unittest tests.test_transfer`.
