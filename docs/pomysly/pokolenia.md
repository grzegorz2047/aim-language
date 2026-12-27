# Kolejne pokolenia modelu z własnych wejść

**Pomysł użytkownika, prototyp w AIM 9.0.** Model poprawia następne wersje na podstawie wejść, przy których można sprawdzić właściwą odpowiedź. Użyj [dwóch przykładowych rund](../../examples/text9/pokolenia.py) po instalacji zależności.

```sh
python examples/text9/pokolenia.py
python -m unittest tests.test_notebook tests.test_text9_tune
```

Skrypt zakłada tymczasowy rejestr i pokazuje skrót wersji oraz dwa słowa. Pierwsza runda uczy się z dziesięciu zatwierdzonych przykładów o sadzie i sądzie. Druga zaczyna od jej wag i otrzymuje dziesięć kolejnych przykładów o paczkach i pączkach. Powrót odtwarza wersję i odpowiedzi z rundy pierwszej. Po zamknięciu skrypt usuwa własny tymczasowy rejestr. Nie czyta Twoich dokumentów.

Przykłady „Wybieramy sad” i „Wybieramy paczki” należą do zbiorów ćwiczeniowych. W tym pokazie sprawdzasz mechanizm pracy na wagach i wycofywanie wersji. Zmiana odpowiedzi na zdaniu użytym do nauki nie dowodzi poprawy na nowych notatkach. Mała próba kontrolna nie wykrywa wszystkich regresji.

## Jak wykorzystać ten pomysł na własnym tekście

1. W [Notatniku](../notatnik.md) wybierz sieć kontekstową, sprawdź wynik oraz popraw ewentualne błędy. Dopiero wtedy użyj **Użyj do nauki**.
2. Zachowaj osobny plik JSONL dla każdej rundy. Przy kolejnym `aim text tune` jako model wskaż bieżący rejestr. Odłóż materiał kontrolny niezależny od treningu i wcześniejszych wersji. Nie podawaj dziennika ponownie w każdej rundzie.
3. Porównaj zmianę, zwłaszcza trafność na starszych przykładach, i samodzielnie wybierz `activate` albo pozostaw dotychczasowe wagi. [Polecenia i cofanie](../tekst-strojenie.md).

## Dwie rundy w rozmowie

W [czacie z planem podróży](../czat-podroz.md) nauczysz model dwóch lokalnych słów, sprawdzisz wynik na innym wyjeździe i usuniesz wybraną lekcję. W tym przykładzie warianty modelu żyją tylko w pamięci podczas sesji. [Propozycja 11.0](../plan-11.0.md) oddziela ten mechanizm od ogólnego uczenia rozpoznawania próśb.

## Dalszy eksperyment

Proponuję osobny tryb dla zadań ze sprawdzalnym wynikiem, np. planowania pracy. Program wylicza propozycję, a niezależna procedura sprawdza poprawność i rzeczywisty koszt. Do następnej rundy trafiają zweryfikowane wejścia i rozwiązania. Samo zwiększenie pewności sieci nie jest dowodem jakości. Kolejna wersja musi zachować reguły, przejść kontrolę na świeżych danych i pokazać poprawę na potwierdzonych przypadkach. Po wyczerpaniu limitu rund lub braku poprawy proces się zatrzymuje. W tym wydaniu strojenie uruchamia użytkownik. Model nie zmienia samodzielnie aktywnych wag.
