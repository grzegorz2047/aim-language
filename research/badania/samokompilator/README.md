# Kompilator AIM zapisany jako otwarte wagi (próba)

`kompilator.aim` to program w AIM. Po kompilacji sam jest plikiem wag, który czyta źródło i tworzy nowy plik SafeTensors.

- **Obsługuje:** wiersze `print "tekst"`, razem do 63 znaków ASCII, z `\n`, `\"` i `\\`. Inne źródło daje komunikat BLAD.
- **Uruchomienie:** `python kompiluj.py hej.aim hej.safetensors`, potem `aim run hej.safetensors`.
- **Rozmiar:** stan 7319 z dozwolonych 8192, więc tą drogą zmieści się już niewiele więcej.
- **Brakuje w języku:** wypisania dowolnego bajtu (dziś obejście bajtem 128 na końcu źródła), tablic powyżej 256 pozycji i stosu.

Tensory są takie same jak z oficjalnego kompilatora, pliki nie. Oficjalny nagłówek zawiera też `__metadata__` z `aim.format`, a próba go nie zapisuje i dopełnia nagłówek spacjami do 256 B.
