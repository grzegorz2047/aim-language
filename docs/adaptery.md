# AIM 11.2–12.0 • Co przemawia za podpowiedzią

Zacznij od [wyboru pola](https://grzegorz2047.pl/aim-language/nauka.html#podpowiedz). Cztery liczby oznaczają osobne cechy wyjazdu, powrotu, noclegu i godziny. Wpisz po kolei `1 0 0 0` i `0 0 0 0`. Zobacz, co dzieje się przy remisie.

## 11.2 • Adapter i probe

W [źródle](../examples/use13/podpowiedz.aim) po deklaracji rekordu wskazujesz zewnętrzny plik [otwartych wag](../examples/use13/intent.safetensors). Przy kompilacji graf otrzymuje współczynniki. Zmiana pliku wymaga ponownego zbudowania grafu. Gotowy model działa niezależnie.

```text
record Intent { features:[u8;4] }
adapter intent from "intent.safetensors" policy suggest
frame q: Intent output 32 {
    let p = probe intent(q.features)
    print p.first
    print " "
    print p.second
    print " "
    print p.margin
    print " "
    print p.top_feat
}
```

```sh
aim verify examples/use13/podpowiedz.aim --bytes 1 0 0 0
aim run examples/use13/podpowiedz.onnx --bytes 0 0 0 0
aim pack examples/use13/podpowiedz.aim --html -o podpowiedz.html
```

Oczekiwane odpowiedzi to `0 1 3 0` i `0 1 0 65535`. Klasy mają indeksy od zera. Dla każdej klasy wynik to suma iloczynów cech i wag plus przesunięcie.

| Pole | Znaczenie |
|---|---|
| `first`, `second` | Dwa różne indeksy o najwyższych wynikach. Remisy rozstrzyga mniejszy indeks. |
| `margin` | Wynik pierwszej klasy minus wynik drugiej. Zero oznacza remis. |
| `top_feat` | Najmniejszy indeks o maksymalnym dodatnim wkładzie w różnicę. Gdy takiego wkładu brak, wynik to 65535. |

Wkład cechy *j* to jej wartość razy różnica obu wag na pozycji *j*. Przesunięcie nie jest cechą. Nawet przy remisie pojedyncza cecha może przemawiać za pierwszą klasą. Przy niejednoznacznym mapowaniu nie oznaczaj fragmentu zdania jako źródła tej cechy. Margines jest liczbą punktów. W [czacie](czat12.md) podpowiedź wymaga decyzji użytkownika.

**Zakres.** Jedna warstwa liniowa o 1–256 cechach i 2–256 klasach w formacie klasyfikatora AIM. Wagi i przesunięcia zapisane w float32 muszą mieć wartości całkowite od −32767 do 32767. Indeksy od 0 do 255 są zarezerwowane dla zwykłych cech. Wymagamy zgodnego rozmiaru wektora bajtów i jawnego `policy suggest`. Podanie wyniku modelu jako argumentu do `immutable fn` jest błędem. Próg akceptacji i decyzje zapisu należą do aplikacji. Użycie `emit` z etykietą zwraca bajt, samo nie wykonuje działania.

Kompilator sprawdza górne i dolne granice sum oraz marginesu przed wykonaniem. Obie operacje korzystają z planu ramki do 4096 węzłów. Rzadkie kolumny o tym samym wkładzie we wszystkich klasach pomijamy przy wyborze cechy. Duży gęsty adapter może przekroczyć budżet mimo zgodnych wymiarów. Zacznij od `aim check`.

## 12.0 • Zgodność reguł

```text
record Decision { votes:[u8;3] }
frame q: Decision output 2 {
    let a = agree(q.votes)
    emit a.state
    emit a.value
}
```

Podaj od 1 do 256 głosów w tablicy bajtów. Wartość 255 pomija nieaktywną regułę. 0 jest zwykłą odpowiedzią.

| Wejście | Stan i wartość | Decyzja |
|---|---|---|
| 255 255 255 | 0 255 | Brak reguły, która nadal pasuje. Sprawdź sprzeczność. |
| 0 255 0 | 1 0 | Pozostałe reguły zgodnie wybrały 0. |
| 2 1 255 | 2 255 | Pytanie wymaga doprecyzowania. |

Wynik jednomyślny może być błędny, jeżeli właściwej reguły nie ma w rodzinie. Zobacz [aim agree](reguly12.md) z większą rodziną, ćwiczenie [Dodane naprawdę?](https://grzegorz2047.pl/aim-language/nauka.html#lista) i [testy kompilatora](../tests/test_probe12.py). W przykładach `probe` i `agree` tworzą nazwany wynik w `let` wewnątrz `frame`. Typ wyniku ma tylko wymienione pola. W `decide` i wewnątrz `immutable fn` te deklaracje są niedostępne.
