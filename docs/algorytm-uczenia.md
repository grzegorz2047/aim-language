# AIM 2.6 • Jak działa korekta podczas wykonywania programu

Użyj `learn`, kiedy znasz poprawną klasę przykładu. Samo odczytanie predykcji nie zmienia wag. Jeżeli sieć wskazała poprawną klasę, AIM zachowuje dotychczasowe parametry, nawet gdy ocena była niska.

Po pomyłce zmieniają się wyłącznie wagi i przesunięcia dwóch klas w ostatniej warstwie. Kolejne wywołania tego samego modelu, także w zespole, od razu korzystają z korekty. Każdy strumień ma własną kopię tych parametrów. Otwierając nowy strumień lub wywołując `reset()`, wracasz do wag zapisanych w pliku programu.

## Przykład liczbowy

Przyjmijmy, że sieć ma jedno wejście o wartości 2 i trzy klasy o numerach 0, 1 i 2. Wszystkie wagi i przesunięcia na początku wynoszą zero. Przy remisie sieć wybiera najniższy indeks, czyli 0. Użytkownik podaje etykietę 2.

| Klasa | Waga po korekcie | Przesunięcie po korekcie | Wynik liniowy dla wejścia 2 |
|---:|---:|---:|---:|
| 0 | −0,2 | −0,1 | −0,5 |
| 1 | 0 | 0 | 0 |
| 2 | 0,2 | 0,1 | 0,5 |

Przy ponownym odczycie sieć wybiera klasę 2 z oceną 51%. Kolejna etykieta 2 dla tego wejścia pozostawi wagi bez zmian. Tę sytuację oraz uczenie w zespole sprawdzisz po [instalacji](cli.md) za pomocą `python -m unittest tests.test_learning_runtime`.

## Reguła aktualizacji

Wektor `x` obejmuje sygnały docierające do ostatniej warstwy. W modelu liniowym są to bajty wejściowe, a w sieci z warstwami ukrytymi są to wyjścia ostatniej funkcji ReLU. Dla ostatniej warstwy oznaczmy macierz wag przez `W`, a przesunięcia przez `b`. Niech `s = W @ x + b`, `k` będzie indeksem największego wyniku, a `y` poprawną klasą. Gdy `k ≠ y`, obowiązuje poniższa reguła.

```text
q = 1 + sum(x * x)
tau = min((1 + (s[k] - s[y])) / (2 * q), 8 / sqrt(q))
W[y] = W[y] + tau * x
b[y] = b[y] + tau
W[k] = W[k] - tau * x
b[k] = b[k] - tau
```

W przykładzie `tau = 1 / (2 × (1 + 4)) = 0,1`. Obliczenia korekty odbywają się w `float64`. Wyniki klasyfikacji liniowej i zapis parametrów używają `float32`. Przy bliskich wynikach klas różnice zaokrągleń mogą zmienić decyzję i przebieg następnych korekt.

## Co sprawdzić przed użyciem

Pojedyncza korekta ma długość co najwyżej 8 dla każdego wiersza wraz z przesunięciem, przed zaokrągleniem do float32. Ogranicza to wpływ pojedynczej pomyłki operatora. Kolejne błędne podpowiedzi nadal mogą zepsuć klasyfikator.

- Jedna korekta może zmieniać również predykcje dla innych wejść. Przy więcej niż dwóch klasach trzecia klasa może wyprzedzić obie skorygowane. Sprawdź rezultat na nowych próbkach i osobno na wcześniej poprawnie rozpoznawanych przykładach.
- Etykieta musi należeć do zakresu od zera do liczby klas pomniejszonej o jeden. Błędna etykieta podczas wykonania daje status 4. Po błędzie odrzuć wyniki i stan z tej porcji.
- W [strumieniu](strumienie.md) za częścią sterującą stanu znajdują się kolejno parametry uczonych modeli według ich indeksów. Dla każdego modelu najpierw zapisane są wiersze ostatniej macierzy wag, następnie wektor przesunięć. Jeśli warstwa ma D wejść i C klas, zajmuje dodatkowo `4 × C × (D + 1)` bajtów. Przy jednorazowym wykonaniu programu stan wygasa po zakończeniu.
