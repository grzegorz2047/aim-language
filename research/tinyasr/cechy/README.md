# Pierwszy etap TinyASR zapisany w AIM

**Udało się. Program AIM daje na 32 sygnałach dokładnie te same bity co fragment oryginalnego modelu.** Dotyczy to 1 sekundy dźwięku i tylko pierwszego etapu. Reszta modelu, czyli koder i dekoder, nie jest przepisana.

Program do czytania: [`cechy_dzwieku.aim`](cechy_dzwieku.aim). Warunki próby zapisano wcześniej w [`KRYTERIA.md`](KRYTERIA.md), a liczby są w [`wyniki.json`](wyniki.json) i [`dodatkowo.json`](dodatkowo.json).

## Co robi ten etap

Zamienia dźwięk na tabelę, którą dalej czyta sieć. Wiersz to okno 25 ms, kolejne okna zaczynają się co 10 ms. Kolumna to jedno z 80 pasm tonów. Liczba to logarytm mocy tego pasma w tym oknie, czyli mówi, jak głośne ono jest.

1. Dopisz na brzegach lustrzane odbicie nagrania, 120 próbek z przodu i 200 z tyłu.
2. Przyłóż 512 filtrów do każdego okna. To działanie nazywa się splotem.
3. Policz moc każdego z 256 tonów.
4. Zbierz tony w 80 pasm.
5. Ustaw najmniejszą dopuszczalną wartość i weź logarytm.

Nic w tym etapie nie jest wyuczone. Tablice odpowiadają znanym wzorom, ale skopiowano je z modelu, bo policzone od nowa mogłyby się różnić na ostatnich cyfrach.

## Wynik

| Pytanie | Odpowiedź |
|---|---|
| Oryginał (A) i wersja przygotowana dla AIM (B) | te same bity |
| Wersja przygotowana (B) i zbudowana z AIM (C) | te same bity |
| Wyniki pośrednie A i B | te same po każdym działaniu |
| `aim verify` | brak różnic, 32 sygnały i 16 prób automatycznych |
| NaN lub nieskończoność | brak |
| Ustawienia ONNX Runtime | zgodność bez optymalizacji i z nimi, na 1 i 4 wątkach. Same ustawienia też nie zmieniły wyniku |
| Konwersja przy domyślnych limitach | 0,43 s, szczyt pamięci 105 MiB (mediana czasu i największa pamięć z 3 prób) |
| Budowanie | 0,40 s, 96 MiB (1 próba) |

Oryginalny fragment ma 16 działań, program AIM 17, bo jeden podział tabeli zapisano jako dwa wybory kolumn. Z tych 17 działań 16 jest zapisanych wprost. Splot zostaje jako osobny mały plik ONNX, który program wywołuje przez `graph`.

Po poznaniu wyniku dodano dwa sprawdzenia, też bez różnic: program porównano z całym oryginalnym modelem, a nie tylko z wyciętym fragmentem, i uruchomiono go poleceniem `aim run` na 8 sygnałach. Potem poprawiono jeszcze jeden komentarz w programie i całą próbę powtórzono. Kryteria i sygnały zostały bez zmian.

## Czy próba wykryłaby błąd

Wszystkie pięć celowych błędów zostało wykrytych, także przez `aim verify`.

| Błąd | Sygnały z innym wynikiem |
|---|---:|
| jedna waga filtra zmieniona o najmniejszy krok | 3 z 32 |
| okno przesunięte o jedną próbkę | 27 z 32 |
| zamienione pasma 10 i 11 | 27 z 32 |
| dolna granica 10⁻⁷ zamiast 1,19·10⁻⁷ | 23 z 32 |
| odbicie początku przesunięte o próbkę | 26 z 32 |

**Są jednak zmiany, których te sygnały nie wykryją.** Ze 100 losowych wag filtrów zmienionych po jednej o najmniejszy krok 85 zmieniło wynik, a 15 nie. Dziewięć zginęło w zaokrągleniach. Sześć dotyczyło filtrów, których wyniku model i tak nie używa: 13 z 256 tonów nie należy do żadnego pasma.

## Czego to nie dowodzi

- **Każdego możliwego dźwięku.** Sprawdzono 32 sygnały. Pięć z nich (cisza, dwie stałe wartości i dwa bardzo ciche szumy) daje w całej tabeli tylko dolną granicę, więc sprawdza głównie ten jeden krok. We wszystkich 32 tabelach dolna granica zajmuje 37% miejsc.
- **Innych długości.** Program przyjmuje dokładnie 16 000 próbek.
- **Innych komputerów.** Sprawdzono jeden procesor Intel Xeon w chmurze. Na innym procesorze skróty wyników mogą być inne, ale A, B i C nadal powinny się zgadzać między sobą. To przypuszczenie do sprawdzenia. Osobna sesja zgłosiła, że na Windows z ONNX Runtime 1.32 wyszedł ten sam program, zgodne bity i te same liczby wykrytych błędów. Użyła tablic policzonych ze wzorów, więc potwierdza to przepisanie, a nie prawdziwe wagi. Plików z tamtej próby tutaj nie ma.
- **Innego silnika.** A, B i C liczy ten sam ONNX Runtime 1.29.0. Próba sprawdza przepisanie, a nie sam ONNX Runtime.

## Jak powtórzyć

Potrzebny jest plik `pl-cs-sk/onnx/model.onnx` z Hugging Face `onnx-community/TinyASR-ONNX` oraz `numpy` 2.5.3, `onnx` 1.24.0, `onnxruntime` 1.29.0 i `safetensors` 0.8.0. Uruchom w katalogu repozytorium.

```bash
python research/tinyasr/cechy/przygotuj.py model.onnx NOWY_KATALOG
```

```bash
python research/tinyasr/cechy/sprawdz.py porownaj NOWY_KATALOG wynik.json
```

```bash
python research/tinyasr/cechy/dodatkowo.py model.onnx NOWY_KATALOG dodatkowo.json
```

NOWY_KATALOG wskaż poza repozytorium, bo trafią do niego wagi. W drugim poleceniu kod wyjścia 0 oznacza spełnione warunki. Skrypt `sprawdz.py` porównuje też nowy program z zapisanym w repozytorium.

Wag nie ma w repozytorium, dlatego sam plik `.aim` się nie uruchomi. Pierwszy skrypt tworzy obok niego brakujące pliki. SHA-256 tablic i plików są w `wyniki.json`, dział `preparation`, a 32 wyników w dziale `output_sha256`.
