# Puzzle · Wyniki trzeciej rundy

**Poprawiony opis przeszedł wszystkie warunki w obu modelach, także na zwykłym tekście w LFM3.** To jedna postać reguły B, ale każda głowica ma w niej trzy własne liczby. Reguła z tymi samymi liczbami dla wszystkich głowic nie wystarczała już na tekstach roboczych.

## Wynik według zamrożonych kryteriów

W nawiasach jest 95-procentowy przedział niepewności, a ocenia się jego mniej korzystny koniec. [Kryteria zapisane przed pomiarem](KRYTERIA-3.md)

| Kryterium | SmolLM2-135M | LFM3-1.7B | Próg | Ocena |
|---|---|---|---|---|
| **K4a. Obwód, ciągi** | 98% (97–100%) | 99% (99–99%) | co najmniej 80% | ✅ |
| **K4b. Obwód, zwykły tekst** | 94% (93–95%) | 72% (69–76%) | co najmniej 50% | ✅ |
| **K4c. Samo B, zwykły tekst** | 84% (81–87%) | 70% (66–73%) | co najmniej 50% | ✅ |
| **K4d. Wierność B, zwykły tekst** | 77% (75–79%) | 65% (63–68%) | co najmniej 50% | ✅ |
| **K4e. Kontrole** | lepszy od każdej | lepszy od każdej | lepszy od zera, średniej i cudzego wzoru | ✅ |
| **K4f. Stara reguła B, zwykły tekst** | lepsza o 0,010 nata (0,006–0,013) | lepsza o 0,037 nata (0,031–0,044) | lepsza | ✅ |
| **K5. Model się nie zmienił** | identyczne bity, 352 z 352 tekstów | identyczne bity, 352 z 352 tekstów | 100% | ✅ |

K4a–K4d mówią, jaką część szkody po wyłączeniu klocków naprawia opis. Każdy model sprawdziliśmy na 128 ciągach i 224 fragmentach ze 115 artykułów, których wcześniej nie używaliśmy.

**Próba dla całego obwodu SmolLM2 nadal nie jest zaliczona**, bo warunku K3 z drugiej rundy ta runda nie dotyczy. W LFM3 K0–K3 przeszły wcześniej, więc tam spełnione są teraz wszystkie warunki.

## Co zmieniło się w LFM3

Na zwykłym tekście wyłączenie głowic B kosztuje 0,126 nata. Ze starą regułą zostaje 0,076 nata szkody, a z nową 0,038. Porównanie jest na tych samych nowych tekstach.

Pomogły dwie rzeczy. Punkty rosną z każdym kolejnym zgodnym słowem, a głowica 22/14 patrzy też na nazwy i kawałki rzadszych słów, nawet gdy nic się nie powtarza.

## Wynik każdej głowicy na zwykłym tekście

To informacja, a nie warunek.

| Głowica | Naprawiona szkoda | Usunięta rozbieżność z modelem |
|---|---:|---:|
| SmolLM2 17/3 | 70% (65–77%) | 56% (53–58%) |
| SmolLM2 18/6 | 88% (79–100%) | 64% (60–67%) |
| SmolLM2 18/7 | nie da się ocenić | 15% (3–25%) |
| LFM3 14/5 | 92% (87–96%) | 79% (75–83%) |
| LFM3 22/14 | 48% (44–53%) | 45% (42–47%) |

- **LFM3 22/14 jest opisana najwyżej w połowie.** Sama nie przeszłaby progu 50%. Z nią wiąże się prawie cała szkoda, która została w LFM3: 0,035 z 0,038 nata.
- **SmolLM2 18/7** prawie nic nie robi na zwykłym tekście. Jej wyłączenie kosztuje 0,0006 nata, więc procent szkody nic tu nie znaczy.

## Ograniczenia

- Regułę dopasowano do tych dwóch modeli: 18 liczb i dwie listy słów. **Nie wiadomo jeszcze, czy ta postać pasuje do trzeciego modelu.**
- Na powtórzonych ciągach w SmolLM2 stara reguła daje niższy błąd zgadywania, o 0,29 nata. Zgaduje jednak nawet lepiej niż sam model, czyli mniej wiernie go opisuje. Rozbieżność z modelem to 0,18 nata dla starej i 0,14 dla nowej.
- W LFM3 splot zawsze bierze poprzednie słowo. K4a i K4b mierzą tam w praktyce regułę B, a uczciwszą miarą są K4c i K4d.
- K5 w SmolLM2 obejmuje cały model, a w LFM3 tylko warstwy 13–22, w których leży obwód. Wzory w AIM i w NumPy są w obu modelach identyczne.
- Zbadaliśmy tylko angielską Wikipedię i losowe ciągi. Liczyliśmy w chmurze na 4 rdzeniach CPU. Laptopa nie sprawdzano.
- Pomiar trwał prawie 2 godziny i program w tle zatrzymał limit czasu, gdy wszystkie wyniki K4 były już zapisane. Nic nie liczyliśmy drugi raz, a K5 uruchomiliśmy osobno od początku.

## Co dalej

**Proponuję Nanbeige4.3-3B.** Postać reguły zostaje bez zmian, a trzy liczby na głowicę dobieramy na tekstach roboczych. Jeśli przejdzie, przed K2 Horizon zapisujemy przewidywanie. Pobranie wag Nanbeige wymaga osobnej zgody.

## Powtórzenie

`MODEL` i `WIKI` jak w poprzednich rundach, a `r3` to istniejący katalog na wyniki. Programy AIM bez opisu powstają tak jak w drugiej rundzie (`aim-smol`) i w badaniu LFM3 (`aim-lfm`). Dla `lfm` powtórz te same polecenia z nazwą `lfm`.

```sh
python research/puzzle/runda3.py srednie smol MODEL WIKI r3
python research/puzzle/runda3.py licz smol MODEL WIKI r3
python research/puzzle/runda3.py podsumuj r3 r3/runda3.json
python research/puzzle/opis3.py tabele aim-smol smol
python research/puzzle/opis3.py buduj aim-smol smol
python research/puzzle/opis3.py sprawdz aim-smol smol MODEL WIKI r3 r3/k5-smol.json
```

`podsumuj` wymaga wyników obu modeli.

Opis w AIM: [indukcja3.aim](aim/indukcja3.aim). Surowe liczby: [runda3.json](wyniki/runda3.json), [runda3-k5-smol.json](wyniki/runda3-k5-smol.json) i [runda3-k5-lfm.json](wyniki/runda3-k5-lfm.json).
