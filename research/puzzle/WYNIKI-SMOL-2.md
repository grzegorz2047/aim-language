# Puzzle · Druga runda na SmolLM2-135M

**Nowy opis działa także na zwykłym tekście: wyjaśnia 88% działania obwodu zamiast 42%.** Spełnia wszystkie warunki dotyczące opisu, także te zaostrzone. Cała próba formalnie nadal nie jest zaliczona, bo jeden warunek dotyczący samego obwodu (K3) nie przeszedł o 0,02 punktu procentowego.

## Reguła, która zadziałała

Głowice są te same co w [pierwszej rundzie](WYNIKI-SMOL.md). Opis klocka A się nie zmienił: patrz na poprzednie słowo. Klocek B (głowice 17/3, 18/6 i 18/7) ma nową regułę:

1. Znajdź miejsce, przed którym stało to samo co teraz. Im więcej słów z rzędu się zgadza, tym lepiej. Sprawdzaj najwyżej 4 słowa.
2. Skieruj tam połowę uwagi, a drugą połowę na początek tekstu.
3. Jeśli bieżące słowo jest pospolite, jak `the` albo przecinek, wymagaj co najmniej 2 zgodnych słów.
4. Jeśli nie ma dobrego miejsca, patrz tylko na początek tekstu.

Pierwsza reguła mówiła tylko, **gdzie** patrzeć. Nowa mówi też, **kiedy** ufać powtórzeniu.

## Wynik według zamrożonych kryteriów

W nawiasach jest 95-procentowy przedział niepewności. [Kryteria zapisane przed pomiarem](KRYTERIA-2.md)

| Kryterium | Wynik | Próg | Ocena |
|---|---|---|---|
| **K0. Model umie zadanie** | Zysk 9,13 nata (8,76–9,47) | co najmniej 1 | ✅ |
| **K1. Obwód jest ważny** | Wyłączenie zabiera 59% zysku (58–60%) i szkodzi bardziej niż 100 ze 100 losowych zestawów | co najmniej 20% i 99 ze 100 | ✅ |
| **K2. Klocki są połączone** | Przecięcie daje 144% szkody z wyłączenia B (142–146%), więcej niż dla 8 z 8 innych głowic | co najmniej 50% i 99% prób | ✅ |
| **K3. Dopiero razem tworzą obraz** | Samo A naprawia 24,2% szkody (23,4–**25,02%**), samo B nic | górny koniec najwyżej 25% | ❌ o 0,02 p.p. |
| **K4a. Obwód, ciągi** | Opis wyjaśnia 103% (101–105%) | co najmniej 80% | ✅ |
| **K4b. Obwód, zwykły tekst** | Opis wyjaśnia 88% (87–90%) | co najmniej 50% | ✅ |
| **K4c. Samo B, zwykły tekst** | Opis wyjaśnia 73% (69–77%) | co najmniej 50% | ✅ |
| **K4d. Wierność B, zwykły tekst** | Opis usuwa 67% rozbieżności z modelem (62–70%) | co najmniej 50% | ✅ |
| **K4e. Kontrole** | Lepszy od zera, średniej, cudzego wzoru i starej reguły | lepszy od każdej | ✅ |
| **K5. Model się nie zmienił** | Identyczne bity dla 256 z 256 tekstów | 100% | ✅ |

## Co się poprawiło

Zwykły tekst, dodatkowy błąd w natach. Im mniej, tym lepiej. Obie reguły zmierzono na tych samych nowych tekstach.

| Głowice B | Dodatkowy błąd |
|---|---:|
| Nowa reguła | **0,031** |
| Wyłączone | 0,115 |
| Stara reguła | 0,151 |

Stara reguła szkodziła bardziej niż wyłączenie głowic. Nowa zmniejsza błąd starej prawie pięć razy.

Na powtórzonych ciągach stara reguła przewiduje lepiej od nowej, a nawet od samego modelu. Nowa jest za to wierniejsza: jej rozbieżność z modelem wynosi 0,18 zamiast 0,55.

## Dlaczego K3 nie przeszło

Po wyłączeniu całego obwodu przywrócenie samego klocka A naprawia prawie jedną czwartą szkody. Może to oznaczać, że z notatki A korzystają też inne głowice, których nie włączyliśmy do obwodu. W pierwszej rundzie kilka głowic z warstw 20–24 również patrzyło na słowa po wcześniejszych wystąpieniach. Tego wyjaśnienia jeszcze nie sprawdziliśmy.

Wynik jest praktycznie na progu w obu rundach: 23,9% i 24,2%. Nie powtarzamy pomiaru do skutku i nie zmieniamy progu.

## Ograniczenia

- Opis nie jest pełny. Na zwykłym tekście brakuje około jednej czwartej działania klocka B.
- Reguła powstała i została sprawdzona na angielskiej Wikipedii. Innych rodzajów tekstu i języka polskiego nie badaliśmy.
- Lista 50 pospolitych tokenów pasuje tylko do słownika SmolLM2 i pochodzi z artykułów Wikipedii. Dla innego modelu trzeba ułożyć ją tak samo na jego tokenach.
- Kryteria podają 23 porównane warianty reguły. Po ponownym przeliczeniu było ich 21, a do tego 3 długości porównywania wstecz.
- W trakcie pomiaru uruchomił się ponownie kontener w chmurze. Dwie brakujące części zwykłego tekstu policzono od nowa tym samym kodem, przed obejrzeniem jakichkolwiek wyników.
- Obliczenia wykonano w chmurze na 4 rdzeniach CPU, z ONNX Runtime 1.29.0. Laptopa nie sprawdzano.

## Co dalej

Według [planu](PLAN.md) do LFM3 przechodzimy dopiero po spełnieniu wszystkich kryteriów, więc potrzebna jest świadoma decyzja. **Proponuję wyjątek i przejście do LFM3-1.7B.** Najważniejsze pytanie, czy obwód da się czytelnie opisać, ma już dobrą odpowiedź. Większą niewiadomą jest teraz to, czy ten sam obwód istnieje w innym modelu. K3 zostaje niezaliczone, a w LFM3 obowiązują te same progi.

Pobranie LFM3 to 3,46 GB wag i 18 MB słownika. Wymaga osobnej zgody.

## Powtórzenie

`MODEL` i `WIKI` jak w pierwszej rundzie, a w `WIKI` dodatkowo `train.parquet`. Katalog `r2` musi istnieć. Części `ciagi` i `tekst` mają numery od 0 do 3, a `losowe` 0 i 1.

```sh
python research/puzzle/runda2.py licz MODEL WIKI r2 tekst 0
python research/puzzle/runda2.py podsumuj r2 r2/wynik.json
python research/puzzle/opis.py buduj smol2 indukcja2
python research/puzzle/opis.py sprawdz smol2 MODEL WIKI r2/k5.json indukcja2
```

`smol2` to nowy katalog z kopią plików `smol.aim`, `smol.aimdata` i `wagi.bin` z pierwszej rundy. Reguły w AIM: [indukcja2.aim](aim/indukcja2.aim). Surowe liczby: [runda2.json](wyniki/runda2.json) i [runda2-k5.json](wyniki/runda2-k5.json).
