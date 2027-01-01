# Kryteria dla `--dim`

Zapisane przed próbami końcowymi. Wyniki trafią do [RAPORT.md](RAPORT.md). Kryterium niespełnione zostaje
w raporcie jako niespełnione, a nie znika z tej listy.

Oznaczenia: **O** to nietknięty plik, **A** to O z wpisanymi wymiarami wejścia, **B** to A po policzeniu
tego, co zależy tylko od rozmiarów i stałych, **C** to program AIM.

## Sztuczne sieci

Każda na co najmniej trzech długościach, w tym 1. `convert` i `verify` kończą się kodem 0, a wynik
zmienia się z wejściem.

1. Zmienna liczba przykładów.
2. Zmienna długość.
3. Wymiar bez nazwy, wskazany numerem.
4. Ta sama nazwa w dwóch wymiarach.
5. `Reshape` z kształtem liczonym z wejścia.
6. Tabela położeń z długości (`Range`, `Sin`, `Cos`).
7. Indeks `Gather` w osobnym `Constant`.
8. `Shape(Relu(x))`, gdy `Relu` służy tylko do rozmiaru.
9. Przyjęta postać `If` z etapem 1 i z liczeniem w głównym grafie.

## Losowe sieci

Co najmniej 1000 sieci z generatora, z wymiarami losowymi i z działaniami na rozmiarach. Dla każdej
przyjętej C i A dają te same bity w zwykłych sesjach, liczone skryptem niezależnie od `verify`.
Generator podaje też liczbę odmów. Każda odmowa ma spodziewany powód.

## Celowe błędy

Każdy musi dać kod 1 albo 2 i żadnego pliku z `convert`.

1. Inna długość w `verify` niż w `convert`.
2. Zmieniona stała policzona z góry w gotowym programie.
3. Ta sama zła stała w B i C.
4. B, które gubi działanie niewidoczne w próbach (`Min` z granicą 1000).
5. Przesunięty zakres `Range`.
6. Zamienione dwie długości.
7. Wyłączanie nowych kontroli po kolei. Testy muszą zauważyć każde wyłączenie.

## Pułapki, każda jako test

1. Fałszywe `value_info` i fałszywy typ wyjścia: odmowa z nazwą tensora.
2. Stałe ułamkowe liczone na jednym wątku, a raport i dokumentacja mówią o wątkach.
3. Zapisane zero to nie brak wymiaru.
4. Sieć działająca tylko dla długości z eksportu: zrozumiały komunikat z nazwą działania.
5. Ogromne `Range`, `Expand`, `Tile`, `ConstantOfShape` i rozgłaszanie: odmowa przed obliczeniem, bez
   wzrostu pamięci procesu. Limity działają na A i na B. Nic nie jest uruchamiane przed kontrolą B.
6. Wymiar zależny od danych (`NonZero(x > 300)`): odmowa, także gdy potrzebny jest tylko rozmiar.

## Zgodność wstecz

Bez `--dim` na przykładach z repozytorium i losowych sieciach te same pliki bajt w bajt, te same raporty,
kody i komunikaty co w `main` = `66490044`. Jedyny wyjątek to uzupełniony komunikat o dynamicznym wejściu.
Pamięć i czas `convert` i `verify` bez `--dim` w granicach rozrzutu pomiaru.

## Pozostałe

- Cały zestaw testów AIM i testy dokumentacji. Nie przechodzą najwyżej te same testy co na `main`.
- Niezależny przegląd kodu. Każde potwierdzone fałszywe „zgodne” blokuje koniec pracy.

## Uzupełnienie po sprawdzeniu commita `f7757ef`

Dopisane w drugiej rundzie. Wcześniejsze punkty pozostają bez zmian.

- AIM odmawia z kodem 2, niezależnie od prób i z nazwą działania, gdy ONNX Runtime optymalizuje A inaczej niż
  program, na przykład nie zamienia na stałą czegoś, co program ma już policzone.
- Żadna przyjęta losowa sieć nie może dać innych bitów niż A w zwykłej sesji na co najmniej 200 dodatkowych
  losowych wejściach.
