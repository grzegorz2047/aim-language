# Czy model AIM może obliczyć swoje następne wagi?

**Tak, w tym doświadczeniu proponuje trzy liczby.** Magazyn pakuje paczki zwykłe, kruche i prezentowe. Program ma oszacować czas całego zamówienia. Dla każdej kategorii początkowo zakłada dwie minuty za sztukę. Kiedy po wykonaniu zadania podasz rzeczywisty czas, ten sam graf obliczy proponowane współczynniki na kolejny raz.

Eksperyment działa na AIM 11.0.1. Każdy model jest zwykłym programem AIM w otwartych wagach. Propozycję oblicza model. Python odpowiada za listę fikcyjnych pomiarów, kompilację wersji, porównanie i wybór kolejnej. Program nie nadpisuje uruchomionego pliku. To próba mechanizmu dla [planu 13.0](plan-13.0.md).

## Jedna poprawka w przeglądarce

1. Otwórz [Playground](https://grzegorz2047.pl/aim-language/playground.html#hello.aim). Wklej poniższy kod zamiast powitania. Przełącz dane wejściowe na **Bajty**.
2. Wpisz `0 3 0 0 0` i wybierz **Kompiluj i uruchom**. Wynik `6 2 2 2` oznacza sześć minut za trzy kruche paczki oraz niezmienione trzy czasy jednostkowe.
3. Zmień dane na `0 3 0 9 1` i wybierz **Uruchom ponownie**. Pomiar wyniósł dziewięć minut, a ostatni bajt pozwala obliczyć poprawkę. Otrzymasz `6 2 3 2`. Pierwsza liczba nadal pokazuje pierwotną prognozę. Ostatnie trzy to propozycja dla kolejnej wersji.
4. Powtórz pierwszy wiersz. Zobaczysz znowu `6 2 2 2`. Samo obliczenie propozycji niczego nie zapisuje. Poniższy skrypt potrafi przeprowadzić wszystkie kolejne kroki.

```text
record Order { a: u8, b: u8, c: u8, observed: u8, learn: u8 }
frame job: Order output 4 {
    let a = job.a % 7
    let b = job.b % 7
    let c = job.c % 7
    let count = a + b + c
    let eta = 2 * a + 2 * b + 2 * c
    let valid = job.a <= 6 && job.b <= 6 && job.c <= 6 && count > 0 && job.learn <= 1 &&
        ((job.learn == 0 && job.observed == 0) ||
         (job.learn == 1 && job.observed >= count && job.observed <= count * 9))
    let inc = job.learn == 1 && 2 * job.observed > 2 * eta + count
    let dec = job.learn == 1 && 2 * job.observed + count < 2 * eta
    if valid {
        emit eta
        if a > 0 && inc { emit 3 } else {
            if a > 0 && dec { emit 1 } else { emit 2 }
        }
        if b > 0 && inc { emit 3 } else {
            if b > 0 && dec { emit 1 } else { emit 2 }
        }
        if c > 0 && inc { emit 3 } else {
            if c > 0 && dec { emit 1 } else { emit 2 }
        }
    }
}
```

Dopuszczalne jest od zera do sześciu paczek każdego rodzaju. Co najmniej jedna jest wymagana. Pomiar ma wynosić od jednej do dziewięciu minut na sztukę średnio. Błędne dane dają długość wyjścia zero. Ostatni bajt to przełącznik próby. W prawdziwej aplikacji same dane z dokumentu nie mogą udzielić uprawnień.

## Trzy kolejne modele na komputerze

Po [instalacji](cli.md) w katalogu repozytorium wykonaj polecenia. Wybierz wcześniej nieistniejący katalog wyjściowy.

```sh
python examples/roadmap13/paczki.py --out dist/paczki
python aim.py verify dist/paczki/N3.aim --bytes 0 3 0 0 0 --json
python -m unittest tests.test_roadmap13_paczki
```

[Skrypt](../examples/roadmap13/paczki.py) zapisze cztery wersje N0–N3 jako źródło, SafeTensors i ONNX oraz jeden `report.json`. W wersji N3 spodziewaj się czterech bajtów `9 2 3 4`. Możesz też otworzyć każdy plik `.aim` w Playground. Rekordy nie wymagają zewnętrznych wag.

Przy pomiarze model zwiększa albo zmniejsza czas o minutę dla wszystkich rodzajów obecnych w zamówieniu. Zmienia parametry wyłącznie wtedy, gdy bezwzględny błąd przekracza połowę liczby paczek. Każdy parametr musi pozostać w granicach 1–9. Kompilator umieszcza liczby w kolejnym grafie. Nowa wersja musi zmniejszyć łączny błąd na 60 ustalonych zamówieniach kontrolnych, a przy tym nie może pogorszyć żadnego z nich ani dodać fałszywej obietnicy wykonania w 15 minut.

| Pomiar | Propozycja | Suma błędów na 60 kontrolach, min | Pogorszone | Decyzja symulatora |
|---|---|---:|---:|---|
| 1 zwykła i 3 kruche, 11 min | 3, 3, 2 | 305 → 168 | 6 | Odrzuć |
| 3 kruche, 9 min | 2, 3, 2 | 305 → 215 | 0 | Zapisz N1 |
| 2 prezentowe, 8 min | 2, 3, 3 | 215 → 121 | 0 | Zapisz N2 |
| 5 prezentowych, 20 min | 2, 3, 4 | 121 → 27 | 0 | Zapisz N3 |

Pierwszy pomiar był prawidłowy. Zawierał dwa rodzaje paczek i nie mówił, który z nich zajmuje więcej czasu. Model podniósł oba współczynniki. Właśnie dlatego w 13.0 warto, aby po odrzuceniu zmiany umiał poprosić o **pomiar tylko jednego rodzaju**.

## Co dało się wykazać

Symulator zna prawdziwą regułę. Czasy jednostkowe wynoszą 2, 3 i 4 minuty. Przy zamówieniu obejmującym wszystkie rodzaje doliczamy dodatkową minutę. Model ma tylko trzy współczynniki i nie potrafi wyrazić tej ostatniej zależności.

Sprawdziliśmy wszystkie 342 niepuste kombinacje. Cztery służą do nauki, 60 do wybierania wersji, a pozostałe 278 do osobnego porównania większych zamówień. Ten ostatni zestaw nie uczestniczy w decyzji o przyjęciu. Wszystkie rekordy pochodzą z jednego symulatora.

| Model | Średni błąd bezwzględny na 278 zamówieniach, min | Maksymalny błąd, min | Dokładne prognozy |
|---|---:|---:|---:|
| N0 | 10,712 | 19 | 3 |
| N1 | 7,356 | 13 | 33 |
| N2 | 4,018 | 7 | 33 |
| N3 | 0,680 | 1 | 89 |
| Proste dzielenie czasu przez liczbę sztuk | 0,680 | 1 | 89 |

Proste dzielenie korzysta z pierwszego pomiaru jednorodnej partii danego rodzaju i zachowuje wartość początkową dla pozostałych. Osiąga taki sam wynik mniejszym nakładem. Wykazaliśmy przekazywanie propozycji między pokoleniami w dwóch formatach i odrzucenie szkodliwej zmiany. Nie wykazaliśmy przewagi nad prostą metodą ani jakości na prawdziwych zamówieniach.

## Czy zdążę w 15 minut?

Wynik biznesowy zależy od progu. Pole `comparison` w raporcie pokazuje różnicę między N0 i N3 na wszystkich **342** niepustych zamówieniach, łącznie z uczącymi i kontrolnymi. To pełny opis zachowania w tej dziedzinie, osobny od poprzedniego pomiaru. Zmienia się 336 prognoz, lecz tylko 64 odpowiedzi na pytanie o termin.

Nadal są trzy fałszywe obietnice. Dla kombinacji `1 3 1`, `2 1 2` i `4 1 1` model szacuje 15 minut, a symulator wymaga 16. To wskazówka dla następnego projektu. Można wyróżnić w rekordzie jednoczesne wystąpienie trzech rodzajów i sprawdzić, czy warto dodać czwarty współczynnik. Na tym etapie nie należy obiecywać dotrzymania terminu na podstawie samego oszacowania.

**Kontrprzykład Antigravity.** Osobno startujemy z `2, 4, 5`. Jedna krucha i jedna prezentowa zajęły 7 minut. Propozycja `2, 3, 4` zmniejsza sumę błędów ze 157 do 27 minut. Na żadnej z 60 kontroli błąd czasu nie rośnie. Mimo to dwa zamówienia po raz pierwszy dostają obietnicę 15 minut, choć potrzebują 16. Dla tej wersji początkowej odrzucamy zmianę. Zobacz `deadline_counterexample` w raporcie. W głównej próbie zaczynamy od niższych czasów i te błędy są już obecne w N0.

[Testy](../tests/test_roadmap13_paczki.py) sprawdzają także usunięcie pomiaru. Bez drugiego wpisu ponowne odtworzenie da `2, 2, 4`, a skompilowane pliki muszą być identyczne z bezpośrednią budową tej wersji. To działa, bo pomiary są niezależne. Gdyby powstały na podstawie poprzedniego modelu, należałoby również wycofać lub ponownie zweryfikować zależne dane.
