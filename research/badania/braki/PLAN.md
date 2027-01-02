# Czego brakuje w AIM, żeby łatwiej zapisywać sieci

Stan na 1 stycznia 2027 r., AIM `main` f90c553. To plan, bez kodu. Dotyczy zwykłych programów `net`, czyli tych do czytania i zmieniania.

## Najważniejszy wniosek

**Najczęściej nie brakuje działań, tylko miejsca na kilka wejść i wyjść oraz sposobu na podanie długości.** Brak `Slice` czy splotu widać dopiero potem.

Sprawdziliśmy to na sieciach, które już były na dysku:

| Próba | Wynik |
|---|---|
| 9 małych sieci z laboratorium, obecny AIM | przyjmuje **2** |
| te same po wpisaniu długości | **5** |
| te same po wpisaniu długości i rozdzieleniu wyjść na osobne sieci | **8** |
| ostatnia | potrzebuje jednego nowego działania, `LpNormalization` |

Przy każdym kroku wynik ONNX Runtime na jednej losowej próbce był taki sam co do bitu jak w oryginale, a `aim convert` potwierdził zgodność bitową na swoich 16 próbach.

Dalej 15 grafów dużych modeli językowych:

- **Wszystkie 15** mają kilka wejść, kilka wyjść i zmienną długość.
- AIM zna nazwy od 42% do 93% ich działań. To nie znaczy, że przyjmie tyle samo, bo liczą się też ich ustawienia.
- Najczęściej brakuje: odczytu rozmiaru (`Shape`, 15 sieci), gotowej uwagi Microsoftu (`GroupQueryAttention`, 13), normowania (`SimplifiedLayerNormalization`, 12) i wycinania (`Slice`, 9).

Dziewięć małych sieci z jednego laboratorium to nie jest próba reprezentatywna. Kierunek jest wyraźny, dokładne proporcje mogą być inne.

## Co zrobić, w tej kolejności

### 1. Ustalanie długości przy konwersji

```sh
aim convert model.onnx --dim seq_len=32 -o siec.aim
```

- **Po co:** sieć eksportowana „dla dowolnej długości” jest dziś odrzucana. Po podaniu liczby AIM sam policzy wszystko, co zależy tylko od rozmiaru, i zapisze jako stałe. W TinyASR znika tak ponad 600 działań.
- **Język się nie zmienia.** Program dotyczy jednej długości.
- **Najważniejsza kontrola:** `verify` porównuje z oryginałem uruchomionym na tej samej długości, a nie z plikiem przerobionym po drodze.
- **Do rozstrzygnięcia:** jak wskazać wymiar bez nazwy, na przykład `--dim features:0=1`. Dwie z dziewięciu sieci takiego używają.
- Wielkość: średnia.

### 2. Kilka wyjść, potem kilka wejść

```
net krok(slowo: [f32; 1, 64], pamiec: [f32; 1, 512]) -> (wynik: [f32; 1, 64], pamiec2: [f32; 1, 512]) {
    ...
    return wynik, pamiec2
}
```

- **Po co:** sieć z pamięcią oddaje wynik i nowy stan, a sieć NPC od razu trzy decyzje. Dziś trzeba sklejać wszystko w jeden wektor albo budować osobną sieć na każde wyjście.
- **Dwa osobne PR.** Najpierw wyjścia, bo są prostsze i odblokowują trzy z dziewięciu sieci. Wejścia zmieniają też próby w `verify`, `--cases` i `aim run`.
- **Najważniejsza kontrola:** błąd tylko w ostatnim wyjściu i dwa zamienione wyjścia o tym samym kształcie muszą zostać wykryte.
- Wielkość: duża.

### 3. Krótszy zapis tych samych obliczeń

Dziś:

```
let od_progu = x - prog
let powyzej = relu(od_progu)
let spadek = x * nachylenie
```

Mogłoby być:

```
let spadek = x * 0.08
let powyzej = relu(x - 4)
```

Trzy osobne ułatwienia:

| Ułatwienie | Dziś |
|---|---|
| liczba wpisana wprost | trzeba pisać `let p = vector_f32(values=[0.08])` albo trzymać ją w pliku wag |
| działanie w działaniu, `relu(x - 4)` | każde działanie w osobnym wierszu |
| litera zamiast rozmiaru w `fn`, `[f32; 46, D]` | osobna kopia funkcji na każdy rozmiar |

- **Po co:** to czysta czytelność. W pierwszej warstwie TinyASR ta sama funkcja wygładzająca jest zapisana cztery razy, a 28 z 79 wag to zwykłe numery kolumn, rozmiary i stałe.
- **Szacunek:** ten program ma 292 wiersze kodu, a razem z punktem 4 mógłby mieć około 200. Tego nie sprawdzono.
- **Najważniejsza kontrola:** krótki i długi zapis budują ten sam plik ONNX, bajt w bajt. Liczby w kodzie muszą dać dokładnie te same bity co w wagach.
- **Pułapka:** liczba z kodu nie może dodawać osobnego działania. `vector_f32` tak robi i `aim verify` zgłasza wtedy inną budowę niż w oryginale. Liczba powinna trafić do pliku ONNX jako zwykła stała, tak jak waga.
- Wielkość: średnia. Zmienia tylko czytanie programu.

### 4. Wycinanie, dzielenie i dopełnianie (`Slice`, `Split`, `Pad`)

- **Po co:** dziś trzeba podać tablicę numerów kolumn. W warstwie TinyASR najdłuższa ma 4186 pozycji i służy tylko do pominięcia pierwszych 45.
- Przynajmniej jedno z nich jest w 9 z 15 dużych sieci. W TinyASR występują razem 183 razy.
- `Split` ma kilka wyników, więc potrzebuje zapisu `let (a, b) = …`. Lepiej zrobić go po punkcie 2.
- Wielkość: mała dla `Slice` i `Pad`, średnia dla `Split`.

### 5. Normowanie i wygładzanie (`LayerNormalization`, `RMS`, `Gelu`)

- **Po co:** bez nich nie da się czytelnie zapisać małego modelu językowego. Złożenie ich z mnożeń i pierwiastków może dać inne ostatnie bity niż gotowe działanie, dlatego potrzebne są osobne nazwy.
- Wielkość: mała na każde działanie. Najpierw trzeba sprawdzić wersje ONNX, bo część istnieje tylko w nowszych.

### 6. Splot jako zwykłe działanie

- **Po co:** obraz i dźwięk. Splot już działa, ale tylko jako osobny plik i nie można go użyć w `fn`.
- To obejście jest znośne, dlatego punkt jest dalej. Kontrola wymiarów splotu już w AIM jest.
- Wielkość: średnia.

## Na razie nie polecam

- **Pętli i zmiennej długości w jednej sieci.** Znika wtedy zasada, że z góry znamy liczbę działań i rozmiary, a na niej opierają się kontrole AIM. Pętlę może prowadzić zwykły program.
- **Działań Microsoftu w `net`**, na przykład `GroupQueryAttention`. To gotowe, zamknięte klocki, więc program nie stałby się czytelniejszy. Duże modele obsługuje już `net multi`.
- **Wag 4-bitowych w `net`.** Wynik zależy od sposobu zaokrąglania. To osobny temat badań.

## A dlaczego nie użyć `net multi`

Tryb `net multi` ma już kilka wejść i wyjść, zmienną długość, funkcje dla różnych rozmiarów oraz `Slice`, `Split` i splot. Jego kontrola obejmuje jednak budowę programu, a nie wyniki obliczeń, a działania mają nazwy z ONNX. Ten plan przenosi najbardziej potrzebne rzeczy do `net`, gdzie AIM porównuje też bity wyników.

## Kiedy zacząć

Punkty 1–4 zmieniają te same pliki co warunek „jeśli” (`convert.py`, `syntax.py`, `build.py`, `verify.py`). **Kod ma sens dopiero po scaleniu PR z „jeśli”.**

Jeden punkt to jeden PR. Punkt 1 polecam na początek: nie zmienia języka, a w tej próbie od razu podniósł wynik z 2 do 5 sieci.

## Skąd są liczby

- `licz.py` czyta grafy i liczy działania, bez uruchamiania. Wynik jest w `wynik.json`.
- `ustal.py` wpisuje długość, rozdziela wyjścia i porównuje bity na jednej losowej próbce. Oryginałów nie zmienia.
- Odmowy potwierdzono małymi programami na `main`: liczba w działaniu, działanie w działaniu, litera w rozmiarze, dwa wejścia, dwa wyjścia, `slice`, `split`, pętla.
- Liczby o TinyASR pochodzą z raportu na gałęzi `claude/tinyasr-wglad`.
