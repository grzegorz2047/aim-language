# Detektor zmiany barwy wskaźnika RGB

[Detektor](../examples/indicator/indicator.aim) odczytuje kolor lampki z próbek RGB. Zgłasza zmianę po trzecim zgodnym odczycie, więc krótki błysk lub pojedyncza błędna decyzja nie przełącza stanu. Dwie sieci rozpoznają barwę, a program pamięta dotychczasowe decyzje. Przykład służy wyłącznie do demonstracji i testów. Nie używaj go w systemach bezpieczeństwa ani do sterowania procesami krytycznymi.

## Wejście i komunikaty

Podaj surowy strumień ramek po trzy bajty [R, G, B], każdy od 0 do 255. Program wypisuje wiersze UTF-8 zakończone znakiem LF.

| Komunikat | Przyczyna |
|---|---|
| `stan: <kolor>` | Trzy kolejne ramki nowej barwy uzyskały ocenę co najmniej 80. Do wyboru jest czarny, biały, czerwony, zielony, niebieski i żółty. Pierwsze ustalenie koloru także wymaga trzech ramek. |
| `słaby sygnał` | Początek serii ocen poniżej 80. Kasuje niedokończoną serię odczytów, zachowuje ostatni potwierdzony stan. |
| `urwana ramka` | Na końcu danych pozostał jeden lub dwa bajty. |

Stan programu przenosi również niepełną ramkę między porcjami. Zobacz [pomiar opóźnień dla 10 000 ramek](pomiar-wskaznika.md).

## Szybki przykład

Zapisz poniższy blok w katalogu głównym repozytorium. Symuluje 3 zielone ramki, jedną szarą (słaby sygnał) i 3 czerwone ramki.

```aim
model neural from "examples/models/color.onnx"
model linear from "examples/models/color_alt.safetensors"
ensemble colors = [neural, linear]

let known = false
let current: u3 = 0
let candidate: u3 = 0
let streak: u2 = 0
let weak = false
let same = false
let id: u3 = 0
let score: u7 = 0
let step: u3 = 0
let rs: [u8; 7] = [30, 30, 30, 128, 230, 230, 230]
let gs: [u8; 7] = [210, 210, 210, 128, 32, 32, 32]
let bs: [u8; 7] = [50, 50, 50, 128, 55, 55, 55]

while step < 7 limit 7 {
    (id, score) = colors(rs[step], gs[step], bs[step])
    if score < 80 {
        streak = 0
        if !weak {
            print "słaby sygnał\n"
            weak = true
        }
    } else {
        weak = false
        same = false
        if known { same = id == current }
        if same {
            streak = 0
        } else {
            if streak == 0 {
                candidate = id
                streak = 1
            } else {
                if id == candidate {
                    streak = wrap(streak + 1)
                } else {
                    candidate = id
                    streak = 1
                }
            }
            if streak == 3 {
                current = candidate
                known = true
                streak = 0
                print "stan: "
                if current == 2 { print "czerwony\n" }
                if current == 3 { print "zielony\n" }
            }
        }
    }
    step = wrap(step + 1)
}
```
<!-- output: "stan: zielony\nsłaby sygnał\nstan: czerwony\n" -->

## Budowanie i uruchamianie (PowerShell)

Sprawdź, skompiluj i uruchom przykład. Sekwencja obejmuje trzy zielone ramki, dwa czerwone zakłócenia, słaby sygnał, trzy czerwone ramki i dwa bajty ostatniej ramki.

```powershell
.\aim.cmd check .\examples\indicator\indicator.aim
.\aim.cmd build .\examples\indicator\indicator.aim
.\aim.cmd build -O .\examples\indicator\indicator.aim
.\aim.cmd verify .\examples\indicator\indicator.aim --bytes 30 210 50 30 210 50 30 210 50 230 32 55 230 32 55 128 128 128 230 32 55 230 32 55 230 32 55 230 32
.\aim.cmd run .\examples\indicator\indicator.opt.onnx --bytes 30 210 50 30 210 50 30 210 50 230 32 55 230 32 55 128 128 128 230 32 55 230 32 55 230 32 55 230 32
```

Program zwróci cztery wiersze.

```text
stan: zielony
słaby sygnał
stan: czerwony
urwana ramka
```

Teraz skompiluj model strumieniowy. Poniżej porcje przecinają granice ramek RGB.

```powershell
.\aim.cmd build -O --stream --layout auto .\examples\indicator\indicator.aim
.\aim.cmd run .\examples\indicator\indicator.opt.stream.onnx --chunk-size 2 --bytes 30 210 50 30 210 50 30 210 50 128 128 128 230 32 55 230 32 55 230 32 55 230 32
```

## Testy

```powershell
.\.venv\Scripts\python.exe -m unittest tests/test_indicator.py -v
```

Testy obejmują oba formaty, optymalizację, wszystkie sześć barw, zakłócenia, urwane ramki i podział danych wewnątrz ramki. Sprawdzają też działanie bez źródła i plików importowanych.
