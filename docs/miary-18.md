# Zakresy pól, skale i jednostki w AIM 18.0

[English](en/miary-18.md) · **Polski**

Temperatura 1,5 °C jest niższa od 2 °C. Przy dokładności do jednej dziesiątej stopnia model zapisze te liczby jako 15 i 20. Deklaracja skali pozwala zapisać próg w stopniach, a kompilator pilnuje przeliczenia.

Poniższe przykłady to cztery niezależne programy. Uruchom je po [instalacji CLI](cli.md) w osobnym katalogu. Zapisuj źródła i pliki JSON w UTF-8. Polecenie `build` zapisuje obok źródła modele ONNX i SafeTensors. Kolejne wywołanie zastąpi oba pliki.

## 17.5 · Ogranicz liczbę sztuk

Zapisz w `sztuki.aim` program przyjmujący najwyżej 500 sztuk.

```text
record Zamowienie {
    sztuki: u16le in 0..=500
}
frame z: Zamowienie output 3 {
    print z.sztuki
}
```

W pliku `sztuki.json` podaj liczbę całkowitą.

```json
{"sztuki":500}
```

```sh
aim build sztuki.aim
aim run sztuki.onnx --values "@sztuki.json"
aim run sztuki.safetensors --values "@sztuki.json"
```

Oczekiwany wynik to `500`. Operator `..=` obejmuje oba końce przedziału. Wartość 501 mieści się w `u16le`, ale wykracza poza deklarowany zakres. Kompilator wykorzystuje ten zakres do wyznaczania granic obliczeń i szerokości wydruku. Dzięki temu trzy miejsca wystarczą nawet dla największej dozwolonej wartości.

Kontrola zakresu działa również wewnątrz modelu, nawet dla pola niewykorzystanego w obliczeniu. Przy przekazaniu surowej ramki z niepoprawnym polem model nada wierszowi status 1 i zwróci odpowiedź długości zero. Status wiersza jest odrębny od kodu zakończenia procesu CLI.

## 18.0 · Porównaj temperaturę z progiem

Zapisz w `prog.aim` następujący program.

```text
record Pogoda {
    temperatura: i16le scale 10 unit "°C" in -60.0..=60.0
}
frame p: Pogoda output 11 {
    if p.temperatura <= 2.0 {
        print "do 2 °C"
    } else {
        print "ponad 2 °C"
    }
}
```

W `pogoda.json` użyj tekstu z kropką dziesiętną i podaj jednostkę.

```json
{"temperatura":{"value":"1.5","unit":"°C"}}
```

```sh
aim build prog.aim
aim run prog.onnx --values "@pogoda.json"
aim run prog.safetensors --values "@pogoda.json"
```

Otrzymasz `do 2 °C`. Zmień wartość na `"2.0"` i sprawdź zachowanie na granicy. Dopiero dla `"2.1"` otrzymasz `ponad 2 °C`. Potem zmień `scale 10` na `scale 100`, przebuduj program i powtórz próbę. Wyniki pozostają takie same. Dla 1,5 °C nowy model oczekuje w ramce liczby 150. Dotychczasowy oczekiwał 15.

W kodzie AIM podaj części dziesiętne w obu granicach pola ze skalą i w porównaniach. Zapis `p.temperatura <= 2` jest niejednoznaczny i kompilator go odrzuci. Zapis `p.temperatura <= 2.05` wymaga co najmniej skali 100. Porównanie dwóch pól ze skalą wymaga identycznych jednostek głównych i tej samej skali.

## Przyjmij gramy lub kilogramy

Zapisz w `masa.aim` program dla opakowań od jednego grama do dziesięciu kilogramów.

```text
record Paczka {
    masa: u16le scale 1000 unit "kg" also "g" 1 in 0.001..=10.000
}
frame p: Paczka output 7 {
    print raw(p.masa)
    print " g"
}
```

Skala 1000 oznacza, że jeden kilogram to 1000 jednostek surowych. Zapis `also "g" 1` oznacza, że jeden gram odpowiada jednej jednostce surowej. Oba współczynniki odnoszą się do tej samej liczby w modelu. AIM stosuje tylko ten przelicznik, który odpowiada podanej jednostce. Przedział po `in` zawsze podajesz w jednostce głównej.

Utwórz dwa pliki. W `kg.json` podaj masę w kilogramach.

```json
{"masa":{"value":"0.520","unit":"kg"}}
```

W `g.json` podaj tę samą masę w gramach.

```json
{"masa":{"value":"520","unit":"g"}}
```

```sh
aim build masa.aim
aim run masa.onnx --values "@kg.json"
aim run masa.safetensors --values "@g.json"
```

Obie komendy uruchamiające program zwrócą `520 g`. Próba podania `"0.5201"` kg wymagałaby części grama. AIM zgłosi błąd dokładności. Dodatkowe zera po części ułamkowej są dozwolone.

Chcesz udostępnić ten program bez instalowania CLI u odbiorcy? [Zbuduj formularz HTML](pakowanie-html.md#formularz-z-jednostkami-i-zakresem) poleceniem `aim pack masa.aim`. W przeglądarce można użyć przecinka lub kropki i wybrać jednostkę z listy.

### Kiedy użyć raw

`raw(p.masa)` zwraca liczbę całkowitą **bez jednostki i informacji o skali**. W przykładzie powyżej zachowuje zakres od 1 do 10000. Przy `scale 1000 unit "kg"` jedna jednostka surowa odpowiada gramowi, dlatego program dopisuje `" g"`. Przy zmianie skali sprawdź też opis wyniku w [testach całego programu](test-programu.md).

**Przed dodawaniem lub odejmowaniem sprawdź skalę i jednostkę główną obu pól.** Dwie paczki po kilogramie mogą mieć różne wartości surowe.

| Pole | Deklaracja | Wartość | Wynik `raw` |
|---|---|---|---|
| `p.a` | `scale 1000 unit "kg"` | 1,000 kg | `1000` |
| `p.b` | `scale 100 unit "kg"` | 1,00 kg | `100` |

Wyrażenie `raw(p.a) + raw(p.b)` da `1100`. Tego wyniku nie można odczytać jako masy obu paczek w gramach. Jeżeli oba pola mają mieścić gramy, zadeklaruj dla obu `scale 1000 unit "kg"`, sprawdź zakresy i przebuduj model. Dla tych samych dwóch paczek suma wyniesie wtedy `2000`, czyli 2 kg.

Do sprawdzenia progu wystarczy `p.masa <= 2.0`. W takim porównaniu AIM uwzględnia skalę pola.

## Odejmij dwa wskazania licznika

Licznik energii pokazuje 1234,500 kWh rano i 1234,567 kWh wieczorem. Zapisz w `licznik.aim` program, który sprawdza kolejność odczytów i wypisuje różnicę w watogodzinach. W tym przykładzie zakładamy jeden licznik bez zerowania.

```text
record Odczyty {
    rano: u24le scale 1000 unit "kWh" also "Wh" 1 in 0.000..=16777.215
    wieczorem: u24le scale 1000 unit "kWh" also "Wh" 1 in 0.000..=16777.215
}
frame p: Odczyty output 24 {
    if p.wieczorem < p.rano {
        print "Sprawdź odczyty"
    } else {
        print raw(p.wieczorem) - raw(p.rano)
        print " Wh"
    }
}
```

W `odczyty.json` zapisz oba wskazania.

```json
{
    "rano":{"value":"1234.500","unit":"kWh"},
    "wieczorem":{"value":"1234.567","unit":"kWh"}
}
```

```sh
aim build licznik.aim
aim run licznik.onnx --values "@odczyty.json"
aim run licznik.safetensors --values "@odczyty.json"
```

Wynik to `67 Wh`. W drugim polu możesz równoważnie podać `{"value":"1234567","unit":"Wh"}`. Zamień odczyty miejscami i sprawdź, czy zamiast ujemnej wartości zobaczysz `Sprawdź odczyty`.

Podczas integracji z urządzeniem można sprawdzić także jego surową ramkę. Dla oryginalnego przykładu pierwsze trzy bajty to `68 214 18`, a kolejne trzy to `135 214 18`. Każde pole ma typ `u24le`. Najmniej znaczący bajt trafia na początek pola.

## Reguły i typowe błędy

| Sytuacja | Jak postąpić |
|---|---|
| Liczba całkowita bez jednostki | Podaj sam zakres, np. `sztuki: u16le in 1..=500`. Możesz nadal używać pola bez `raw`. |
| Pole ze skalą | Podaj skalę, jednostkę główną i obie granice, np. `scale 1 unit "g" in 1.0..=500.0`. |
| Wartość z przecinkiem w JSON | Pisz `"2.50"`. Pole `value` to tekst do 64 znaków z cyframi ASCII, opcjonalnym minusem i opcjonalną częścią po kropce. Pomijaj wykładnik i zbędne zera z lewej. |
| Jednostka dodatkowa | Użyj kolejnego `also`, np. `also "g" 1`. Limit wynosi 31 różnych jednostek dodatkowych. Wielkość liter ma znaczenie. Symbol może zawierać do 32 znaków, w tym litery, cyfry, `_`, `%`, `°`, `.`, `/` i `-`. |
| Przelicznik i zakres | Każdy współczynnik to potęga 10 od 1 do 1000000. Obie granice po przeliczeniu muszą się mieścić w typie pola. |
| `let x=p.masa`, wywołanie funkcji liczbowej lub arytmetyka | Porównaj pole bezpośrednio. Jeżeli potrzebujesz liczby całkowitej, [sprawdź jednostkę i skalę](#kiedy-użyć-raw) przed użyciem `raw(p.masa)`. Dotyczy to również `print` i `emit`. |
| Dwa pola ze skalą mają inne jednostki główne | Zapisz oba pola w tej samej jednostce i skali. Przelicz odpowiednio granice. AIM nie wyprowadza samodzielnie zależności między symbolami. |
| Tablica | Od etapu 18.1 dozwolony jest [zakres elementu](jezyk-18-1.md), np. `[u8 in 1..=5; 2]`. Skala pozostaje dostępna tylko dla pola skalarnego. |
| `action`, `decide` lub pola z `?` | Zakresy i skale z tego rozdziału wymagają zwykłego `record` z `frame`. |

### Starsze modele

Starsze wagi zachowują swój zapis liczb. Przykładowo w modelu bez deklaracji skali wartość `15` może oznaczać 15 sztuk albo 1,5 °C. Przeczytaj opis programu przed przygotowaniem danych. Zmiana samego pliku źródłowego nie zmienia wag. Po dodaniu zakresu lub jednostki przebuduj model, zmień dane wejściowe i powtórz testy w obu formatach.

Przy użyciu `--values` z nowym modelem AIM odczytuje deklaracje z wag. Jeśli inna aplikacja przekazuje wprost bajty, sama odpowiada za ich przeliczenie. Zła skala może dać liczbę należącą do właściwego przedziału. Tego błędu nie sposób wykryć na podstawie samych bajtów.
