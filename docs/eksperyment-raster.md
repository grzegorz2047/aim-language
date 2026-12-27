# AIM Lab 04 • Jeden graf na cały obraz

[Gotowy raster ONNX](../examples/lab4/raster.onnx) wylicza 20 736 indeksów palety na podstawie dwóch bajtów. Źródłem reguł jest [north.aim](../examples/lab4/north.aim). Wybierz fazę ruchu i ziarno krajobrazu od 0 do 255. Dla tej samej pary otrzymasz te same piksele bez znajomości poprzedniej klatki.

## Uruchomienie

Z aktywnym środowiskiem Pythona w katalogu AIM uruchom poniższy kod. Sam model potrzebuje tylko ONNX Runtime. NumPy służy tu do przekazania bajtów.

```python
import numpy as np
import onnxruntime as ort

options = ort.SessionOptions()
options.intra_op_num_threads = options.inter_op_num_threads = 1
model = ort.InferenceSession("examples/lab4/raster.onnx", options,
                             providers=["CPUExecutionProvider"])
phase, seed = 64, 73
indices, = model.run(["output"], {"input": np.array([phase, seed], np.uint8)})
print(indices.shape, indices.dtype)  # (108, 192) uint8
```

Element `indices[y, x]` to numer koloru od 0 do 99. Górny lewy piksel ma współrzędne 0, 0. Zastosuj jedną z palet odtwarzacza i zapisz PNG.

```python
from pathlib import Path
from examples.lab4.north import palette, png

rgb = palette("polar")[indices]
with Path("polnoc-64.png").open("xb") as target:
    target.write(png(rgb, scale=4))
```

Zmieniaj fazę o 1 modulo 256 przy stałym ziarnie. W 30 klatkach na sekundę budżet jednej klatki to 33,33 ms. [Pomiary i porównanie z C](pomiar-lab4.md) rozdzielają obliczenie indeksów od kosztu wyświetlania. Wybór palety, skalowanie, kompresja i zapis pliku są poza grafem.

## Zbuduj własny wariant

[Skrypt eksperymentalny](../examples/lab4/raster.py) kompiluje ramkę AIM z pliku źródłowego. W katalogu repozytorium wykonaj poniższe polecenia. Wybierz nową nazwę pliku wynikowego. Kompilator nie nadpisze istniejącego modelu.

```sh
python examples/lab4/raster.py --source examples/lab4/north.aim -o moja-polnoc.onnx
python -m unittest tests.test_lab4_raster -v
```

Możesz też podać własny plik z taką ramką. Jej dwie cyfry odzwierciedlają ostatnie cyfry współrzędnych.

```text
frame pixel: [u8; 4] output 2 {
    print pixel[0] % 10
    print pixel[1] % 10
}
```

Obowiązuje stała siatka 192 × 108. Cztery pola ramki oznaczają x, y, fazę i ziarno. Graf wypełnia x i y samodzielnie. Trzecie i czwarte pole pobiera z portu `input` typu `uint8[2]` w tej kolejności. Jedyny port wyniku `output` ma typ `uint8[108,192]`. To eksperymentalny eksport do standardowego ONNX, opset 17 i IR 8. Zwykła kompilacja ramki w AIM zachowuje wejście `uint8[B,4]` i dwa bajty tekstu na piksel wraz z długością i statusem.

## Jak powstaje graf

Kompilator korzysta z analizy typów i przedziałów [programu ramkowego](ramki.md). Od dwóch wyjściowych cyfr przechodzi wstecz do potrzebnych obliczeń. Tę samą wartość pośrednią wykorzystuje ponownie. Nie rozpoznaje gór, świateł ani innych elementów sceny.

- Współrzędne x są jednym wierszem, y jedną kolumną. Faza i ziarno są skalarami. Operator ONNX rozszerza kształty przy łączeniu zależności. Na przykład `x % 13` daje 192 liczby dla całego obrazu, a porównanie tego wiersza z kolumną y daje już 20 736 wyników.
- Przedziały liczb ramki mieszczą się w int32. Przy mnożeniu, dzieleniu i reszcie operandy są nieujemnymi bajtami. Wymagamy dowodu, że każdy dzielnik jest dodatni, nawet w pominiętych gałęziach. Brak takiego dowodu zatrzymuje eksport.
- Obie pozycje wyjścia muszą zawsze zawierać cyfry ASCII. Ich wartości po odjęciu 48 tworzą dziesiątki i jedności. Gdy wspólny warunek wybiera obie cyfry, jeden operator `Where` wybiera gotowy indeks. Dzięki sprawdzeniu formatu i dzielników graf nie potrzebuje portów `length` i `status`.
- Eksperyment obsługuje stałe, pojedyncze pola, obliczenia skalarne, porównania, warunki oraz wypisywanie cyfr. Odrzuca dodatkowe modele i nie obsługuje redukcji wektorowych na ścieżce wyniku. Przy innych wymaganiach użyj zwykłego eksportu ramki.

## Wynik i testy

Dla tej wersji Północy gotowy model ma 8 678 bajtów. Spośród 258 wyników węzłów przed optymalizacją wykonawcy 43 są skalarami, 98 ma kształt `[1,192]`, 33 ma `[108,1]`, a 84 mają `[108,192]`. Graf nie przechowuje wcześniejszych obrazów ani tablic teł dla kolejnych ziaren.

W [pomiarze Lab 04](pomiar-lab4.md) dla ziarna 41 i trzech cykli po 256 faz raster ONNX potrzebował 0,970 ms na obraz w medianie i 1,355 ms w 95. percentylu. Wszystkie 768 obrazów mieściło się w 33,33 ms, a porównanie objęło 15 925 248 pikseli. W tym samym zakresie obliczeń dynamiczny wariant C osiągnął medianę 0,038 ms. Są to czasy obliczania indeksów na jednej maszynie. Wynik może zmienić się na innym sprzęcie.

[Testy](../tests/test_lab4_raster.py) sprawdzają każdy piksel dla sześciu par fazy i ziarna w porównaniu ze zwykłym ONNX. Dwie skrajne pary porównują też z SafeTensors. Dodatkowe przypadki sprawdzają inne programy, kolejność osi, puste lub niecyfrowe odpowiedzi i ryzyko dzielenia przez zero. Nie jest to przegląd wszystkich 65 536 par.

Skrót SHA-256 źródła po zamianie końców wierszy CRLF na LF wynosi `e2ebea2c630ccb2a4f789913315981e68b72bd36b59812dbbf3f928844782676`. Znajdziesz go również w polu `source.sha256` modelu. Po zmianie źródła ponów eksport i sprawdź zgodność z nowym programem pikselowym.
