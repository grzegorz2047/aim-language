# ONNX → kod AIM (próba, 28.12.2026)

`na_aim.py` zamienia **małą sieć** z pliku ONNX na zwykły program AIM: same liczby całkowite, dodawanie, mnożenie i próg. AIM nie był zmieniany.

```
python na_aim.py MODEL.onnx WYNIK.aim [--wynik klasa|liczby] [--mnoznik 1/255] [--ksztalt 1,64] [--bity N]
python aim.py build WYNIK.aim
```

Wejściem programu są bajty 0–255. `--mnoznik 1/255` oznacza, że sieć dostaje bajt podzielony przez 255.

## Jak wygląda wynik
```
let w0 = prog(519935 + x.p[0] * 247 + x.p[2] * 65535 - x.p[1] * 33397) / 1056
...
let k1 = if z1 > z0 { 1 } else { 0 }
```
`prog` zamienia liczby ujemne na zero. Filtr splotu używany w wielu miejscach staje się jedną funkcją. Przykłady: `przyklady-aim/`.

## Wyniki
| Sieć | Wag | Kod | Zgodność z ONNX Runtime |
|---|---|---|---|
| kolory (z AIM) | 126 | 49 wierszy | sprawdzone wszystkie 16 777 216 wejść, inna odpowiedź w 485 |
| cyfry 8×8, warstwy gęste | 1510 | 283 wiersze | 1797 z 1797 obrazków testowych |
| cyfry 8×8, splot | 614 | 188 wierszy, 6 filtrów jako funkcje | 1796 z 1797 obrazków testowych |

Wagi są zaokrąglane, więc kod **nie jest kopią co do bitu**. Konwerter wylicza największy możliwy błąd. Dotyczy on zaokrąglenia do liczb całkowitych względem dokładnego rachunku sieci. ONNX Runtime liczy w float32 i sam ma drobny szum (zwykle około milionowej części wyniku), którego ta granica nie obejmuje. Gdy przewaga zwycięzcy jest większa niż dwa takie błędy, odpowiedź musi być ta sama. W kolorach obejmuje to 99,9% wejść i żadna z 485 różnic tam nie leży. W gęstej sieci cyfr obejmuje tylko 22% obrazków, bo rachunek zakłada najgorszy przypadek.

## Co umie
Warstwy gęste, sploty, średnie, normalizacja (BatchNormalization), Relu, LeakyRelu, PRelu, Clip, Abs, Max, Min, MaxPool, dodawanie gałęzi, przestawianie i wycinanie. Softmax i ArgMax tylko na końcu.

Sigmoid na końcu trzeba najpierw usunąć z modelu (wynik większy od 0 znaczy to samo co więcej niż 50%). Tanh, Gelu, Sigmoid w środku i mnożenie dwóch wartości z danych kończą się odmową.

Zanim zapisze plik, porównuje rozłożoną sieć z ONNX Runtime i kompiluje kod w AIM. Gdy czegoś nie umie, odmawia i nie tworzy pliku.

## Dlaczego nie duże modele
Jedna ramka AIM ma limit 4096 działań, czyli mniej więcej **2000 wag**.

| Model | Mnożeń albo wag | Czego brakuje oprócz miejsca |
|---|---|---|
| MobileNet | 186 mln mnożeń po rozpisaniu | niczego, każde działanie ma odpowiednik |
| Whisper, YOLOS, MiniLM (float32) | 6–23 mln wag | 13–14% działań: mnożenie dwóch wartości z danych, pierwiastek, dzielenie, Softmax w środku, Erf |
| SmolLM2, Qwen | 135–1552 mln wag | jak wyżej, do tego pamięć poprzednich słów i ułamki |

Podniesienie limitu nie wystarczy. Rozpisany model z milionami wag byłby plikiem większym od oryginału i nikt by go nie przeczytał.

## Co musiałby dostać AIM, żeby opisać duży model
1. Macierz z pliku jako wartość, np. `W from "wagi.safetensors"`.
2. Jedno działanie na całej macierzy (mnożenie, Softmax, normalizacja) zamiast tysięcy działań na liczbach.
3. Blok z liczbą powtórzeń, np. „ta warstwa 27 razy”.

Wtedy Qwen 1.5B to około 450 wierszy, tyle ma dziś widok z `graf.py`. Byłby to nowy rodzaj programu, w którym kod pokazuje budowę, a liczby zostają w pliku wag. To propozycja do decyzji, nie plan.

## Próby
`python proby_na_aim.py przypadki | cyfry | kolor | losowe N ZIARNO`

Konwerter łamały dwie pary niezależnych agentów. Znalazły ciche błędy w rzadkich grafach (np. ta sama stała użyta jako waga i jako wyraz wolny). Wszystkie są poprawione i dopisane do części `przypadki`. Po poprawkach generator łamacza dał 5858 dobrych programów na 5876 prób konwersji, 18 odmów i żadnego złego kodu. Do tego 1529 dobrych programów z sieci o podwójnej precyzji (2 odmowy).

Sieci w tych próbach miały wagi losowe albo były uczone na cyfrach 8×8. **Nie sprawdzono** plików z prawdziwego eksportu PyTorch, TensorFlow ani scikit-learn, bo tych bibliotek tu nie ma. W próbie Antigravity było 16 sieci zbudowanych na wzór takich eksportów (`aim/dist/antigravity-onnx-kod/`), każda dała dobry kod albo właściwą odmowę.
