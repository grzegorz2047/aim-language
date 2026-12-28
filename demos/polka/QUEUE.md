# Półka • Co policzyć ponownie?

[Program kolejka.aim](kolejka.aim) zwraca przyczynę skierowania pozycji do ponownego spisu lub wyjaśnienia. Korzysta ze statusu i różnicy ustalonych wcześniej przez `spis.aim`. Nie zmienia ilości w magazynie.

## Próba

Poniższy rekord oznacza niedobór 10 sztuk przy stanie 100. Próg 11 sztuk nie został osiągnięty, próg 10% został osiągnięty dokładnie. Wynik to jeden bajt `3`.

```sh
aim verify demos/polka/kolejka.aim --bytes 1 100 0 0 10 0 0 11 10 --json
python -W error demos/polka/test_queue.py
```

## Dziewięć bajtów wejścia

| Pozycja od 0 | Znaczenie |
|---|---|
| 0 | Status z programu spisu. 0 równe, 1 niedobór, 2 nadwyżka, 3 brak spisu, 4 spoza systemu, 5 duplikat. |
| 1–3 | Stan systemowy w sztukach od 0 do 16 777 215, najmłodszy bajt pierwszy. |
| 4–6 | Bezwzględna różnica w sztukach, ten sam zakres i kolejność bajtów. |
| 7 | Próg liczby sztuk 1–255. |
| 8 | Próg procentowy 1–100. |

## Odczyt wyniku

- Status 0 zwraca kod **0** nawet przy niezerowej różnicy. Status 3 zwraca **5** (brak spisu). Statusy 4 i 5 zwracają **6** (wyjaśnij pliki). Program zakłada wiarygodny status.
- Przy niedoborze albo nadwyżce z dodatnią różnicą najpierw sprawdza zerowy stan systemowy, kod **4**. Potem sprawdza próg sztuk, kod **2**, a dopiero później próg procentowy, kod **3**. Gdy oba progi pozostają nieosiągnięte, zwraca kod **1**.
- Oba progi uwzględniają równość. Warunek `100 × różnica ≥ procent × stan` nie wymaga dzielenia ani zaokrąglania. Największy iloczyn to 1 677 721 500.
- Status powyżej 5, błędny próg lub zerowa różnica przy statusie 1 albo 2 daje **puste wyjście**. Odczytuj kod tylko przy `status=0` wykonawcy i `length=1`. Pustego wyniku nie traktuj jako zgodności.

[Test](test_queue.py) wymaga Pythona z zależnościami AIM i środowiska Node.js. Porównuje 73 682 rekordy z niezależnym obliczeniem dla każdego wykonawcy osobno, w SafeTensors, ONNX Runtime i WebAssembly uruchomionym w Node.js. Obejmuje wszystkie pary bajtów progów dla przykładowego stanu, wszystkie bajty statusu, granice liczb 24-bitowych i 4096 losowań z ziarnem 1515. To próba graniczna, bez enumeracji całych dziewięciu bajtów.
