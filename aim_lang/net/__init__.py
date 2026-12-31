"""Sieci AIM: programy net i net multi, konwersja z ONNX i budowa modeli.

syntax    składnia net: czytanie i zapis programu
modules   funkcje fn z innych plików .aim (import)
multi     net multi: duże grafy z ONNX, wiele wejść i wyjść
limits    limity rozmiaru net i opcje, które je zwiększają
build     program net -> ONNX i SafeTensors
convert   ONNX -> program net
discover  powtarzające się fragmenty jako funkcje fn
matrix    zwięzły zapis wag, dla sum iloczynów zewnętrznych z pomocą outer
ops       rozwijanie wybranych operatorów na prostsze
external  wagi w osobnych plikach obok ONNX
verify    porównanie struktury i wyników dwóch modeli
memory    ile pamięci zajmują wagi i wyniki pośrednie
cli       polecenia check, build, convert, inspect, run i verify dla sieci
"""
