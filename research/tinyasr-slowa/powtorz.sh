#!/usr/bin/env bash
# Cały pomiar jednym poleceniem: bash powtorz.sh KATALOG_POBRANYCH KATALOG_ROBOCZY
# Gotowe części są pomijane, więc po przerwaniu wystarczy uruchomić to samo jeszcze raz.
set -euo pipefail
cd "$(dirname "$0")"
pobrane=$(realpath "$1"); robocze=$(realpath -m "$2"); python=${PYTHON:-python3}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"$python" slowa.py
"$python" krok0.py "$pobrane"
for zestaw in robocze końcowe; do
  "$python" pomiar_a.py cechy "$pobrane" "$robocze" "$zestaw"
  "$python" pomiar_a.py wynik "$pobrane" "$robocze" "$zestaw"
  "$python" pomiar_b.py licz "$pobrane" "$robocze" "$zestaw"
  "$python" pomiar_b.py wynik "$pobrane" "$robocze" "$zestaw"
done
"$python" po_fakcie.py "$pobrane" "$robocze"
"$python" rozstrzygniecia.py
