#!/usr/bin/env bash
# Runda 3: jedno uruchomienie narzędzia na grafach sprawdzających i decyzja (PLAN-runda3.md, część 7).
# Użycie: run_r3.sh KATALOG_GRAFÓW KATALOG_WYNIKÓW przed_r3.json nazwa=plik.onnx=repo [...]
# - narzędzie: klon nazwy na zamrożonym commicie, `aim.py convert --multi --blocks --json`;
#   przy odmowie --multi raport bloków z samego grafu (8.1 B, kod wyjścia 1) też się liczy;
# - grafy po kolei, limit 3600 s na graf, czas zapisany w czasy.tsv;
# - potem zbiorczo3.py z zamrożonym progiem i k; skrypty oceny ładowane spod -I.
set -u
G=$1; O=$2; PRZED=$3; shift 3
S=<brudnopis>
P=<dom>/Documents/<projekt>/aim/.venv/Scripts/python.exe
E=<dom>/Documents/<projekt>/aim/dist/claude-male-modele/etap3
K=<dom>/Documents/<projekt>/aim/dist/claude-male-modele/runda3-kandydaci.json
COMMIT=1bf2cc378a80c1fb00f0caeb11acae51677c5928
PROG=3/20
KMUL=237830083/174332500
export PYTHONUTF8=1 OPENBLAS_NUM_THREADS=1
[ -e "$O" ] && { echo "Katalog wyników już istnieje: $O"; exit 2; }
head=$(git -C $S/nazwy rev-parse HEAD)
case $head in $COMMIT) ;; *) echo "Klon nazwy nie jest na $COMMIT: $head"; exit 2;; esac
[ -z "$(git -C $S/nazwy status --porcelain --untracked-files=no)" ] || { echo "Klon nazwy ma zmiany."; exit 2; }
mkdir -p $O/raporty
printf 'graf\tkod\tms\n' > $O/czasy.tsv
specs=()
for spec in "$@"; do
  IFS='=' read -r name file repo <<< "$spec"
  start=$(date +%s%N)
  ( cd $S/nazwy && timeout 3600 $P -B aim.py convert --multi --blocks --json "$G/$file" -o "$O/raporty/$name.aim" \
      > "$O/raporty/$name.json" 2> "$O/raporty/$name.err" < /dev/null )
  rc=$?
  end=$(date +%s%N)
  printf '%s\t%s\t%s\n' "$name" "$rc" "$(( (end - start) / 1000000 ))" >> $O/czasy.tsv
  specs+=("$name=$G/$file=$O/raporty/$name.json=$repo")
done
$P -I -X utf8 $E/zbiorczo3.py --prog $PROG --k $KMUL --kandydaci $K --przed $PRZED "${specs[@]}" \
  > $O/decyzja.json 2> $O/decyzja.err < /dev/null
echo "zbiorczo3: kod $?"
cat $O/czasy.tsv
