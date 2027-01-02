S=<brudnopis>; P=<dom>/Documents/<projekt>/aim/.venv/Scripts/python.exe; export PYTHONUTF8=1 OPENBLAS_NUM_THREADS=1; W=${W:-$S/etap0/grafy-sztuczne}; O=$S/etap0/bloki${TAG}
rm -rf $O; mkdir -p $O; cd $S/nazwy
for x in $LIST; do ( timeout 600 $P -B aim.py convert --multi --blocks --json $W/$x.onnx -o $O/$x.aim > $O/$x.json 2> $O/$x.err </dev/null || echo "$x BŁĄD $(tail -1 $O/$x.err)" ) & done; wait
for x in $LIST; do timeout 120 $P -X utf8 <dom>/Documents/<projekt>/aim/dist/claude-male-modele/etap1a/ocena2.py $W/$x.onnx $O/$x.json > $O/$x.ocena.json 2>$O/$x.ocena.err </dev/null || { echo "$x ocena BŁĄD $(tail -1 $O/$x.ocena.err)"; continue; }; $P -X utf8 -c "
import json,sys; d=json.load(open(sys.argv[1],encoding='utf8'))
for mode, r in d.items():
    miss=[f\"{k}({v['pokrycie']}/{v['precyzja']})\" for k,v in r['rodzaje'].items() if not v['jeden operator'] and not v['znaleziony_ścisły']]
    print(f\"{sys.argv[2]:18} {mode:7} ścisłe {r['ścisłe']:6} z podziałem {r['z_podziałem']:6} propozycje {r['propozycje']:3} trafione {r['trafione_propozycje']:3} poza {r['objętość_poza_wzorcem']:6} precyzja raportu {r['precyzja_raportu']} nazwy {r['nazwane_węzły']}{'' if r['do_oceny'] else ' NIE DO OCENY'} | brak: {', '.join(miss)[:200]}\")" $O/$x.ocena.json $x; done
