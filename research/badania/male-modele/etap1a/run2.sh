S=<brudnopis>; P=<dom>/Documents/<projekt>/aim/.venv/Scripts/python.exe; export PYTHONUTF8=1 OPENBLAS_NUM_THREADS=1; W=$S/etap0/grafy-sztuczne; O=$S/etap0/bloki${TAG}
Q="E:/AIM/models/qwen4-onnx/amd--Qwen4-35B-A3B-fp16-ve-fp16-int4-rtn-gs32/ddd740721c058a6cb261f39b37251c7f224fc874/text.onnx"
cp "$Q" $W/qwen4.onnx 2>/dev/null
rm -rf $O; mkdir -p $O; cd $S/nazwy
for x in ${LIST:-lfm25 lfm3 k2 k2-09 nanbeige qwen4 lfm25-tasowany lfm3-tasowany k2-tasowany k2-09-tasowany nanbeige-tasowany}; do ( timeout 300 $P -B aim.py convert --multi --blocks --json $W/$x.onnx -o $O/$x.aim > $O/$x.json 2> $O/$x.err </dev/null || echo "$x BŁĄD $(tail -1 $O/$x.err)" ) & done; wait
for x in ${LIST:-lfm25 lfm3 k2 k2-09 nanbeige qwen4 lfm25-tasowany lfm3-tasowany k2-tasowany k2-09-tasowany nanbeige-tasowany}; do kind=${x%-tasowany}; case $kind in qwen4|smol) kind=moduły;; esac; timeout 60 $P -X utf8 $S/etap0/ocena.py $W/$x.onnx $O/$x.json $kind </dev/null > $O/$x.ocena.json; $P -X utf8 -c "
import json,sys; d=json.load(open(sys.argv[1],encoding='utf8')); r=json.load(open(sys.argv[2],encoding='utf8'))['blocks']
miss=[f\"{k} J={v['najsłabszy Jaccard']}\" for k,v in d['rodzaje'].items() if not v['znaleziony']]
print(f\"{sys.argv[3]:20} {d['znalezione']:6} bez 1 op {d['bez pojedynczych operatorów']:6} rodzajów w raporcie {len(r['kinds']):4} | brak: {', '.join(miss)}\")" $O/$x.ocena.json $O/$x.json $x; done
