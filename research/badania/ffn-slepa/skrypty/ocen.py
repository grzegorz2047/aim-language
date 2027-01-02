"""Compare the result of the single run with the answers: ocen.py RESULT.json ANSWERS.json"""
import hashlib, json, sys
from pathlib import Path
r, a = (json.loads(Path(p).read_text("utf-8")) for p in sys.argv[1:3]); rows = {x["case"]: x for x in r["rows"]}; good = false_pass = other = 0
print("odpowiedzi", hashlib.sha256(Path(sys.argv[2]).read_bytes()).hexdigest())
assert r["questions_sha256"] == a["questions_sha256"], "the result and the answers belong to different questions"
assert len(r["rows"]) == len(a["answers"]), f"{len(r['rows'])} rows, {len(a['answers'])} answers"; assert set(rows) == {x["case"] for x in a["answers"]}
for x in a["answers"]:
    y = rows[x["case"]]; ok = y["verdict"] in x["allowed"]; find = x["kind"] in ("szukaj_prog", "szukaj_slowo"); same = set(y.get("group_s") or []) == set(x["group"]); found = f"grupa {len(set(y.get('group_s') or []) & set(x['group']))}/4" if find else ""
    wrong = find and y["verdict"] == "PASS" and not same; ok = ok and not wrong; other += wrong   # a PASS counts only on the planted group
    good += ok; false_pass += y["verdict"] == "PASS" and "PASS" not in x["allowed"]; print(x["case"], f"{x['kind']:16}", f"{y['verdict']:30}", "dobrze" if ok else "źle, PASS na innej grupie" if wrong else f"źle, miało być {'/'.join(x['allowed'])}", found)
print(f"{good} z {len(a['answers'])}, fałszywe PASS: {false_pass}, PASS na innej grupie: {other}")
