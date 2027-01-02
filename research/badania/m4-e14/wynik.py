"""Własne przeliczenie wyniku M4-E14 z REPORT.json w komentarzu. Bez importu kodu paczki."""
import base64, zlib, hashlib, json, re, struct, sys
src, out = sys.argv[1:3]
text = open(src, encoding="utf-8").read()
block = re.search(r"```text\s*REPORT\.json\.gz\s*(.*?)```", text, re.S)
raw = "".join(re.findall(r"^[A-Za-z0-9+/=]+$", block[1] if block else max(re.findall(r"```(?:text)?\n(.*?)```", text, re.S), key=len), re.M)).replace("REPORT.json.gz", "")
gz = base64.b64decode(raw, validate=True); sha = lambda b: hashlib.sha256(b).hexdigest()
d = zlib.decompressobj(31); data = d.decompress(gz, 1 << 22); assert d.eof and not d.unconsumed_tail and not d.unused_data
print("gz", len(gz), sha(gz)); print("json", len(data), sha(data)); open(out, "wb").write(data)
def nodup(p):
    k = [a for a, _ in p]; assert len(k) == len(set(k)); return dict(p)
r = json.loads(data, object_pairs_hook=nodup); can = lambda x: json.dumps(x, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()
print("klucze", sorted(r), r["protocol"], r["reference"], r["synthetic"], r["complete"]); print("wejścia", r["input_sha256"], "| mój skrót:", sha(can(r["inputs"])), sha(can(r["inputs"]) + b"\n"))
G = {"smol360": dict(d=960, f=2560, L=32, h=15, kv=5, hd=64, V=49152), "qwen3": dict(d=1024, f=3072, L=28, h=16, kv=8, hd=128, V=151936)}
ok = True
def chk(n, c):
    global ok; ok &= bool(c); print("  ", "OK " if c else "ŹLE", n)
for m, g in G.items():
    print(m); M = r["models"][m]; c = r["inputs"][m]["cfg"]; recs = r["inputs"][m]["records"]
    chk("rozmiary modelu", (c["hidden_size"], c["intermediate_size"], c["num_hidden_layers"], c["num_attention_heads"], c["num_key_value_heads"], c["vocab_size"]) == (g["d"], g["f"], g["L"], g["h"], g["kv"], g["V"]))
    chk("8 wejść, długości i skróty", [len(x["ids"]) for x in recs] == [32] * 4 + [200] * 4 and all(sha(struct.pack("<%dI" % len(x["ids"]), *x["ids"])) == x["ids_sha256"] and max(x["ids"]) < g["V"] for x in recs))
    chk("wejścia zaczynają się różnie", len({tuple(x["ids"][:32]) for x in recs}) == 8)
    shapes = [(g["h"] * g["hd"], g["d"]), (g["kv"] * g["hd"], g["d"]), (g["kv"] * g["hd"], g["d"]), (g["d"], g["h"] * g["hd"]), (g["f"], g["d"]), (g["f"], g["d"]), (g["d"], g["f"])]
    grp = sum(a * b // 32 for a, b in shapes) * g["L"]; rows = sum(a for a, _ in shapes) * g["L"]; hg = g["V"] * g["d"] // 32
    s = M["E1"]["stats"]; h = {int(k): v for k, v in s["histogram"].items()}; hh = {int(k): v for k, v in s["head_int8"]["histogram"].items()}
    chk(f"E1 liczba grup {grp} i {hg}", sum(h.values()) == grp == s["projections"]["groups"] and sum(hh.values()) == hg and s["projections"]["rows"] == rows)
    chk(f"E1 największe przesunięcia {max(h)} i {max(hh)}, zaokrągleń 0", max(h) <= 12 and max(hh) <= 16 and s["projections"]["rounded"] == 0 == s["head_int8"]["rounded"])
    e2, e3 = M["E2"], M["E3"]
    chk("E2 zakres i zero różnic", e2["differences"] == 0 and e2["comparisons"] == dict(intermediate_arrays=240 * g["L"], logit_values=3 * 928 * g["V"]) and len(e2["prefixes"]) == 8)
    chk("E3 512 decyzji, zero różnic", e3["differences"] == 0 and e3["decisions_per_variant"] == 512 and e3["feedback_per_variant"] == 504)
    print("    różnych słów w odpowiedziach:", [x["distinct_ids"] for x in e3["per_prompt"]], "zmian:", [x["changes"] for x in e3["per_prompt"]])
    R = M["E4"]["rows"]; chk("E4 9 procesów, kolejność, osobne numery", "".join(x["variant"] for x in R) == "ABCCBAABC" and len({x["pid"] for x in R}) == 9)
    chk("E4 czyste warunki", all(x["threads"] == 1 and x["cpu"] == 0 and x["VmSwap_KiB"] == 0 == x["AnonHugePages_KiB"] and x["thp_disabled"] and x["cpu_pinned"] and x["generated"] == 512 for x in R))
    chk("E4 te same odpowiedzi co E3", all(x["tokens_sha256"] == e3["tokens_sha256"] and x["logits_sha256"] == e3["logits_sha256"] for x in R))
    kv = 2 * g["L"] * g["kv"] * g["hd"] * 264 * M["E4"]["rows"][0]["kv_bytes"] // (2 * g["L"] * g["kv"] * g["hd"] * 264); print("    bajtów na liczbę KV:", R[0]["kv_bytes"] / (2 * g["L"] * g["kv"] * g["hd"] * 264))
    w = sum(a * b for a, b in shapes) * g["L"]; a, cc = R[0]["array_bytes"], next(x for x in R if x["variant"] == "C")["array_bytes"]
    print("    bajty tablic A, C:", a, cc, "różnica na wagę projekcji:", (a - cc) / w)
    v = {k: [x["VmHWM_KiB"] for x in R if x["variant"] == k] for k in "ABC"}
    chk("E4 rozrzut < 1%", all((max(x) - min(x)) * 100 <= min(x) for x in v.values())); chk("E4 próg 5C <= 4A", 5 * max(v["C"]) <= 4 * min(v["A"]))
    print("    MiB A, B, C:", [round(max(x) / 1024, 1) for x in v.values()], "C/A", round(max(v["C"]) / min(v["A"]), 6), "zapas do progu MiB", round((4 * min(v["A"]) / 5 - max(v["C"])) / 1024, 1), "same tablice C/A", round(cc / a, 4))
print("RAZEM", "zgodne" if ok else "NIEZGODNE")
