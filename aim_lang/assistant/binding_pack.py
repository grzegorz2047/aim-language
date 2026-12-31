"""Eksport pojedynczego wiązania do samodzielnego formularza WebAssembly."""
from base64 import b64encode
from collections import Counter
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import sys

from . import binding
from . import sources as facts
from aim_lang.tools.wasm import compile_plan


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _capture(path, include):
    cfg, zone, schema, manifest, program, config = binding._load(path)
    today = datetime.now(zone).date().isoformat()
    _, raw, specs, records, states, _ = facts._load(manifest)
    scope = cfg["scope"]
    selected = sorted(sid for sid, spec in specs.items() if scope in spec["scopes"])
    counts = Counter(include or [])
    wrong = set(selected).symmetric_difference(counts) | {k for k, n in counts.items() if n != 1}
    _check(not wrong, "Podaj --include dokładnie raz dla każdego źródła zakresu. Sprawdź " +
           ", ".join(sorted(wrong)))
    receipts = []
    issues = []
    for sid, state in sorted(states.items()):
        status = state["state"]
        if sid in selected:
            if status == "READ" and not state["checked"] <= today <= state["expires"]:
                status = "STALE_SOURCE"
            receipts.append(dict(id=sid, sha256=state["source_sha256"],
                                 checked=state["checked"], expires=state["expires"]))
        if status in ("CHANGED_SOURCE", "UNREAD_SOURCE") or (sid in selected and status != "READ"):
            issues.append(f"{sid} · {status}")
    _check(not issues, ", ".join(issues))
    facts._links(records, specs)
    # The validated manifest already commits to every source's exact bytes.
    identity = [sha256(blob).hexdigest() for blob in (config, schema.source.encode(), raw)]
    return cfg, schema, today, receipts, identity


def _inputs(cfg, schema):
    """Provide legal placeholders solely for reading source fields, never for execution."""
    values, layout = {}, []
    for row in schema.layout:
        name = row["name"]
        spec = cfg["fields"][name]
        kind = spec["type"]
        user = "user" in spec
        unit = "code" if kind == "enum" else schema.measures[name]["unit"]
        field = dict(name=name, type=kind, user=user, unit=unit,
                     low=row["low"], high=row["high"], size=row["size"])
        field["label"] = spec.get("label", name.replace("_", " "))
        layout.append(field)
        if not user:
            continue
        low = max(0, row["low"])
        if kind == "enum":
            field["values"] = spec["values"]
            values[name] = next(iter(spec["values"]))
        elif kind == "minute":
            values[name] = f"{low // 60:02}:{low % 60:02}"
        else:
            values[name] = str(low)
    return values, layout


def _page(path, include, title):
    cfg, schema, today, receipts, identity = _capture(path, include)
    dummy, layout = _inputs(cfg, schema)
    prepared = binding.bind(path, dummy, today=today, prepare_only=True, _expected=tuple(identity))
    ready = prepared["decision"] == "READY"
    name = prepared["field"]
    if not ready:
        _check(prepared["reason"] not in ("VERSION_CHANGED", "INVALID_SOURCE", "STALE_SOURCE")
               and name not in dummy, f"Nie można przygotować formularza · {name} · {prepared['reason']}")
    fixed = {k: v for k, v in prepared["fields"].items() if k not in dummy}
    proof = {k: v for k, v in prepared["evidence"].items() if k not in dummy}
    stop = None if ready else {k: prepared[k] for k in ("decision", "field", "reason")}
    # No paths, model comments, unrelated rows, text of whole documents or placeholders.
    model = binding.models(schema.source)[0]
    wasm, meta = compile_plan(model.plan, model.networks)
    report = dict(day=cfg["day"], zone=cfg["zone"], built=today, sources=receipts,
                  expires=min((s["expires"] for s in receipts), default=None),
                  manifest_sha256=identity[2], scope=cfg["scope"], item=cfg["item"],
                  title=title or cfg["item"], warnings=[],
                  public="Tytuł, sprawa, daty, skróty, pola formularza i słowniki użytkownika, "
                         "etykiety, komunikaty, odczytane fakty, cytaty, pominięcia, zastąpienia i program Wasm.")
    if not cfg.get("results"):
        report["warnings"].append("Brak results. Strona wyświetli bajty wyniku.")
    if stop:
        report["warnings"].append("Brak obliczenia dla tej wersji · " + stop["reason"])
    payload = dict(report, layout=layout, fixed=fixed, proof=proof, stop=stop,
                   results=cfg.get("results", {}), model=dict(meta, wasm=b64encode(wasm).decode("ascii")))
    encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    blob = TEMPLATE.replace("__DATA__", encoded).encode("utf8")
    if proof or layout:
        report["published"] = {key: payload[key] for key in ("layout", "fixed", "proof", "results", "stop")}
    # Bind approval to the actual page, including its template, as well as private inputs.
    report["confirm"] = facts._digest([identity, title, sha256(blob).hexdigest()])[:24]
    _check(_capture(path, include)[2:] == (today, receipts, identity),
           "Dane zmieniły się podczas eksportu. Powtórz podgląd.")
    return report, blob


def pack(path, output=None, include=None, *, preview=False, title=None, confirm=None):
    path = binding._binding_path(path)
    _check(preview == (confirm is None), "Użyj --preview, a następnie --confirm KOD zamiast --preview.")
    report, blob = _page(path, include, title)
    if preview:
        return report
    _check(confirm == report["confirm"], "Nieaktualny kod lub zmienione dane. Powtórz --preview.")
    target = Path(output) if output else path.with_suffix(".html")
    _check(target.suffix.lower() == ".html", "Wybierz plik .html.")
    stream = target.open("xb")
    try:
        with stream:
            stream.write(blob)
    except BaseException:
        target.unlink(missing_ok=True)
        raise
    return dict(report, output=str(target), bytes=len(blob))


def command(args):
    try:
        _check(all(getattr(args, k) is None for k in
                   ("from_csv", "key", "before", "after", "delimiter", "tolerance", "examples"))
               and not args.wizard, "Opcje CSV nie dotyczą wiązania.")
        report = pack(args.source, args.output, args.include, preview=args.preview,
                      title=args.title, confirm=args.confirm)
        if args.json:
            print(json.dumps(report, ensure_ascii=False))
        else:
            print(f"{report['title']} · {report['scope']} · {report['item']} · {report['day']} · {report['zone']}")
            print("Publiczne · " + report["public"])
            for spec in report["sources"]:
                print(f"{spec['id']} · {spec['checked']} – {spec['expires']} · {spec['sha256']}")
            if args.preview:
                print("Użyj --json, aby sprawdzić cytaty, wartości i komunikaty w polu published.")
            for warning in report["warnings"]:
                print(warning)
            print("Zapisano " + report["output"] if "output" in report else
                  "Sprawdź dane i zastąp --preview przez --confirm " + report["confirm"])
        return 0
    except (OSError, ValueError, RecursionError) as exc:
        if args.json:
            print(json.dumps(dict(ok=False, error=str(exc)), ensure_ascii=False))
        else:
            print(f"AIM pack · {exc}", file=sys.stderr)
        return 2


TEMPLATE = r"""<!doctype html>
<html lang="pl"><head><meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline' 'wasm-unsafe-eval'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Formularz AIM</title>
<style>
*{box-sizing:border-box}
body{margin:0;color:#163330;background:#f4f6f1;font:1rem/1.5 system-ui,sans-serif;overflow-wrap:anywhere}
main{width:min(100% - 2rem,58rem);margin:auto;padding:clamp(1.3rem,5vw,3rem) 0}
header,footer,section,form{min-width:0}header{margin-bottom:1.75rem}
h1,h2,p{margin:0}h1{font-size:clamp(1.8rem,5vw,3rem);line-height:1.1;letter-spacing:-.04em;margin:.55rem 0}
h2{font-size:1.1rem;margin-bottom:.75rem}
small,footer,summary,#context{font-size:.89rem;color:#48615c}header small{letter-spacing:.13em;font-weight:700}
.grid{display:grid;grid-template-columns:1fr 1.15fr;gap:1rem}
section,form{padding:clamp(1rem,3vw,1.65rem);border-radius:1rem;background:white;border:1px solid #d6e0d9}
label{display:block;font-weight:650;margin-bottom:1rem}label small{display:block;font-weight:400}
input,select,button{display:block;width:100%;min-width:0;font:inherit;border:1px solid #718a85;
border-radius:.5rem;padding:.7rem;background:white;color:inherit;margin-top:.4rem}
:focus-visible{outline:3px solid #d48829;outline-offset:3px}
button{background:#126556;border:0;color:white;cursor:pointer;font-weight:650}
button:hover{background:#0b493f}
#answer{background:#143e38;color:white;display:flex;flex-direction:column;justify-content:center}
#answer[data-state="stop"]{background:#603e25}
#result{font-size:clamp(1.45rem,3vw,1.95rem);font-weight:620;letter-spacing:-.025em;line-height:1.24}
#answer p+p{margin-top:.75rem}#status{font-size:.9rem;color:#e4efe5}
#facts{margin-top:1rem}#proof>div{border-top:1px solid #e1e9e3;padding:.75rem 0}
details{margin-top:.45rem}summary{cursor:pointer}pre{white-space:pre-wrap;overflow-wrap:anywhere;font-size:.86rem}
footer{padding:1rem .25rem}#validity{margin-top:.45rem;font-weight:650}
@media(max-width:620px){.grid{grid-template-columns:1fr}}
</style></head><body><main>
<header><small>AIM &nbsp; / &nbsp; FORMULARZ OFFLINE</small><h1 id="title"></h1>
<p id="context"></p><p id="validity"></p></header>
<div class="grid"><form id="form" autocomplete="off" novalidate>
<h2>Twoje dane</h2><div id="inputs"></div><button id="run" type="submit">Oblicz</button></form>
<section id="answer" aria-live="polite"><h2>Wynik</h2><p id="result"></p><p id="status"></p></section></div>
<section id="facts"><h2>Skąd pochodzą dane?</h2><div id="proof"></div></section>
<footer><p id="stamp"></p><details><summary>Źródła i wersja danych</summary><div id="sources"></div></details>
<p>Obliczenia odbywają się na tym urządzeniu. Plik nie pobiera zmian ze źródeł.</p></footer>
</main><script type="application/json" id="data">__DATA__</script><script>
"use strict";
const $=id=>document.getElementById(id);
const data=JSON.parse($("data").textContent);
let calendar;
try{calendar=new Intl.DateTimeFormat("en-US",{timeZone:data.zone,year:"numeric",month:"2-digit",day:"2-digit"})}
catch(e){$("run").disabled=true}
function dateNow(){
  const parts=calendar.formatToParts(new Date());
  return ["year","month","day"].map(k=>parts.find(p=>p.type===k).value).join("-");
}
const stale=(s,t)=>t<s.checked || t>s.expires;
let vm;
function execute(bytes){
  const m=data.model;
  if(bytes.length!==m.input)throw Error("Niewłaściwa długość rekordu.");
  if(!vm)vm=new WebAssembly.Instance(new WebAssembly.Module(
    Uint8Array.from(atob(m.wasm),c=>c.charCodeAt(0)))).exports;
  const mem=new Uint8Array(vm.memory.buffer);
  mem.set(bytes);
  const n=vm.run();
  if(n<=0 || n>m.output)throw Error("Program nie zwrócił pełnej decyzji.");
  return Array.from(mem.subarray(m.at,m.at+n));
}
function evaluateBinding(values){
  if(!values || typeof values!=="object" || Array.isArray(values) ||
     Object.keys(values).some(k=>!data.layout.some(f=>f.user && f.name===k)))
    throw TypeError("Możesz ustawić tylko pola oznaczone user=true.");
  const today=dateNow(),fields=Object.create(null),evidence=Object.create(null),bytes=[];
  const {item,day,zone,scope,manifest_sha256,stop}=data;
  const result={item,day,zone,scope,manifest_sha256,today,historical:day<today,simulated_today:false,
                fields,evidence,output:null,field:null};
  const refuse=(reason,field,decision="CLARIFY")=>({...result,decision,reason,field});
  if(stop && !stop.field)return {...result,...stop};
  for(const f of data.layout){
    const {name,type,unit,low,high}=f;
    if(f.user){
      const x=Object.hasOwn(values,name)?values[name]:null;
      if(x==null || x==="")return refuse("MISSING_FIELD",name);
      if(typeof x!=="string")return refuse("INVALID_TYPE",name);
      evidence[name]={origin:"user"};
      let n;
      if(type==="minute"){
        if(!/^(?:[01][0-9]|2[0-3]):[0-5][0-9]$/.test(x))return refuse("INVALID_TIME",name);
        n=Number(x.slice(0,2))*60+Number(x.slice(3));
      }else if(type==="integer"){
        if(!/^(?:0|[1-9][0-9]*)$/.test(x))return refuse("INVALID_INTEGER",name);
        n=Number(x);
      }else{
        if(!Object.hasOwn(f.values,x))return refuse("UNKNOWN_KEY",name);
        n=f.values[x];
      }
      if(n<low || n>high)return refuse("OUT_OF_RANGE",name);
      fields[name]={original:x,value:n,unit};
    }else{
      const p=JSON.parse(JSON.stringify(data.proof[name]));
      evidence[name]=p;
      for(const s of p.coverage)if(stale(s,today))s.state="STALE_SOURCE";
      for(const reason of ["UNREAD_SOURCE","STALE_SOURCE"]){
        if(p.coverage.some(c=>c.state===reason)){
          Object.assign(p,{claims:[],omitted:[],replaced:[],slots:[]});
          return refuse(reason,name,"ASK");
        }
      }
      if(!Object.hasOwn(data.fixed,name))return {...result,...stop};
      fields[name]={...data.fixed[name]};
    }
    const n=fields[name].value;
    for(let i=0;i<f.size;i++)bytes.push((n>>>(8*i))&255);
  }
  if(stop)return {...result,...stop};
  const output=execute(bytes);
  return {...result,decision:"HIT",reason:"EXECUTED",output,message:data.results[output[0]]??null};
}
function add(parent,tag,text){
  const el=document.createElement(tag);el.textContent=text;parent.append(el);return el;
}
const reasons={LOWER_RANK:"niższa ranga",EARLIER_START:"wcześniejszy początek",GENERAL_RULE:"reguła ogólna",
  INVALID_TIME:"Podaj godzinę w formacie GG:MM.",INVALID_INTEGER:"Podaj liczbę całkowitą bez jednostki i zer wiodących.",
  OUT_OF_RANGE:"Wartość poza zakresem.",UNKNOWN_KEY:"Wybierz wartość z listy.",MISSING_FIELD:"Uzupełnij pole.",
  STALE_SOURCE:"Dane poza okresem ważności. Poproś o aktualny plik.",CLOCK_CHANGE:"Dzień zmiany czasu. Wybierz inny dzień w projekcie.",
  CANCELLED:"Wpis został odwołany.",UNSUPPORTED_CONDITION:"Nie można potwierdzić warunku.",
  WRONG_DAY_OR_ZONE:"Godzina dotyczy innego dnia lub strefy.",WRONG_UNIT:"Jednostka źródła nie pasuje do pola.",
  UNREAD_SOURCE:"Źródło nie potwierdza pełnego odczytu.",NO_SOURCES:"Brak źródeł dla tego zakresu.",
  INVALID_DATE:"Nie można sprawdzić tego dnia w wybranej strefie.",UNKNOWN_CONDITION:"Nieznany warunek.",
  NO_CLAIM:"Brak potwierdzenia w źródłach.",TOO_MANY_CLAIMS:"Za dużo wpisów do porównania.",
  DIFFERENT_VALUES:"Sprzeczne dane w źródłach.",INVALID_INTERVAL:"Niepoprawny przedział godzin."};
function showProof(proofs,fields){
  $("proof").replaceChildren();
  for(const [name,p] of Object.entries(proofs)){
    const row=add($("proof"),"div","");
    const value=fields[name];
    add(row,"b",labels.get(name)+" · "+(value?value.original:"brak potwierdzenia"));
    if(p.origin==="user"){add(row,"small"," · Twoje dane");continue}
    if(p.slots.length>4)add(row,"p",p.slots.join(", "));
    for(const c of p.claims){
      const d=add(row,"details","");
      add(d,"summary",c.source_id+" / "+c.claim_id+" · pokaż cytat");
      add(d,"pre",c.quote);
    }
    for(const c of p.replaced)add(row,"p",c.claim_id+" · "+(c.fields?.value?.value??c.quote)+" · zastąpiony przez "+c.by.join(", "));
    for(const c of p.omitted)if(c.conflicting)add(row,"p",c.claim_id+" · "+c.value+" · "+reasons[c.reason]);
  }
  if(!$("proof").childElementCount)add($("proof"),"p","Ten rekord nie wymaga odczytu źródeł lub odczyt został wstrzymany.");
}
const inputs=new Map(),labels=new Map(data.layout.map(f=>[f.name,f.label]));
document.title=$("title").textContent=data.title;
$("context").textContent=data.item+" · "+data.scope+" · dzień sprawy "+data.day+" · "+data.zone;
$("stamp").textContent="Utworzono "+data.built+(data.expires?" · Dane ważne do "+data.expires:"")+" · "+data.zone;
add($("sources"),"p","Manifest SHA-256 · "+data.manifest_sha256);
for(const s of data.sources)add($("sources"),"p",s.id+" · "+s.checked+" – "+s.expires+" · "+s.sha256);
$("form").addEventListener("submit",e=>{e.preventDefault();refresh(true)});
$("form").addEventListener("input",()=>refresh(false));
for(const f of data.layout.filter(f=>f.user)){
  const label=add($("inputs"),"label",f.label);
  const time=f.type==="minute",choice=f.type==="enum";
  if(!choice)add(label,"small",time?"Godzina · GG:MM":(f.unit==="min"?"Minuty":"Dni")+" · "+Math.max(0,f.low)+" – "+f.high);
  const input=add(label,choice?"select":"input","");
  input.name=f.name;
  if(choice){
    add(input,"option","Wybierz…").value="";
    for(const k of Object.keys(f.values))add(input,"option",k).value=k;
  }else if(time)input.placeholder="np. 17:40";
  else{input.inputMode="numeric";input.placeholder="np. "+Math.max(f.low,Math.min(f.unit==="min"?35:1,f.high))}
  inputs.set(f.name,input);
}
let lastDay;
function refresh(submit){
  $("result").textContent=$("status").textContent="";
  $("proof").replaceChildren();
  if(!calendar){
    $("result").textContent="Przeglądarka nie obsługuje strefy czasu "+data.zone+". Obliczenia wstrzymane.";
    return;
  }
  const t=lastDay=dateNow(),expired=data.layout.some(f=>!f.user)&&data.sources.some(s=>stale(s,t));
  $("validity").textContent=(data.day<t?"Symulacja historyczna · ":"")+"Sprawdzenie "+t+
    (expired?" · STALE_SOURCE · Dane poza okresem ważności.":"");
  $("answer").dataset.state=expired?"stop":"wait";
  if(!submit){
    const problem=expired?"STALE_SOURCE":data.stop?.reason;
    $("result").textContent=problem?(reasons[problem]??"Brak obliczenia."):"Sprawdź dane i wybierz „Oblicz”.";
    if(problem){$("status").textContent=problem;$("answer").dataset.state="stop"}
    if(!expired)showProof(data.proof,data.fixed);
    return;
  }
  try{
    const r=evaluateBinding(Object.fromEntries(Array.from(inputs,([k,v])=>[k,v.value])));
    const ok=r.decision==="HIT";
    $("answer").dataset.state=ok?"ok":"stop";
    $("result").textContent=ok?(r.message??"Wynik AIM "+JSON.stringify(r.output)):(reasons[r.reason]??"Brak obliczenia.");
    $("status").textContent=ok?"HIT · "+JSON.stringify(r.output):r.decision+" · "+r.reason+(r.field?" · "+r.field:"");
    showProof(r.evidence,r.fields);
  }catch(e){$("result").textContent="Błąd obliczenia. "+e.message}
}
function checkDay(){if(calendar && lastDay!==dateNow())refresh(false)}
window.addEventListener("pageshow",checkDay);
document.addEventListener("visibilitychange",checkDay);
setInterval(checkDay,15000);
refresh(false);
</script></body></html>
"""
