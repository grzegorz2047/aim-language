"""Bundle the public plan, evidence, and executable decision model. Never read lessons."""
import base64
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from aim_assistant20 import check, digest, encode
from aim_dialog21_js import JS
from aim_sources19_model import policy_pair
from aim_project21 import contract, current_day, public
import aim_facts21 as facts
import aim_sources19 as sources


def snapshot(path):
    before = facts._snapshot(path)
    plan, lex = public(path)
    info = facts.validate(path)
    check(info["ready"] and info["plan"] == plan and before[1], "Zweryfikuj źródła przed eksportem.")
    with TemporaryDirectory() as tmp:
        manifest = facts._stage(Path(tmp), before[1], before[2])
        data, raw, specs, rows, checks, pending = sources._load(manifest)
        check(not pending and all(x["state"] == "READ" for x in checks.values()), "Niepotwierdzone źródło.")
        links = sources._links(rows, specs)
    check(before == facts._snapshot(path) and (plan, lex) == public(path)
          and digest(raw) == info["review"]["manifest_sha256"], "Projekt zmienił się podczas eksportu.")
    receipts = []
    for sid, spec in sorted(specs.items()):
        status = checks[sid]
        receipts.append(dict(id=sid, scopes=spec["scopes"], sha256=status["source_sha256"],
                             checked=status["checked"], expires=status["expires"],
                             covered=sorted(status["covered"]) if "covered" in status else None))
    check(receipts, "Brak źródeł.")
    return dict(plan=plan, lex=lex, contract=contract(plan, lex), sources=receipts,
                claims=[dict(rows[k], targets=sorted(links[k])) for k in sorted(rows)],
                outcomes=sources.OUTCOMES, built=current_day(), expires=min(s["expires"] for s in receipts))


def pack(path, output=None, include=None, *, preview=False, title=None, confirm=None):
    path = Path(path)
    data = snapshot(path)
    names = [s["id"] for s in data["sources"]]
    report = dict(assistant=data["plan"]["name"], contract=data["contract"], sources=data["sources"],
                  claims=len(data["claims"]), built=data["built"], expires=data["expires"],
                  public="Plan, cały lexicon.json, wpisy, cytaty i model decyzji. Bez historii i prywatnych lekcji.",
                  include=" ".join("--include " + name for name in names))
    stale = [s["id"] for s in data["sources"] if not s["checked"] <= data["built"] <= s["expires"]]
    report.update(stale=stale, token=digest(encode([data, title]))[:24])
    if preview:
        check(confirm is None, "Wybierz podgląd albo potwierdzenie.")
        return report
    check(not stale, "Odśwież nieaktualne źródła przed eksportem: " + ", ".join(stale))
    check(confirm is None or confirm == report["token"], "Zmieniono dane. Sprawdź ponownie --preview.")
    check(sorted(include or []) == names, "Wybierz jawnie wszystkie źródła. Sprawdź --preview i powtórz --include ID.")
    target = Path(output) if output else path.with_suffix(".html")
    check(target.suffix.lower() == ".html", "Wybierz plik .html.")
    from frame_io import FrameProgram
    from aim_wasm import compile_plan
    model = FrameProgram(policy_pair()[0], ".safetensors")
    wasm, meta = compile_plan(model.plan, model.networks)
    data.update(title=title or data["plan"]["name"], model=dict(at=meta["at"],
                wasm=base64.b64encode(wasm).decode("ascii")))
    encoded = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    html = (TEMPLATE + JS + ENGINE + UI + "</script></body></html>\n").replace("__DATA__", encoded)
    blob = html.encode("utf8")
    with target.open("xb") as file:
        try:
            file.write(blob)
        except BaseException:
            file.close()
            target.unlink(missing_ok=True)
            raise
    return dict(report, output=str(target), bytes=len(blob))


ENGINE = r"""
const data=JSON.parse(document.getElementById("data").textContent), plan=data.plan;
const vm=new WebAssembly.Instance(new WebAssembly.Module(
  Uint8Array.from(atob(data.model.wasm), c=>c.charCodeAt(0)))).exports;
function vote(rows, unknown) {
  const starts=[...new Set(rows.map(r=>r.start))].sort(), values=new Map([["!cancel",1]]);
  const row=[Number(unknown)];
  for(const item of rows){
    if(!values.has(item.value))values.set(item.value,values.size+1);
    row.push(item.rank,starts.indexOf(item.start)+1,Number(item.condition!=="*"),values.get(item.value));
  }
  const bytes=new Uint8Array(vm.memory.buffer);
  bytes.fill(0,0,17); bytes.set(row);
  if(vm.run()!==2)throw Error("Niepoprawna decyzja Wasm");
  const code=bytes[data.model.at], mask=bytes[data.model.at+1];
  const [decision,reason]=data.outcomes[code];
  return {decision,reason,mask,evidence:rows.filter((_,i)=>mask&(1<<i)).map(r=>r.evidence)};
}
function readFact(goal,query,today){
  const {scope,intent,subject,condition,day}=query;
  const step={goal,query,evidence:[],coverage:[],slots:[],replaced:[],omitted:[],value:null,unit:null,mask:0};
  const stop=reason=>Object.assign(step,{decision:"ASK",reason});
  const matching=data.claims.filter(c=>c.scope===scope && c.intent===intent && c.subject===subject);
  for(const s of data.sources.filter(s=>s.scopes.includes(scope))){
    let state=matching.some(c=>c.source_id===s.id)?"CLAIMS":"REVIEWED_NO_CLAIM";
    if(today<s.checked || today>s.expires)state="STALE_SOURCE";
    else if(s.covered && !s.covered.some(([a,b,c])=>a===scope && b===intent && c===subject))state="UNREAD_SOURCE";
    step.coverage.push({source_id:s.id,source_sha256:s.sha256,checked:s.checked,expires:s.expires,state});
  }
  if(!step.coverage.length)return stop("NO_SOURCES");
  for(const reason of ["UNREAD_SOURCE","STALE_SOURCE"])
    if(step.coverage.some(c=>c.state===reason))return stop(reason);
  const active=matching.filter(c=>c.start<=day && (!c.end || day<=c.end)
    && (condition==="?" || c.condition==="*" || c.condition===condition));
  const targets=new Set(active.flatMap(c=>c.targets));
  step.replaced=active.filter(c=>targets.has(c.id)).map(c=>({...c.evidence,
    by:active.filter(a=>a.targets.includes(c.id)).map(a=>a.id)}));
  const current=active.filter(c=>!targets.has(c.id));
  step.slots=current.map(c=>c.id);
  if(current.length>4)return stop("TOO_MANY_CLAIMS");
  Object.assign(step,vote(current,condition==="?"));
  const winners=current.filter((_,i)=>step.mask&(1<<i)),winner=winners[0];
  step.omitted=current.filter((_,i)=>!(step.mask&(1<<i))).map(c=>({
    source_id:c.source_id,claim_id:c.id,value:c.value,conflicting:winners.some(w=>w.value!==c.value),
    reason:c.rank!==winner.rank?"LOWER_RANK":c.start!==winner.start?"EARLIER_START":"GENERAL_RULE"
  }));
  if(step.decision==="HIT"){
    step.value=winner.value; step.unit=winner.unit;
  }
  return step;
}
function dialogStep(state,text,today){
  const out=dialogTurn(plan,data.lex,state,text,today);
  Object.assign(out,{steps:[],value:null,contract:data.contract});
  if(out.decision!=="READY")return out;
  const {fields,goal,day}=out.state, target=plan.goals[goal];
  const chain=target.subject_kind==="goal"?[target.subject,goal]:[goal];
  let value=null;
  for(const name of chain){
    const g=plan.goals[name];
    const subject=g.subject_kind==="goal"?value:g.subject_kind==="field"?fields[g.subject]:g.subject;
    const step=readFact(name,{scope:fields[plan.scope],intent:g.intent,subject,
      condition:g.condition?fields[g.condition]:"?",day},today);
    out.steps.push(step);
    out.decision=step.decision; out.reason=step.reason;
    if(step.decision==="CLARIFY")return Object.assign(out,{decision:"ASK",reason:"CONDITION_MISMATCH"});
    if(step.decision!=="HIT")return out;
    const unit=Object.hasOwn(plan.fields,g.type)?"text":g.type;
    if(step.unit!==unit)return Object.assign(out,{decision:"ASK",reason:"UNIT_MISMATCH"});
    value=step.value;
    if(Object.hasOwn(plan.fields,g.type) && !plan.fields[g.type].includes(value))
      return Object.assign(out,{decision:"ASK",reason:"UNKNOWN_KEY"});
    out.unit=step.unit;
  }
  out.value=value;
  return out;
}
"""

TEMPLATE = r"""<!doctype html><html lang="pl"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline' 'wasm-unsafe-eval'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>Asystent AIM</title><style>
*{box-sizing:border-box}body{margin:0;color:#163333;background:#f4f4ed;font:17px/1.5 system-ui,sans-serif}
main{width:min(930px,94%);margin:auto;padding:20px 0 42px}nav,header,.row,.wrap{display:flex;align-items:center;gap:12px}
nav,header{justify-content:space-between}nav{margin:0 0 16px}nav b{font-size:21px;letter-spacing:-.7px}nav b span{font-size:14px;letter-spacing:0;font-weight:500;margin-left:10px}
header{background:#123d3a;color:white;padding:28px 34px;border-radius:20px 20px 0 0}
h1,h2,p{margin:0}h1{font-size:clamp(28px,5vw,43px);line-height:1.16;letter-spacing:-1.3px;overflow-wrap:anywhere}
header p{color:#d1ede0;max-width:510px;margin-top:8px}svg{width:148px;flex-shrink:0}
section{padding:24px 34px;background:white;border-radius:0 0 20px 20px}
h2,label{display:block;font-size:16px;font-weight:700;margin-bottom:8px}
.wrap{flex-wrap:wrap;gap:8px}button,input{font:inherit;border:1px solid #aebfb7;border-radius:11px;background:white;color:inherit;min-height:44px;padding:8px 14px}
button{color:#194c43;font-weight:600;cursor:pointer;font-size:15px}button:hover{background:#e5f5e8;border-color:#487e69}
:focus-visible{outline:3px solid #bf6623;outline-offset:3px}input{min-width:0;flex:1}
button.primary{background:#15634f;border:1px solid #15634f;color:white}button.primary:hover{background:#114c40}
#log{max-height:min(41vh,410px);overflow:auto;scrollbar-gutter:stable;overflow-wrap:anywhere}
.entry{margin:0 2px 14px;padding:16px 18px;background:#eff6f0;border-radius:14px}
.entry p{margin:4px 0}.entry small{color:#496861}.entry b{font-size:19px}
#examples:not(:empty){margin-bottom:20px}#tools{margin-top:14px}#tools button{background:#f3f5f2;min-height:36px;font-size:14px}
summary{cursor:pointer;color:#285d50;font-weight:600;font-size:15px;padding:7px 0}
pre{white-space:pre-wrap;overflow-wrap:anywhere;font-size:14px;border-left:3px solid #568c75;padding-left:12px}
footer{padding:14px 6px;font-size:14px;color:#52655e;overflow-wrap:anywhere}
#choices:not(:empty){margin-bottom:12px}#choices button{background:#ffedc8;color:#644413;border-color:#d5b571}
#intro{margin-bottom:16px}.help{font-size:14px;color:#45605a;margin-top:12px}
@media(max-width:600px){main{padding-top:12px}header,section{padding:18px}svg,nav b span{display:none}.row{align-items:stretch;flex-direction:column}.row input{width:100%}.wrap{gap:6px}button{padding:8px 11px}body{font-size:16px}}
</style></head><body><main>
<nav><b>AIM<span>Rozmowa offline</span></b><button id="reset">Nowa rozmowa</button></nav>
<header><div><h1 id="title"></h1><p id="subtitle"></p></div>
<svg viewBox="0 0 150 100" aria-hidden="true" fill="none" stroke-linecap="round">
<path d="M7 88H144" stroke="#fdf9dd" stroke-width="4"/><rect x="14" y="13" width="21" height="72" rx="4" fill="#9ad7bd"/>
<path d="M21 25H28M21 72H28" stroke="#13594e" stroke-width="4"/><rect x="39" y="30" width="15" height="55" rx="3" fill="#ffb365"/>
<rect x="58" y="6" width="27" height="79" rx="4" fill="#fff1d2"/><path d="M65 19H78M65 24H78M65 72H78" stroke="#875229" stroke-width="3"/>
<g transform="rotate(-19 110 86)"><rect x="110" y="19" width="20" height="66" rx="3" fill="#f3a18a"/><path d="M116 31H124M116 70H124" stroke="#7d3a32" stroke-width="3"/></g></svg></header>
<section><div id="intro"><h2>Zacznij od przykładu</h2><div class="wrap" id="examples"></div></div>
<div id="log" role="log" aria-live="polite"></div><div class="wrap" id="choices"></div>
<form><label for="question">Twoja wiadomość</label><div class="row"><input id="question" autocomplete="off" maxlength="1024" required placeholder="Wpisz pytanie lub dopowiedzenie"><button class="primary">Wyślij →</button></div></form>
<div id="tools" class="wrap"></div><p class="help">Kliknij pole z ×, aby je usunąć. Rozmowa znika po 15 minutach bezczynności lub po zamknięciu strony.</p>
<details><summary>Dostępne cele i polecenia</summary><div id="goals" class="wrap"></div><p class="help">/cel nazwa · /pole nazwa wartość · /usun nazwa · /dzien RRRR-MM-DD · /nowy</p></details></section>
<footer><p id="stamp"></p><details><summary>Dane dołączone do strony</summary><div id="docs"></div></details></footer>
</main><script type="application/json" id="data">__DATA__</script><script>
"""

UI = r"""
const $=id=>document.getElementById(id);
function el(root,tag,text){const e=document.createElement(tag);e.textContent=text;root.append(e);return e}
function btn(root,label,command){
  const b=el($(root),"button",label); b.type="button"; b.onclick=()=>send(command); return b;
}
function friendly(k,v){
  const values=data.lex.labels?.[k]?.values;
  if(values && Object.hasOwn(values,v))return values[v];
  return (k==="goal"?plan.goals[v]?.label:null) || v.replaceAll("_"," ");
}
function dateNow(){
  const parts=new Intl.DateTimeFormat("sv-SE",{timeZone:"Europe/Warsaw",year:"numeric",month:"2-digit",day:"2-digit"}).formatToParts(new Date());
  return ["year","month","day"].map(k=>parts.find(p=>p.type===k).value).join("-");
}
document.title=$("title").textContent=data.title;
$("subtitle").textContent=data.lex.description||"Zadaj pytanie, uzupełnij pola i sprawdź wpisy, z których wynika odpowiedź.";
$("stamp").textContent="Utworzono "+data.built+" · Najbliższy termin ważności "+data.expires+" · Europe/Warsaw";
for(const s of data.sources)el($("docs"),"p",s.id+" · "+s.checked+" – "+s.expires+" · SHA-256 "+s.sha256);
el($("docs"),"p","Plan i słownik · "+data.contract);
for(const [g,s] of Object.entries(plan.goals))btn("goals",s.label,"/cel "+g);
const examples=data.lex.examples||Object.values(plan.goals).map(s=>s.label);
for(const t of examples)btn("examples",t,t);
const reasons={STALE_SOURCE:"Dane straciły ważność. Sprawdź bieżące źródło lub pobierz nową stronę.",
  PERSON_CHANGE:"Zmieniasz osobę. Podaj dane od początku.",NEGATION:"Rozpoznano zaprzeczenie. Zadaj pytanie od początku.",
  MULTIPLE_GOALS:"Wybierz jeden cel.",AMBIGUOUS_FIELD:"Wybierz jedną wartość.",AMBIGUOUS_DAY:"Którą datę masz na myśli?",
  CONFIRM_FORM:"Potwierdź właściwą wartość.",YEAR_REQUIRED:"Podaj też rok, np. 29 lutego 2028.",GUARD:"To pytanie wymaga osobnego sprawdzenia. Rozpocznij od nowa.",NO_CLAIM:"Brak wpisu na ten dzień.",DIFFERENT_VALUES:"Źródła są sprzeczne.",
  INVALID_COMMAND:"Nieznane polecenie.",INVALID_DAY:"Sprawdź datę.",CANCELLED:"Ten wpis został odwołany."};
let state={}, timer, last=Date.now();
function reset(expired=false){
  clearTimeout(timer);state={};last=Date.now();
  for(const id of ["log","choices","tools"])$(id).replaceChildren();
  $("intro").hidden=false;$("question").value="";
  if(expired)el($("log"),"p","Sesja wygasła. Zacznij nową rozmowę.");
}
function send(text){
  if(Date.now()-last>=900000)reset(true);
  if(text.trim()==="/nowy"){reset();$("question").focus();return}
  last=Date.now();clearTimeout(timer);timer=setTimeout(()=>reset(true),900000);
  const out=dialogStep(state,text,dateNow());
  state=out.state;$("intro").hidden=true;$("question").value="";
  const entry=el($("log"),"div","");entry.className="entry";
  el(entry,"small",text+" · "+state.day);
  const key=out.missing_field;
  const question=data.lex.labels?.[key]?.question;
  const msg=out.decision==="HIT"?out.value:reasons[out.reason] ||
    (out.decision==="CLARIFY"?question||(key==="goal"?"Wybierz cel.":"Wybierz wartość pola „"+key+"”."):"Nie rozpoznaję całego pytania. Wybierz cel i podaj pola.");
  el(el(entry,"p",""),"b",msg);
  if(out.inherited.length)el(entry,"small","Z rozmowy · "+out.inherited.map(k=>friendly(k,state.fields[k])).join(", "));
  const proof=out.steps.flatMap((s,i)=>s.evidence.map(e=>({e,s,i})));
  const why={LOWER_RANK:"niższa ranga",EARLIER_START:"wcześniejszy początek",GENERAL_RULE:"reguła ogólna"};
  for(const s of out.steps){
    if(s.slots.length>4)el(entry,"p","Za dużo wpisów · "+s.slots.join(", "));
    for(const c of s.replaced)el(entry,"p",c.claim_id+" · "+(c.fields?.value?.value??c.quote)+" · zastąpiony przez "+c.by.join(", "));
    for(const c of s.omitted)if(c.conflicting)el(entry,"p",c.claim_id+" · "+c.value+" · "+why[c.reason]);
  }
  if(proof.length){
    const d=el(entry,"details","");el(d,"summary","Pokaż źródła ("+proof.length+")");
    for(const {e,s,i} of proof){
      el(d,"p",(i+1)+". "+plan.goals[s.goal].label+" · "+e.source_id+" / "+e.claim_id);
      el(d,"pre",e.quote);
    }
    d.ontoggle=()=>{if(d.open)$("log").scrollTop=entry.offsetTop-$("log").offsetTop};
  }
  $("choices").replaceChildren();$("tools").replaceChildren();
  if(out.decision==="CLARIFY"){
    for(const v of out.options)btn("choices",friendly(key,v),key==="day"?"/dzien "+v:key==="goal"?"/cel "+v:"/pole "+key+" "+v);
    if(key==="goal")btn("choices","Żaden z tych celów","/nowy");
  }else if(out.decision==="ASK" && !state.goal){
    for(const [g,s] of Object.entries(plan.goals))btn("choices",s.label,"/cel "+g);
  }
  for(const [k,v] of Object.entries(state.fields))btn("tools",k+" · "+friendly(k,v)+" ×","/usun "+k);
  if(state.goal)el($("tools"),"small",plan.goals[state.goal].label);
  $("log").scrollTop=$("log").scrollHeight;
  $("question").focus({preventScroll:true});
}
$("reset").onclick=()=>send("/nowy");
document.querySelector("form").onsubmit=e=>{e.preventDefault();if($("question").value.trim())send($("question").value)};
document.addEventListener("visibilitychange",()=>{if(Date.now()-last>=900000)reset(true)});
"""
