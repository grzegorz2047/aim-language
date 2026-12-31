"""Portable page for plain recurrent AIM networks. Uses their sparse open weights."""
import html
import json

import numpy as np


def sequential(path):
    from aim_lang.frames.program import frame_source, plan_source, kind
    from aim_lang.records.extensions import source_kind
    if path.suffix.lower() == ".aim":
        return not (frame_source(path) or plan_source(path) or source_kind(path.read_text("utf-8-sig")))
    if path.suffix.lower() == ".safetensors" and kind(path) is None:
        from safetensors import safe_open
        with safe_open(str(path), framework="np") as file:
            return {"h0","b"} <= set(file.keys())
    return False


def weights(path):
    from aim_lang.core.compiler import compile_source
    from aim_lang.core.contracts import load_tensors
    from aim_lang.core.runtime import prepare_cell, steps_per_token
    from aim_lang.core.sparse import compress
    if path.suffix.lower() == ".aim":
        params = compile_source(path.read_text("utf-8-sig"), base_dir=path.parent, optimize=True, layout="sparse")
    else:
        params = load_tensors(path.read_bytes())
    h, _, b, _, models = prepare_cell(params)
    if models:
        raise ValueError("Strona sekwencyjna nie obsługuje dodatkowych klasyfikatorów. Użyj ramki.")
    if any(not np.isfinite(t).all() for t in params.values()):
        raise ValueError("Nieskończone wagi.")
    packed = compress(params)
    if sum(t.size for t in packed.values()) > 2_000_000:
        raise ValueError("Zbyt duża sieć do osadzenia w stronie.")
    def edges(k):
        return [packed[k+"."+part].tolist() for part in ("row","col","values")]
    return dict(h=h.tolist(), b=b.tolist(), w=edges("W"), v=edges("V"),
                budget=steps_per_token(params), checked="steps_per_token" in params)


def page(path, title):
    config = weights(path)
    body = TEMPLATE.replace("@DATA@", json.dumps(config, separators=(",", ":"), allow_nan=False))
    return body.replace("@TITLE@", html.escape(title or path.stem)), dict(
        kind="sequential", states=len(config["h"]), neurons=len(config["b"]))


TEMPLATE = r"""<!doctype html>
<html lang="pl"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>@TITLE@ • AIM</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f4f6f1;color:#143632;font:17px/1.5 system-ui}
main{width:min(92%,700px);margin:7vh auto;overflow-wrap:anywhere}
h1{font-size:clamp(2rem,7vw,3rem);margin:.3em 0;letter-spacing:-.04em}h2{font-size:1.15rem}
label,button,select{font-weight:600}textarea,button,select,pre{font:inherit;border:1px solid #9aafa8;border-radius:12px;padding:12px}
textarea,pre{font:16px/1.5 monospace;width:100%;margin:12px 0;white-space:pre-wrap;overflow-wrap:anywhere}
textarea{min-height:110px;resize:vertical}pre{background:white;min-height:80px}button{background:#086756;color:white;cursor:pointer}
div{display:flex;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap}
small{color:#4b6b63}#status{max-width:100%}select{background:white}
</style><main><small>AIM • program offline</small><h1>@TITLE@</h1>
<div><label for="input">Wejście</label><select id="mode" aria-label="Format danych"><option value="text">Tekst UTF-8</option><option value="bytes">Bajty</option></select></div>
<small>Do 4096 bajtów. Przy dużych modelach wcześniej może zadziałać limit pracy.</small><textarea id="input" placeholder="Możesz zostawić puste" spellcheck="false"></textarea>
<div><button id="run">Uruchom</button><small id="status" role="status"></small></div>
<h2>Wynik</h2><pre id="output" aria-live="polite"></pre>
<details><summary>Bajty odpowiedzi</summary><pre id="raw"></pre></details>
<p><small>Wagi i wykonawca są w tym pliku. Zawartość pola zostaje w przeglądarce.</small></p></main>
<script>
'use strict';
const net=@DATA@;
const byId=id=>document.getElementById(id);
function mm(x,[row,col,val],dest){
 dest.fill(0);
 for(let i=0;i<row.length;i++)dest[col[i]]+=Math.fround(x[row[i]]*val[i]);
}
function predict(data){
 if(data.length>4096)throw Error('Podaj do 4096 bajtów.');
 const n=net.h.length,b=net.b,x=new Float32Array(n+9);
 const relu=new Float64Array(b.length),z=new Float64Array(n+11);
 const work=net.w[0].length+net.v[0].length+n+b.length;
 const limit=Math.min(net.budget*(1+data.length),Math.floor(60000000/work),1000000);
 x.set(net.h);
 let pos=0;const out=[];
 for(let step=0;step<limit;step++){
  const token=data[pos]??256;
  for(let k=0;k<9;k++)x[n+k]=(token>>k)&1;
  mm(x,net.w,relu);
  for(let i=0;i<b.length;i++)relu[i]=Math.max(0,Math.fround(Math.fround(relu[i])+b[i]));
  mm(relu,net.v,z);
  for(let i=0;i<z.length;i++)z[i]=Math.fround(z[i]);
  for(let i=0;i<n;i++)x[i]=z[i];
  if(z[n+8]){
   let value=0;
   for(let j=0;j<8;j++)value+=z[n+j]*(1<<j);
   if(!Number.isInteger(value)||value<0||value>255)throw Error('Błędny bajt odpowiedzi.');
   if(out.length>=65536)throw Error('Wynik przekroczył 64 KiB.');
   out.push(value);
  }
  if(z[n+9]&&++pos>data.length)throw Error('Wyczerpano wejście.');
  if(z[n+10]){
   if(net.checked&&z[n+10]!==1)throw Error('Kod błędu programu '+(z[n+10]-1));
   return Uint8Array.from(out);
  }
 }
 throw Error('Osiągnięto limit pracy lub zabrakło sygnału STOP. Użyj krótszego wejścia lub aim run.');
}
function run(){
 byId('raw').textContent=byId('output').textContent='';
 try{
  const input=byId('input').value;
  let data;
  if(byId('mode').value==='text')data=new TextEncoder().encode(input);
  else{
   const a=input.trim()?input.trim().split(/\s+/):[];
   if(a.some(t=>!/^\d{1,3}$/.test(t)||Number(t)>255))throw Error('Podaj bajty 0–255 oddzielone spacjami.');
   data=Uint8Array.from(a);
  }
  const bytes=predict(data);
  byId('output').textContent=new TextDecoder().decode(bytes);
  byId('raw').textContent=bytes.join(' ');
  byId('status').textContent='Wykonano lokalnie • '+bytes.length+' B';
 }catch(e){byId('status').textContent=e.message}
}
byId('run').onclick=run;run();
</script></html>"""
