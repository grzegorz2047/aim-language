// File and pixel contract shared with examples/lab5/mosaic.py.
export const palette = [
  ['Północ','152139'], ['Grafit','465064'], ['Kamień','969BAC'], ['Śnieg','F8F9F4'],
  ['Kawa','683E33'], ['Karmel','B67149'], ['Piasek','E7B880'], ['Wanilia','FFEBC2'],
  ['Wiśnia','931F49'], ['Mak','DF4041'], ['Koral','FF856C'], ['Piwonia','F5A7CD'],
  ['Mandarynka','EB7024'], ['Miód','F9AA27'], ['Cytryna','FFDC45'], ['Limonka','AED353'],
  ['Sosna','13504D'], ['Mech','318460'], ['Mięta','60CC9D'], ['Turkus','27ABBC'],
  ['Morze','24649D'], ['Niebo','81D6EF'], ['Śliwka','674280'], ['Lawenda','AE96EC'],
].map(([name,hex], id) => {
  const rgb = hex.match(/../g).map(s => parseInt(s,16));
  return {name, hex, rgb, color:'#'+hex, symbol:'ABCDEFGHJKLMNPRSTUVWXYZ2'[id],
          ink:rgb[0]*.3+rgb[1]*.6+rgb[2]*.1 < 134 ? '#fff' : '#101a23'};
});

export const edges = [24,40,56,72,96,120,160];
export const projectLimit = 512*1024;
const format = 'aim.mozaika/1';
const colors = palette.map(c=>c.hex);
const integer = (v, lo, hi) => Number.isInteger(v) && lo <= v && v <= hi;

export function settings(edge,level,allowed) {
  if (!edges.includes(edge) || !integer(level,0,2)) throw Error('Nieprawidłowe wymiary lub tryb przejść.');
  if (!Array.isArray(allowed) || allowed.length!==24 || !allowed.every(v=>v===0 || v===1)) {
    throw Error('Niepoprawna lista dostępnych kolorów.');
  }
  if (!allowed.includes(1)) throw Error('Zostaw przynajmniej jeden kolor.');
}

function editMap(edits, width, height, allowed) {
  if (!Array.isArray(edits) || edits.length > width*height) throw Error('Nieprawidłowa lista poprawek.');
  const result = new Map();
  for (const cell of edits) {
    if (!Array.isArray(cell) || cell.length!==3) throw Error('Nieprawidłowy zapis poprawki.');
    const [y,x,k] = cell;
    if (!integer(y,0,height-1) || !integer(x,0,width-1) || !integer(k,0,23) ||
        !allowed[k] || result.has(y*width+x)) throw Error('Błędne pole lub niedostępny kolor w poprawkach.');
    result.set(y*width+x,k);
  }
  return result;
}

export function readProject(bytes) {
  if (bytes.byteLength>projectLimit) throw Error('Projekt przekracza limit 512 KiB.');
  let doc;
  try {
    const text = new TextDecoder('utf-8',{fatal:true,ignoreBOM:true}).decode(bytes);
    doc = JSON.parse(text);
    // JSON.parse alone drops duplicate names and collapses 1.0 or 1e0 into 1.
    // The v1 schema has no nested objects and only accepts integer literals.
    const fields = new Set();
    let objects = 0;
    for (const [token] of text.matchAll(/"(?:\\.|[^"\\])*"\s*:?|\{|-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?/g)) {
      if (token[0]==='"') {
        if (!token.endsWith(':')) continue;
        const key = JSON.parse(token.slice(0,-1));
        if (fields.has(key)) throw Error();
        fields.add(key);
      } else if (token==='{' ? ++objects>1 : /[.eE]/.test(token)) throw Error();
    }
  } catch {
    throw Error('Nie można odczytać dokumentu projektu.');
  }
  if (!doc || Object.keys(doc).sort().join()!=='allowed,edits,format,height,level,palette,rgb,width' ||
      doc.format!==format || !Array.isArray(doc.palette) || doc.palette.length!==24 ||
      doc.palette.some((v,i)=>v!==colors[i])) throw Error('Nieobsługiwany format projektu lub inna paleta.');
  const {width,height,level,allowed,rgb} = doc;
  if (!integer(width,1,160) || !integer(height,1,160)) throw Error('Nieprawidłowe wymiary lub tryb przejść.');
  settings(Math.max(width,height),level,allowed);
  if (typeof rgb!=='string' || rgb.length!==4*width*height) throw Error('Nieprawidłowa długość danych RGB.');
  if (/[^A-Za-z0-9+/]/.test(rgb)) throw Error('Nieprawidłowe kodowanie danych RGB.');
  const pixels = Uint8Array.from(atob(rgb),c=>c.charCodeAt(0));
  return {width,height,level,allowed,rgb:pixels,edits:editMap(doc.edits,width,height,allowed)};
}

export function serialize(project) {
  const {width,height,allowed,level,rgb} = project;
  const edits = [...project.edits].sort(([a],[b])=>a-b).map(([p,k])=>[Math.floor(p/width),p%width,k]);
  let raw = '';
  for (let i=0;i<rgb.length;i+=4096) raw += String.fromCharCode(...rgb.subarray(i,i+4096));
  const result = JSON.stringify({format,width,height,level,palette:colors,allowed,rgb:btoa(raw),edits});
  if (result.length>projectLimit) throw Error('Projekt przekracza limit 512 KiB.');
  return result;
}

export function rounded(value) {
  return value%1===.5 ? Math.round(value/2)*2 : Math.round(value);
}

// Average columns, then rows. The desktop exchange itself uses the saved RGB
// cells verbatim and never decodes the original photograph a second time.
export function resize(source, edge) {
  const {width:w, height:h, rgb} = source;
  const width = Math.max(1,rounded(w*edge/Math.max(w,h)));
  const height = Math.max(1,rounded(h*edge/Math.max(w,h)));
  if (w===width && h===height) return {width,height,rgb:rgb.slice()};
  const columns = new Float32Array(h*width*3);
  for (let x=0;x<width;x++) {
    const a = Math.floor(x*w/width), b = Math.max(a+1,Math.floor((x+1)*w/width));
    for (let y=0;y<h;y++) {
      const col = (y*width+x)*3;
      for (let i=a;i<b;i++) {
        const pos=(y*w+i)*3;
        for (let c=0;c<3;c++) columns[col+c]+=rgb[pos+c];
      }
      for (let c=0;c<3;c++) columns[col+c]/=(b-a);
    }
  }
  const data = new Uint8Array(height*width*3);
  for (let y=0;y<height;y++) {
    const a=Math.floor(y*h/height), b=Math.max(a+1,Math.floor((y+1)*h/height));
    for (let i=0;i<width*3;i++) {
      let sum=0;
      for (let j=a;j<b;j++) sum=Math.fround(sum+columns[j*width*3+i]);
      data[y*width*3+i]=rounded(sum/(b-a));
    }
  }
  return {width,height,rgb:data};
}

export function withEdits(project,edits) {
  const ids = project.original.slice();
  for (const [index,k] of edits) {
    if (!integer(index,0,ids.length-1) || !integer(k,0,23) || !project.allowed[k])
      throw Error('Wybierz dostępny kolor i pole wzoru.');
    ids[index]=k;
  }
  const counts = Array(24).fill(0);
  for (const id of ids) counts[id]++;
  return {...project,edits,ids,counts};
}

export function correct(project,pos,color) {
  if (!integer(pos,0,project.ids.length-1)) throw Error('Pole poza granicami mozaiki.');
  if (color===project.ids[pos]) return project;
  const edits = new Map(project.edits);
  if (color===null || color===project.original[pos]) edits.delete(pos);
  else edits.set(pos,color);
  if (project.edits.get(pos)===edits.get(pos)) return project;
  return withEdits(project,edits);
}

export function reducePalette(counts) {
  const keep = counts.map((_,k)=>k).filter(k=>counts[k]).sort((a,b)=>counts[b]-counts[a] || a-b).slice(0,8);
  return palette.map((_,k)=>Number(keep.includes(k)));
}

export function readStock(text) {
  const stock=Array(24).fill(0), seen=new Set();
  const lines=text.trim().split(/\r?\n/);
  const extended=lines[0]==='symbol,nazwa,rgb,potrzeba,mam,brak';
  if (extended || lines[0].toLowerCase()==='symbol,mam') lines.shift();
  if (!lines.length || lines.length>24) throw Error('Podaj od 1 do 24 wierszy z symbolami kolorów.');
  for (const line of lines) {
    const fields=line.split(',').map(s=>s.trim());
    const index=palette.findIndex(c=>c.symbol===fields[0].toUpperCase());
    const n=fields[extended ? 4 : 1];
    if (fields.length!==(extended?6:2) || index<0 || seen.has(index) || !/^[0-9]{1,6}$/.test(n)) {
      throw Error('Podaj każdy symbol raz i liczbę od 0 do 999999, np. A,120.');
    }
    stock[index]=Number(n);
    seen.add(index);
  }
  return stock;
}

export function materials(counts,stock) {
  const rows=palette.map((c,k)=>({...c,need:counts[k],have:stock[k],buy:Math.max(0,counts[k]-stock[k])}));
  return {rows, missing:rows.reduce((n,r)=>n+r.buy,0),
    csv:['symbol,nazwa,rgb,potrzeba,mam,brak',...rows.map(r=>
      [r.symbol,r.name,'#'+r.hex,r.need,r.have,r.buy].join(','))].join('\r\n')+'\r\n'};
}
