// Same grid boundaries, box means, rounding and 128-byte descriptor as lab8/dublety.py.
const grades=['Brak wskazania podobieństwa','Podobna para','Zgodna miniatura'];
const clamp=(x,low,high)=>Math.max(low,Math.min(high,x));

function dimensions(raw) {
  const view=new DataView(raw.buffer,raw.byteOffset,raw.length);
  if (raw.length<24) return null;
  if (view.getUint32(0)===0x89504e47 && view.getUint32(4)===0x0d0a1a0a &&
      view.getUint32(12)===0x49484452) return [view.getUint32(16),view.getUint32(20),'image/png'];
  if (view.getUint16(0)!==0xffd8) return null;
  for (let p=2;p+8<raw.length;) {
    if (raw[p++]!==255) break;
    const type=raw[p++];
    if (type===255) {p--; continue;}
    if (type===218 || type===217) break;
    const length=view.getUint16(p);
    if (length<2 || p+length>raw.length) break;
    if ([192,193,194,195,197,198,199,201,202,203,205,206,207].includes(type)) {
      return [view.getUint16(p+5),view.getUint16(p+3),'image/jpeg'];
    }
    p+=length;
  }
  return null;
}

function canvas(width,height) {
  const c=document.createElement('canvas');
  c.width=width; c.height=height;
  return c;
}

async function photo(raw, name, stamp=false) {
  const size=dimensions(raw);
  if (!size || !size[0] || !size[1] || size[0]*size[1]>16000000 || Math.max(...size.slice(0,2))>16384) {
    throw Error('Wybierz PNG lub JPEG do 16 megapikseli, maksymalnie 16 384 px na bok.');
  }
  let bitmap;
  try {
    bitmap=await createImageBitmap(new Blob([raw],{type:size[2]}),{imageOrientation:'from-image'});
    const scale=Math.min(1,2200/Math.max(bitmap.width,bitmap.height));
    const image=canvas(Math.max(1,Math.round(bitmap.width*scale)),Math.max(1,Math.round(bitmap.height*scale)));
    const ctx=image.getContext('2d',{alpha:false,willReadFrequently:true});
    ctx.fillStyle='white'; ctx.fillRect(0,0,image.width,image.height);
    ctx.drawImage(bitmap,0,0,image.width,image.height);
    if (stamp) {
      // An example of the same photograph annotated on one copy.
      ctx.strokeStyle='#fff9dc'; ctx.lineWidth=4;
      ctx.beginPath(); ctx.arc(735,64,33,0,2*Math.PI); ctx.stroke();
      ctx.beginPath(); ctx.moveTo(718,64); ctx.lineTo(731,77); ctx.lineTo(753,50); ctx.stroke();
    }
    const pixels=ctx.getImageData(0,0,image.width,image.height);
    return {image, name, width:bitmap.width, height:bitmap.height,
      small:grid(pixels,8), detail:grid(pixels,32)};
  } catch {
    throw Error('Nie można zdekodować zdjęcia. Wskaż inny plik PNG lub JPEG.');
  } finally { bitmap?.close(); }
}

export function grid({width,height,data},edge) {
  const result=new Uint8Array(3*edge*edge);
  const x=Math.max(width,edge), y=Math.max(height,edge);
  const at=(i,n)=>Math.floor(i*n/edge);
  for (let j=0; j<edge; j++) for (let i=0; i<edge; i++) {
    const l=at(i,x), r=at(i+1,x), t=at(j,y), b=at(j+1,y);
    let red=0,green=0,blue=0;
    for (let row=t; row<b; row++) {
      const rowOff=(height<edge?at(row,height):row)*width;
      for (let col=l; col<r; col++) {
        const pos=(rowOff+(width<edge?at(col,width):col))*4;
        red+=data[pos]; green+=data[pos+1]; blue+=data[pos+2];
      }
    }
    const area=(r-l)*(b-t), p=3*(j*edge+i);
    result[p]=Math.round(red/area);
    result[p+1]=Math.round(green/area);
    result[p+2]=Math.round(blue/area);
  }
  return result;
}

function contrast(rgb) {
  let total=0;
  const light=new Uint8Array(64);
  for (let i=0;i<64;i++) {
    const p=i*3;
    light[i]=Math.floor((rgb[p]+2*rgb[p+1]+rgb[p+2]+2)/4);
    total+=light[i];
  }
  const center=Math.round(total/64);
  return light.map(v=>clamp(v-center+128,0,255));
}

export function descriptor(a,b) {
  const left=contrast(a), right=contrast(b), result=new Uint8Array(128);
  for (let i=0;i<64;i++) {
    result[i]=Math.min(63, Math.abs(left[i]-right[i]));
    let diff=0;
    for (let p=3*i; p<3*i+3; p++) diff=Math.max(diff,Math.abs(a[p]-b[p]));
    result[i+64]=Math.min(63,diff);
  }
  return result;
}

export function details(a,b) {
  const contrast=[0,0];
  let total=0, peak=0, tint=0;
  for (let c=0;c<3;c++) {
    const diff=new Int16Array(1024);
    let l1=255,l2=255,h1=0,h2=0;
    for (let j=0;j<1024;j++) {
      const p=3*j+c;
      l1=Math.min(l1,a[p]); h1=Math.max(h1,a[p]);
      l2=Math.min(l2,b[p]); h2=Math.max(h2,b[p]);
      diff[j]=a[p]-b[p];
    }
    contrast[0]=Math.max(contrast[0],h1-l1);
    contrast[1]=Math.max(contrast[1],h2-l2);
    diff.sort();
    const median=(diff[511]+diff[512])/2;
    const offset=Number.isInteger(median) ? median : 2*Math.round(median/2);
    tint=Math.max(tint,Math.abs(offset));
    for (const n of diff) {
      const d=Math.abs(n-offset);
      total+=d; peak=Math.max(peak,d);
    }
  }
  const scaled=total*100/3072;
  const average=(scaled%1===.5 ? 2*Math.round(scaled/2) : Math.round(scaled))/100;
  const note=Math.min(...contrast)<20?'Mało szczegółów':tint>20?'Zmiana barwy':
    peak<=32 && average<=4?'Bliska para':'Sprawdź detale';
  return {peak,average,tint,note};
}

function difference(left,right) {
  const output=canvas(Math.min(1000,right.width),Math.min(900,right.height));
  const {width:w,height:h}=output;
  const ctx=output.getContext('2d',{willReadFrequently:true});
  function scaled(src) {
    ctx.drawImage(src,0,0,w,h);
    return ctx.getImageData(0,0,w,h);
  }
  const a=scaled(left), b=scaled(right);
  for (let i=0;i<a.data.length;i+=4) for (let c=0;c<3;c++) a.data[i+c]=4*Math.abs(a.data[i+c]-b.data[i+c]);
  ctx.putImageData(a,0,0);
  return output;
}

export async function init({$,task,open,asset,run,bindFile,download}) {
  const model=await open(await asset('pairs.onnx'));
  const canvases=[$('d-a'),$('d-b')];
  let pair,report,template,map,zoom=null,mapping=false;
  const positions=[];
  function draw() {
    canvases.forEach((canvas,i)=>{
      const source=i && mapping?map:pair[i].image;
      const {width:w,height:h}=source;
      const factor=Math.min(1000/w,650/h);
      const dx=(1000-w*factor)/2, dy=(650-h*factor)/2;
      positions[i]={dx,dy};
      canvas.width=1000; canvas.height=650;
      canvas.classList.toggle('zoomed',Boolean(zoom));
      const ctx=canvas.getContext('2d');
      const sx=zoom?clamp(zoom[0]-1/6,0,2/3):0;
      const sy=zoom?clamp(zoom[1]-1/6,0,2/3):0;
      const mag=zoom?3:1;
      ctx.drawImage(source,sx*w,sy*h,w/mag,h/mag,dx,dy,w*factor,h*factor);
    });
    $('d-mapping').setAttribute('aria-pressed',String(mapping));
    $('d-mapping').textContent=mapping?'Pokaż zdjęcie B':'Mapa różnic ×4';
    $('d-zoom').textContent=zoom?'Pełne kadry':'Powiększ środek ×3';
    const [a,b]=pair;
    const warning=mapping && a.width*b.height!==b.width*a.height
      ? 'Zdjęcia mają różne proporcje. Rozciągnięcie kadru A do rozmiaru B może uwydatnić różnice. ' : '';
    $('d-tip').textContent=warning+(zoom?'Powiększenie ×3. Kliknij ponownie, aby wrócić.':
      mapping?'Po prawej widać różnice kolorów ×4. Kliknij punkt, by zobaczyć szczegóły.':
      'Kliknij obraz, aby powiększyć ten sam punkt w obu kadrach.');
  }

  async function compare(photos) {
    const [a,b]=photos;
    const row=descriptor(a.small,b.small);
    const [label]=await run(model,row,128);
    if (label>2) throw Error('Model odrzucił parę.');
    const detail=details(a.detail,b.detail);
    pair=photos;
    report={format:'aim.dublety.web/1', photos:pair.map(({name,width,height})=>({name,width,height})),
            grade:grades[label], distance:row.reduce((x,y)=>x+y), ...detail};
    map=difference(a.image,b.image);
    zoom=null; mapping=false;
    pair.forEach(({name,width,height},i)=>{
      $('d-name-'+i).textContent=name+' · '+width+' × '+height;
    });
    $('d-grade').textContent=grades[label];
    $('d-note').textContent=detail.note+' · '+
      (label===2?'Zgodna miniatura nie gwarantuje identycznego pliku.':
      'Włącz mapę różnic lub powiększ wybrany punkt.');
    $('d-detail').textContent='Po korekcie barwy na siatce 32 × 32 · średnia różnica '+
      detail.average.toFixed(2).replace('.',',')+' · największa '+detail.peak;
    $('d-choice').selectedIndex=0;
    draw();
  }

  canvases.forEach((canvas,i)=>{
    bindFile('d-open-'+i,'d-file-'+i,task,async file=>{
      if (file.size>16*1024*1024) throw Error('Wybierz zdjęcie do 16 MiB.');
      const next=[...pair];
      next[i]=await photo(new Uint8Array(await file.arrayBuffer()),file.name);
      await compare(next);
    });
    canvas.onclick=e=>{
      if (!pair) return;
      const {dx,dy}=positions[i];
      const box=canvas.getBoundingClientRect();
      const x=((e.clientX-box.left)*1000/box.width-dx)/(1000-2*dx);
      const y=((e.clientY-box.top)*650/box.height-dy)/(650-2*dy);
      if (x<0 || x>=1 || y<0 || y>=1) return;
      zoom=zoom ? null : [x,y];
      draw();
    };
    canvas.onkeydown=e=>{
      if (e.key==='Enter'||e.key===' ') {
        e.preventDefault();
        $('d-zoom').click();
      }
    };
  });
  $('d-mapping').onclick=()=>{ mapping=!mapping; draw(); };
  $('d-zoom').onclick=()=>{ zoom=zoom?null:[.5,.5]; draw(); };
  $('d-report').onclick=()=>{
    const result={...report,decision:$('d-choice').value};
    download(new Blob([JSON.stringify(result,null,2)+'\n'],{type:'application/json'}),'dublety.json');
  };
  const demo=async ()=>{
    template??=await asset('harbor.png');
    await compare([await photo(template,'Latarnia'), await photo(template,'Latarnia ze znakiem',true)]);
  };
  $('d-demo').onclick=()=>task(demo);
  await demo();
}
