import {materials,palette} from './project.mjs';

export function preview({ids,width,height},scale=12) {
  const canvas=document.createElement('canvas');
  canvas.width=width*scale;
  canvas.height=height*scale;
  const ctx=canvas.getContext('2d',{alpha:false});
  for (let i=0;i<ids.length;i++) {
    ctx.fillStyle=palette[ids[i]].color;
    ctx.fillRect(i%width*scale,Math.floor(i/width)*scale,scale,scale);
  }
  return canvas;
}

function el(parent,tag,text) {
  const child=document.createElement(tag);
  if (text!==undefined) child.textContent=text;
  parent.append(child);
  return child;
}

export function printSheets(root,project,title,stock) {
  const {width,height,ids,counts}=project;
  const {rows,missing}=materials(counts,stock);
  const pages=Math.ceil(width/24)*Math.ceil(height/24);
  root.replaceChildren();
  const cover=el(root,'section');
  el(cover,'small','Pracownia mozaiki · AIM');
  el(cover,'h1',title.slice(0,80));
  el(cover,'p','Siatka '+width+' × '+height+' · Koraliki '+ids.length+' · Kolory '+
    counts.filter(Boolean).length+' · Arkusze wzoru '+pages);
  const photo=el(cover,'img');
  photo.alt='Podgląd mozaiki';
  photo.src=preview(project,4).toDataURL();
  el(cover,'h2','Materiały · do kupienia '+missing+' szt.');
  const list=el(cover,'ul');
  for (const row of rows.filter(r=>r.need)) {
    const item=el(list,'li');
    const symbol=el(item,'i',row.symbol);
    symbol.style.setProperty('--color',row.color);
    symbol.style.setProperty('--label',row.ink);
    el(item,'span',row.name+' #'+row.hex);
    el(item,'b',row.need+' szt.');
    el(item,'span','brak '+row.buy);
  }
  el(cover,'footer','Użyj symboli także na wydruku czarno-białym. Jedno pole to jeden koralik. Przed zakupem sprawdź próbki producenta.');
  let current=0;
  for (let y=0;y<height;y+=24) for (let x=0;x<width;x+=24) {
    const sheet=el(root,'section');
    const right=Math.min(width,x+24), bottom=Math.min(height,y+24);
    el(sheet,'small','Arkusz '+(++current)+' / '+pages);
    el(sheet,'h2','Kolumny '+(x+1)+'–'+right+' · Wiersze '+(y+1)+'–'+bottom);
    el(sheet,'p','Zacznij od lewego górnego rogu. Numery pól dotyczą całego wzoru.');
    const table=el(sheet,'table');
    const head=el(table,'tr');
    el(head,'th');
    for (let col=x;col<right;col++) el(head,'th',col+1);
    for (let r=y;r<bottom;r++) {
      const row=el(table,'tr');
      el(row,'th',r+1);
      for (let col=x;col<right;col++) el(row,'td',palette[ids[r*width+col]].symbol);
    }
    el(sheet,'footer','Pracownia mozaiki · AIM · Objaśnienie symboli na pierwszej stronie.');
  }
  return photo;
}
