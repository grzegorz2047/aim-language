'use strict';
// Dekoracyjne winiety. Do SVG trafiają tylko kształty z lokalnego katalogu.
function dishArt(kind, components) {
  const picture=document.createElement('span');
  picture.className='paint '+kind;
  const circle=(x,y,r,fill)=>'<circle cx="'+x+'" cy="'+y+'" r="'+r+'" fill="'+fill+'"/>';
  const place=(art,x,y,angle=0,scale=1)=>'<g transform="translate('+x+' '+y+') rotate('+angle+') scale('+scale+')">'+art+'</g>';
  const olive='#315745',sage='#659154',light='#fbf1ce',berry='#c14025';
  const leaf='<path d="M-1 1Q-19 -16 -2 -32Q16 -18 -1 1" fill="'+sage+'"/><path d="M-1 4L-2 -23M-2 -8L5 -15M-2 -13L-7 -18" stroke="'+olive+'" fill="none" stroke-width="1.5"/>';
  const tomato=circle(0,0,16,'#c74322')+circle(0,0,14,'#f57848')+
    [0,120,240].map(a=>place('<path d="M0 -3Q-14 -12 0 -12Q14 -12 0 -3" fill="#aa391f"/>'+circle(1,-8,1.3,'#ffb96a'),0,0,a)).join('');
  const banana=circle(0,0,13,'#edc167')+circle(0,0,11,'#ffeaac')+
    [0,120,240].map(a=>place(circle(0,-3,1.6,'#a86b40'),0,0,a)).join('');
  const toast='<path d="M-32 -17C-53 -55 54 -55 34 -15L34 36Q32 42 21 41L-30 38Q-34 37 -33 28Z" fill="#884021"/>'+
    '<path d="M-30 -19C-52 -56 53 -56 31 -17L31 34L-31 34Z" fill="#cd7938"/><path d="M-25 -18C-43 -47 43 -49 26 -18L26 28L-25 28Z" fill="#f3c477"/>'+
    '<path d="M-13 12L4 -11M0 22L17 -2M-20 1L0 -23" stroke="#de9956" stroke-width="4" stroke-linecap="round"/>';
  const fork='<path d="M-7 -52V-36Q-7 -27 0 -27T7 -36V-52M0 -52V-26" fill="none" stroke="#36645a" stroke-width="3"/><path d="M-2 -28L-4 49Q0 57 4 49L2 -28Z" fill="#36645a"/>';
  const spoon='<ellipse cx="0" cy="-35" rx="12" ry="19" fill="#9c6746"/><ellipse cx="-1" cy="-38" rx="9" ry="13" fill="#b57b51"/><path d="M-2 -18L-4 51Q0 58 4 51L2 -18Z" fill="#9c6746"/>';
  const sweet=kind==='apple'||kind==='banana';
  let body='';
  if(kind==='toast') {
    let slice=toast;
    if(components.cheese) slice+='<path d="M-27 -20L21 -25L26 20L-18 25Z" fill="#ffdd71"/>';
    if(components.tomato) slice+=place(tomato,-7,-11,0,1.1)+place(tomato,7,9,25);
    if(components.banana) slice+=place(banana,-4,-16)+place(banana,7,0)+place(banana,-8,14);
    if(components.beans||components.mushroom) {
      for(let i=0;i<11;i++) slice+=place('<ellipse rx="7" ry="10" fill="'+(components.beans?light:'#b07651')+'"/>',i*29%42-19,i*37%44-20,i*20);
    }
    if(!components.banana) slice+=place(leaf,5,2,47,.65);
    body=place(slice,-25,-2,-12,.93)+place(slice,25,1,13,.97);
  } else if(sweet) {
    body=circle(0,0,55,'#eed598')+circle(0,-1,50,'#fff6dc');
    for(let i=0;i<45;i++) {
      body+=place('<ellipse rx="4" ry="2.4" fill="'+['#b57443','#d99c57','#e6bc7e'][i%3]+'"/>',15+28*Math.cos(1.7*i),24*Math.sin(i*.68)+10,i*27);
    }
    for(let i=0;i<5;i++) {
      const apple='<path d="M-32 0Q0 -30 32 0Q0 -11 -32 0" fill="#fde7ad"/><path d="M-32 0Q0 -28 32 0" fill="none" stroke="#bc4732" stroke-width="3"/>';
      body+=place(kind==='banana'?banana:apple,kind==='banana'?-25+Math.cos(i)*8:-16+i*3,-25+i*12,kind==='banana'?i*30:-35+i*4,.98);
    }
    body+=place(leaf,21,-14,-30,.7)+place(leaf,21,-14,44,.8);
  } else if(kind==='wrap') {
    const roll='<rect x="-20" y="-44" width="40" height="88" rx="7" fill="#f5cb86"/><path d="M-20 -33L14 17L-20 36Z" fill="#ffedc5"/>'+
      '<ellipse cy="-39" rx="20" ry="9" fill="#96603b"/>'+place(leaf,-6,-37,-20,.7)+place(leaf,2,-37,40,.6)+place(tomato,2,-39,0,.54)+
      '<path d="M-16 8L0 -1M-15 18L6 6M-7 24L13 14" stroke="#cc945c" stroke-width="4"/>';
    body=place(roll,-24,5,-18)+place(roll,20,7,9);
  } else {
    body=circle(0,0,55,kind==='pasta'?'#ffcd79':'#afbc70');
    for(let i=0;i<33;i++) {
      const path=kind==='pasta'?'<path d="M-15 4Q-12 -9 0 -3T14 -4" fill="none" stroke="#fff1bc" stroke-width="6" stroke-linecap="round"/>':
        components.beans||components.peas?circle(0,0,8,'#dc9c53')+circle(-1,-1,6,'#ffe7b0'):place(leaf,0,7,10,.65);
      body+=place(path,Math.cos(i*2.39)*Math.sqrt(i)*8,Math.sin(i*2.39)*Math.sqrt(i)*8,38*i);
    }
    if(components.tomato||components.pepper) body+=place(tomato,-14,15)+place(tomato,22,-18,89,.85)+place(tomato,-22,-20,42,.66);
    body+=place(leaf,8,7,-24)+place(leaf,9,7,55,.88)+place(leaf,6,6,166,.7);
  }
  const decoration=place(leaf,-139,38,53,.65)+place(leaf,-139,38,-18,.61)+
    [[-121,-39],[-132,-27],[111,35],[123,48],[132,31],[119,-45],[-112,62]].map(([x,y],i)=>circle(x,y,2+i%2,i%2?berry:'#b57b51')).join('');
  picture.innerHTML='<svg aria-hidden="true" viewBox="0 0 320 156"><g transform="translate(160 77)">'+
    '<path d="M-96 -110L-33 -110L-112 114L-175 114Z" fill="#fffdf5" opacity=".48"/>'+
    '<path d="M-82 -110L-161 114M-75 -110L-154 114" stroke="#fff" opacity=".9" stroke-width="3"/>'+
    decoration+place(sweet?spoon:fork,91,2,9)+circle(4,5,70,'#54342729')+circle(0,0,70,'#fffdf3')+
    '<circle r="65" fill="none" stroke="#326053" stroke-width="3"/><circle r="58" fill="#f6edce" stroke="#ecdcb8" stroke-width="1.5"/>'+
    body+'</g></svg>';
  return picture;
}
