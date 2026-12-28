'use strict';
// Wszystkie wartości długości są liczbami całkowitymi wyrażonymi w 0,1 mm.
function makePlanner(binary) {
  const mod=new WebAssembly.Module(Uint8Array.from(atob(binary.data),c=>c.charCodeAt(0)));
  const {memory,run}=new WebAssembly.Instance(mod).exports;
  const heap=new Uint8Array(memory.buffer), data=new DataView(memory.buffer), at=binary.at;
  const word=offset=>data.getUint16(at+offset,true);
  const valid=n=>Number.isInteger(n)&&n>=1&&n<=65535;
  function examine(mask,length,buy) {
    data.setUint16(24,mask,true);
    data.setUint16(26,length,true);
    heap[29]=Number(buy);
    if(run()!==12)throw Error('Moduł AIM zwrócił niepoprawny wynik.');
    return heap[at] ? data.getUint32(at+8,true) : Infinity;
  }
  return function plan(sizes,available,shop,kerf) {
    if(!sizes.length||sizes.length>12||!sizes.every(valid)||available.length>6||
      !available.every(valid)||(shop!==null&&!valid(shop))||!Number.isInteger(kerf)||kerf<0||kerf>255)
      throw Error('Niepoprawne dane planu.');
    const full=(1<<sizes.length)-1;
    heap.fill(0,0,binary.input);
    sizes.forEach((v,i)=>data.setUint16(2*i,v,true));
    heap[28]=kerf;
    // AIM weryfikuje grupę i nadaje koszt. W JS składamy rozłączne grupy.
    const cache=new Map();
    function table(stock,buy=false) {
      const key=buy?-stock:stock;
      if(!cache.has(key)) {
        const cost=new Float64Array(full+1);
        for(let mask=1;mask<=full;mask++)cost[mask]=examine(mask,stock,buy);
        cache.set(key,cost);
      }
      return cache.get(key);
    }

    // Dowolna liczba nowych listew. Rozpatruj tylko grupy zawierające
    // pierwszą pozostałą część, by nie badać permutacji identycznych listew.
    let best=new Float64Array(full+1).fill(Infinity);
    best[0]=0;
    const buys=new Uint16Array(full+1);
    if(shop!==null) {
      const score=table(shop,true);
      for(let mask=1;mask<=full;mask++) {
        const first=mask&-mask;
        for(let group=mask;group;group=(group-1)&mask) {
          if(!(group&first))continue;
          const value=score[group]+best[mask^group];
          if(value<best[mask]) {
            best[mask]=value;
            buys[mask]=group;
          }
        }
      }
    }
    const onlyNew=Number.isFinite(best[full])?Math.floor(best[full]/16777216):null;

    // Każdy odcinek z domu można użyć co najwyżej raz. Kopia tablicy pozwala
    // też pominąć go, jeśli poprzednie rozwiązanie jest lepsze.
    const picked=[];
    for(const stock of available) {
      const score=table(stock),next=best.slice(),choice=new Uint16Array(full+1);
      for(let mask=1;mask<=full;mask++) {
        for(let group=mask;group;group=(group-1)&mask) {
          const value=score[group]+best[mask^group];
          if(value<next[mask]) {
            next[mask]=value;
            choice[mask]=group;
          }
        }
      }
      picked.push(choice);
      best=next;
    }
    if(!Number.isFinite(best[full]))return null;
    let remaining=full;
    const bars=[];
    function use(mask,stock,index) {
      if(!mask||(mask&remaining)!==mask||!Number.isFinite(examine(mask,stock,index===null)))
        throw Error('Nie można odtworzyć podziału.');
      const ids=sizes.map((_,i)=>i).filter(i=>mask&(1<<i));
      const bar={stock,index,ids,cuts:heap[at+1],made:word(2),lost:word(4),rest:word(6)};
      if(bar.stock!==bar.made+bar.lost+bar.rest||bar.made!==ids.reduce((sum,id)=>sum+sizes[id],0)||
         bar.cuts*kerf!==bar.lost||bar.cuts>ids.length||bar.cuts<ids.length-1)
        throw Error('Bilans materiału nie jest zgodny. Nie pokazujemy błędnego planu.');
      bars.push(bar);
      remaining^=mask;
    }
    for(let i=available.length-1;i>=0;i--) {
      const group=picked[i][remaining];
      if(group)use(group,available[i],i);
    }
    bars.reverse();
    while(remaining)use(buys[remaining],shop,null);
    const sum=k=>bars.reduce((s,b)=>s+b[k],0);
    return {bars,onlyNew,buy:bars.filter(b=>b.index===null).length,used:sum('stock'),made:sum('made'),
      rest:sum('rest'),lost:sum('lost'),cuts:sum('cuts'),checked:cache.size*full};
  };
}
