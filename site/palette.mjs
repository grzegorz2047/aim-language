export const palette = Array.from({length:100},()=>[0,0,0,255]);
function rgb(hex) { return hex.match(/../g).map(s=>parseInt(s,16)); }
function gradient(a,b,from,to) {
  const left=rgb(from), right=rgb(to);
  for (let i=a;i<=b;i++) for (let k=0;k<3;k++) {
    const v = left[k]+(right[k]-left[k])*(i-a)/(b-a);
    palette[i][k] = v%1===0.5 ? Math.round(v/2)*2 : Math.round(v);
  }
}
gradient(10,19,'091432','34447d');
gradient(20,25,'444983','ec8896');
gradient(25,29,'ec8896','ffcbb0');
gradient(30,39,'1e617f','249e9e');
gradient(40,49,'50dbc0','b2ffd0');
gradient(50,59,'385589','101e45');
gradient(60,69,'5c89ad','2b527d');
[71,72,75,80,81,82,88,89,90,91,92].forEach((i,k)=>{
  const colors = '575789 c2b9df 263560 fff4c4 ffb896 e3fbff fdb8aa ffba65 09132e 331c3b b44c56';
  palette[i] = [...rgb(colors.split(' ')[k]),255];
});
