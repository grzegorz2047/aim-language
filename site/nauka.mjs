import {machine,world,natural,le,plain,measure,night,add,deck,observations,auditLesson} from './lekcje.mjs';
const $=id=>document.getElementById(id);
const stage=$('stage'), pick=$('pick');
let run,modules;
const names={
 obserwacja:['Czy wystarczy 17 pomiarów?','Próba do planu AIM 15.0 • Trzy kruche paczki zajęły 9 minut. Model proponuje zmianę z 2 do 3 minut za sztukę. Dla 26 z 342 zamówień zmienia odpowiedź na pytanie „Czy zdążę w 15 minut?”.'],
 paczki:['Czy zdążę w 15 minut?','Cztery zamówienia już zmierzono. Sprawdź prognozę dla swojego zestawu i zobacz, o jaki pomiar poprosi model. Wszystkie dane pochodzą z symulatora.'],
 wagi:['Jak zmieniają się wagi?','Przejdź od modelu N0 do N3. Zobacz, dlaczego mniejszy błąd czasu może prowadzić do gorszej decyzji. Zmiany pozostają w tej sesji.'],
 odjazd:['Za ile odjazd?','Godzina na zegarze, czas oczekiwania i czas podróży to trzy różne odpowiedzi. Porównaj je na trasie przez północ.'],
 miary:['Dwie miary','Przelicz przepis bez zgadywania, ile gramów ma uniwersalna szklanka. Jedna linia oznacza jeden składnik.'],
 krok:['Po jednym kroku','Umów się z programem na hasło „wolne tempo”. Jednorazowe użycie nie zapisuje preferencji.'],
 podpowiedz:['Dlaczego to pole?','Zmień cztery cechy i zobacz, co zdecydowało o sugestii. Pierwsze trzy oznaczają wyjazd, powrót i nocleg. Ostatnia oznacza godzinę.'],
 lista:['Dodane naprawdę?','Sprawdź, co się dzieje, gdy lista została zapisana, ale odpowiedź zaginęła. Przykład pracuje na dwóch fikcyjnych listach w pamięci.'],
 okno:['Nocne okno','Kiedy zacząć trzygodzinny cykl o stałym poborze? Porównaj wszystkie 13 możliwych startów między północą a trzecią.'],
 cofnij:['Cofnij wykonanie','Zadanie powtarza się codziennie. Wykonanie przesuwa termin o jeden dzień. Cofnięcie powinno przywrócić termin, także po ponownym otwarciu.'],
 talie:['Rozdziel talie','Dwie talie o tej samej nazwie, 12 starych fiszek i 13 000 nowych. Zdecyduj, co zrobić z kartami o niejednoznacznym pochodzeniu.']
};
for(const [id,[title]] of Object.entries(names))pick.add(new Option(title,id));
const button=(id,label,primary=false)=>'<button type="button" id="'+id+'" class="'+(primary?'primary':'')+'">'+label+'</button>';
const input=(id,label,val,min=0,max=255)=>'<label>'+label+'<input id="'+id+'" type="number" step="1" min="'+min+'" max="'+max+'" value="'+val+'"></label>';
const num=(id)=>natural($(id).value,+$(id).max,+$(id).min);
const output=(id='out')=>'<output id="'+id+'" aria-live="polite"></output>';
const row=(...body)=>'<div class="row">'+body.join('')+'</div>';
const actions=(...body)=>'<div class="actions">'+body.join('')+'</div>';
const text=(id,value)=>{$(id).textContent=value};
function block(title,html,wide=false){return '<section'+(wide?' class="wide"':'')+'><h2>'+title+'</h2>'+html+'</section>'}
function ui(html){stage.className='grid';stage.innerHTML=html}
function guard(fn){
 return ()=>{text('alert','');try{fn()}catch(e){text('alert',e.message);if($('out'))text('out','')}};
}
function bind(id,fn){$(id).onclick=guard(fn)}
function auto(fn){stage.oninput=guard(fn);guard(fn)()}
function save(name,bytes){
 const a=document.createElement('a');a.download=name;a.href=URL.createObjectURL(new Blob([bytes]));a.click();
 setTimeout(()=>URL.revokeObjectURL(a.href),3000);
}
function download(name){
 const details=document.createElement('details');details.className='wide';
 details.innerHTML='<summary>Źródło i otwarte wagi</summary><pre></pre>'+actions(...['aim','safetensors','onnx'].map(ext=>button('get-'+ext,'Pobierz .'+ext)));
 stage.append(details);
 details.querySelector('pre').textContent=modules[name].source;
 for(const [ext,key] of [['aim','source'],['safetensors','safe'],['onnx','onnx']]){
  bind('get-'+ext,()=>save(name+'.'+ext,key==='source'?modules[name][key]:Uint8Array.from(atob(modules[name][key]),c=>c.charCodeAt(0))));
 }
}
function packs(){
 const lab=world(run);
 ui(block('Twoje zamówienie',row(input('a','Zwykłe',1,0,6),input('b','Kruche',3,0,6),input('c','Prezentowe',1,0,6))+
 '<label>Dokładność wszystkich pomiarów<select id="tolerance"><option value="0">Dokładny zegar</option><option value="1">Błąd odczytu do ±1 min</option></select></label>'+
 '<div class="metric" id="forecast"></div>'+output())+
 block('Następne pytanie',output('question')+row(input('reading','Twój odczyt w minutach',10,1,166))+
 actions(button('read','Użyj odczytu'),button('simulate','Zmierz w symulatorze',true),button('back','Cofnij'))+'<p id="feedback"></p>')+
 block('Wszystkie 342 zamówienia','<div class="stripe" aria-hidden="true"><i></i><i></i><i></i></div>'+output('summary')+
 '<p id="observations"></p><p>Program wybiera największą rozpiętość prognoz, a przy remisie najmniejszą liczbę paczek. Zgodność hipotez zależy od dokładności pomiarów. Wyniki weryfikujemy z fikcyjnym procesem pakowania.</p><a href="#wagi">Przejdź do zmiany wag →</a>',true));
 let extra=[],ask=null;
 function render(){
  const o=['a','b','c'].map(num),r=lab.predict(o,+$('tolerance').value,extra);
  ask=extra.length<4?r.ask:null;
  $('simulate').disabled=$('reading').disabled=$('read').disabled=!ask;
  $('back').disabled=!extra.length;
  text('observations','Zapisane pomiary (zwykłe, kruche, prezentowe) • '+[...observations,...extra].map(v=>'('+v.slice(0,3).join(', ')+') → '+v[3]+' min').join('   ·   '));
  document.querySelector('.stripe').hidden=!!r.conflict;
  if(r.conflict){
   text('forecast','Konflikt');text('out','Żadna z 2916 reguł nie pasuje do tych danych.');
   text('question','Sprawdź pomiar albo dodaj brakującą cechę.');text('summary','Wstrzymano wszystkie decyzje.');return;
  }
  const [lo,hi]=r.range;
  text('forecast',(lo===hi?lo:lo+'–'+hi)+' min');
  text('out',hi<=15?'Tak, zmieścisz się w limicie.':lo>15?'Nie zdążysz w 15 minut.':'Potrzebuję dodatkowych danych.');
  text('summary','Zgodne hipotezy • '+r.n+' z 2916\nTak • '+r.yes+'     Nie • '+r.no+'     Bez decyzji • '+r.unknown+'\nBłędne decyzje w symulatorze • '+r.errors);
  document.querySelectorAll('.stripe i').forEach((el,i)=>{const v=[r.yes,r.no,r.unknown][i];el.hidden=!v;el.style.flexGrow=String(v)});
  text('question',ask?'Ile minut zajmuje spakowanie zestawu ('+ask.join(', ')+')? Prognozy od '+r.expected[0]+' do '+r.expected[1]+' min.':!r.unknown?'Wszystkie terminy rozstrzygnięte.':'Koniec pytań. Pozostałe różnice mogą wynikać z błędu odczytu.');
  if(ask)$('reading').value=Math.round((r.expected[0]+r.expected[1])/2);
 }
 function record(useSim){
  if(!ask)return;
  const time=lab.truth(ask),v=useSim?time:num('reading');
  extra.push([...ask,v]);text('feedback','Odczyt '+v+' min. Czas w symulatorze '+time+' min.');render();
 }
 bind('read',()=>record(false));bind('simulate',()=>record(true));bind('back',()=>{extra.pop();text('feedback','');render()});
 for(const id of ['a','b','c'])$(id).oninput=guard(()=>{if(!['a','b','c'].some(i=>+$(i).value)){$(id).value=1}render()});
 $('tolerance').onchange=guard(()=>{extra=[];text('feedback','Zmiana dokładności zaczyna nową próbę.');render()});
 render();download('time');
}
function weights(){
 const lab=world(run);
 const events=[...observations,[1,1,1,10]];
 let versions=[[2,2,2,0]],pos=0,proposed=null;
 ui(block('Model w tej sesji','<div class="metric" id="active"></div><p>Minuty na zwykłą, kruchą i prezentową paczkę oraz dodatek za komplet.</p>'+output('event')+
 actions(button('propose','Oblicz propozycję',true),button('skip','Pomiń pomiar'),button('undo','Cofnij wersję')))+
 block('Kontrola skutków',output()+actions(button('apply','Przyjmij zmianę',true),button('reset','Zacznij od nowa'))+'<p>Osobny model kontroli porównuje błąd czasu i nowe błędne decyzje na danych symulatora. Przycisk zmienia parametry wyłącznie w tej karcie.</p>')+
 block('Decyzje zmienione przy limicie 15 minut','<p id="effects">Oblicz zmianę, by porównać wszystkie 342 zamówienia.</p><details><summary>Pokaż wszystkie różnice decyzji</summary><pre id="diff"></pre></details><p><a href="#obserwacja">Czy wystarczy 17 pomiarów? Sprawdź pierwszą poprawkę →</a></p>',true));
 function refresh(){
  proposed=null;text('active','N'+(versions.length-1)+'  ·  '+versions.at(-1).join(' / '));
  const e=events[pos];text('event',e?(pos===4?'Sprawdź dodatkową cechę za komplet':'Pomiar '+(pos+1))+'\n('+e.slice(0,3).join(', ')+') → '+e[3]+' min':'Koniec sesji. Wszystkie pomiary zostały rozpatrzone.');
  $('propose').disabled=$('skip').disabled=!e;$('apply').disabled=true;$('undo').disabled=versions.length<2;
  text('diff','');text('effects','Po obliczeniu propozycji zobaczysz tu różnice.');text('out','Wybierz pomiar do sprawdzenia.');
 }
 bind('propose',()=>{
  const r=lab.compare(versions.at(-1),events[pos],pos===4);
  proposed=r;
  text('out','Nowe wartości • '+r.proposed.join(' / ')+'\nSuma błędów • '+r.before+' → '+r.after+' min\nGorsze prognozy • '+r.lost+'\nNowe błędne decyzje • '+(r.early+r.late)+'\n'+(r.eligible?'Możesz przyjąć zmianę.':'Nie przyjmuję tej zmiany. Pomiń pomiar.'));
  text('effects','Zmiana decyzji dla '+r.changes.length+' z 342 zamówień.');
  text('diff',r.changes.map(c=>'('+c.order.join(', ')+')  '+c.x+' → '+c.y+' min').join('\n')||'Brak różnic decyzji.');
  $('apply').disabled=!r.eligible;
 });
 bind('apply',()=>{if(proposed?.eligible){versions.push(proposed.proposed);pos++;refresh();text('out','Przyjęto nowe wagi w sesji.')}});
 bind('undo',()=>{versions.pop();pos=0;refresh();text('out','Wrócono do poprzednich wag. Pomiary możesz rozpatrzyć ponownie.')});
 bind('skip',()=>{pos++;refresh()});bind('reset',()=>{pos=0;versions=[[2,2,2,0]];refresh()});
 refresh();download('step');
}
function observe(){
 const simulate=auditLesson(run);
 ui(block('Wybierz próbę',
 '<label>Proces pakowania<select id="case"><option value="regular">Każda paczka wymaga pracy</option><option value="kit">Jeden zestaw jest już gotowy</option></select></label>'+
 '<label>Liczba dostępnych pomiarów <strong id="budget-number"></strong><input type="range" min="0" max="26" step="1" value="17" id="budget"></label>'+
 actions(button('few','5 pomiarów'),button('short','17 pomiarów'),button('full','Wszystkie 26'))+
 '<p>Porównujemy dwie metody. Pierwsza zmienia decyzję tylko po sprawdzeniu danego zamówienia. Druga zakłada, że dołożenie paczek nie skraca pracy.</p>')+
 block('Co umyka kontroli?',output('audit-explanation')+
 '<p id="audit-rest"></p><p>Tylko symulator zna wszystkie czasy. Te obliczenia nie zmieniają aktywnych wag ani zasad zatwierdzania w AIM 13.</p>')+
 ['Tylko pomiary','Pomiary i założenie'].map((title,i)=>block(title,
 '<div class="metric" id="audit-count-'+i+'"></div><div class="audit-grid" id="tiles-'+i+'" aria-hidden="true"></div>'+
 output('audit-score-'+i)+'<details><summary>Które zestawy zmierzono?</summary><p>Kolejno zwykłe, kruche i prezentowe.</p><pre id="audit-log-'+i+'"></pre></details>')).join('')+
  '<p class="wide key">Każde pole to jedna zmieniona decyzja. &nbsp; ✓ pomiar &nbsp; ≈ wniosek &nbsp; ! nowy błąd &nbsp; × pozostaje N0 po kontroli &nbsp; · brak kontroli</p>'+
  block('Wypróbuj gotowy program z poprawką',
   '<p>Osobny przykład do pobrania. Dla procesu z gotowym zestawem sprawdziliśmy bezpośrednio wszystkie 26 zmian. Program stosuje 25 poprawek przy limicie 15 minut. W pozostałych przypadkach korzysta z N0. Zmiany suwaka powyżej nie modyfikują pobieranego pliku.</p>'+
   row(input('test-a','Zwykłe',0,0,6),input('test-b','Kruche',4,0,6),input('test-c','Prezentowe',2,0,6),input('test-limit','Limit w minutach',15,0,255))+
   output('decision')+actions(button('box','Sprawdź gotowy zestaw'),button('plain','Sprawdź mniejszy zestaw'))+
   '<p>Wynik pliku to jeden bajt. 1 oznacza „zdążę”, 0 oznacza „nie zdążę”. Pusty wynik oznacza odmowę. Rozwiń „Źródło i otwarte wagi” poniżej.</p>',true));
 function render(){
  const budget=+$('budget').value, special=$('case').value==='kit';
  text('budget-number',budget+' z 26');
  const tests=[simulate(budget,false,special),simulate(budget,true,special)];
  tests.forEach((s,i)=>{
   text('audit-count-'+i,s.switched+' z 26 zmian');
   text('audit-score-'+i,'Wykorzystane pomiary • '+s.questions.length+'\nNowe błędy • '+s.regressions+'\nBłędne decyzje łącznie • '+s.errors+' z 342');
   text('audit-log-'+i,s.questions.map(x=>'('+x.order.join(', ')+')  →  '+x.minutes+' min').join('\n')||'Brak pomiarów.');
   $('tiles-'+i).replaceChildren(...s.rows.map(r=>{
    const tile=document.createElement('span');
    tile.dataset.kind=r.wrong?'wrong':r.mode;
    tile.textContent=r.wrong?'!':{inferred:'≈',verified:'✓',retained:'×',pending:'·'}[r.mode];
    tile.title='('+r.order.join(', ')+') • '+r.old+' → '+r.next+' min';return tile;
   }));
  });
  const advice=special?
    (tests[1].regressions?'Gotowy zestaw (0, 4, 3) zajmuje 14 minut. Pomiar mniejszego zestawu (0, 4, 2) dał 20 minut. Uogólnienie błędnie odrzuciło większe zamówienie.':'Bez pomiarów obie metody pozostawiają wersję N0. Dodaj jeden pomiar.') :
    'W tym scenariuszu żadna dodatkowa paczka nie skraca pracy. Wybierz „Jeden zestaw jest już gotowy” i sprawdź, kiedy to założenie zawodzi.';
  text('audit-explanation',advice);
  text('audit-rest','W pozostałych 316 zamówieniach obie wersje odpowiadają tak samo. W '+tests[0].outside+' przypadkach obie się mylą.');
 }
 for(const [id,n] of [['few',5],['short',17],['full',26]])bind(id,()=>{$('budget').value=n;render()});
 function decide(){
  const values=['test-a','test-b','test-c','test-limit'].map(num);
  const answer=run('deadline',values);
  const old=2*(values[0]+values[1]+values[2])<=values[3];
  const fmt=yes=>yes?'tak':'nie';
  text('decision',!answer.length?'Dodaj co najmniej jedną paczkę.':'Czy zdążę?   N0 • '+fmt(old)+'     Po kontroli • '+fmt(answer[0])+'   ['+answer[0]+']');
 }
 for(const [id,c] of [['box',3],['plain',2]])bind(id,()=>{
  [0,4,c,15].forEach((value,i)=>{$(['test-a','test-b','test-c','test-limit'][i]).value=value});decide();
 });
 for(const id of ['case','budget'])$(id).oninput=guard(render);
 for(const id of ['test-a','test-b','test-c','test-limit'])$(id).oninput=guard(()=>{text('decision','');decide()});
 render();decide();download('deadline');
}
function odjazd(){
 ui(block('Rozkład',row(...['Teraz','Odjazd','Przyjazd'].map((l,i)=>'<label>'+l+'<input type="time" id="t'+i+'" value="'+['23:54','00:08','00:36'][i]+'"></label>'))+
 '<label>Dzień odjazdu<select id="day"><option value="1">Jutro</option><option value="0">Dzisiaj</option><option value="?">Nieznany</option></select></label><p>Przyjazd tego samego dnia co odjazd lub kolejnego po przejściu przez północ. Zakres obejmuje dziś i jutro.</p>')+
 block('Trzy pytania',output()+'<p>Usuń czas przyjazdu. Pozostałe odpowiedzi nadal działają.</p>'));
 auto(()=>{
  const t=[0,1,2].map(i=>{const s=$('t'+i).value;if(!s)return 65535;const [h,m]=s.split(':').map(Number);return h*60+m});
  const day=$('day').value;
  const dep=day==='?'||t[1]===65535?65535:t[1]+1440*Number(day);
  const arr=dep===65535||t[2]===65535?65535:t[2]+1440*(Number(day)+Number(t[2]<t[1]));
  text('out',['O której odjeżdża?','Za ile odjeżdża?','Ile trwa podróż?'].map((q,i)=>{
   const a=plain(run('odjazd',[...le(t[0]),...le(dep),...le(arr),i]));
   return q+'  '+(a==='?'?'Sprawdź dzień i godzinę.':a+(i?' min':''));
  }).join('\n'));
 });
}
function miary(){
 ui(block('Przepis','<label>Składniki<textarea id="ingredients">4 łyżki / 58 g masła\n1½ szklanki (210 g) mąki</textarea></label>'+row(input('from','Porcje w przepisie',2,1),input('to','Twoje porcje',4,1)))+block('Wybierz jedną miarę',output()+'<p>Zmień jedną z jednostek lub usuń ją. AIM poprosi o pełny zapis.</p>'));
 auto(()=>{const list=$('ingredients').value.trim().split('\n');if(list.length>50)throw Error('Podaj do 50 składników.');
 text('out',list.map(s=>measure(run,s,num('from'),num('to'))).join('\n\n'))});
}
function podpowiedz(){
 ui(block('Obecność cech',row(input('f0','Wyjazd',1),input('f1','Powrót',0))+row(input('f2','Nocleg',0),input('f3','Godzina',0)))+
 block('Co widzi adapter?',output()+'<p>Przy remisie podpowiedź wymaga wyjaśnienia. Różnica wyników jest w punktach, nie w procentach.</p>'));
 auto(()=>{
   const labels=['wyjazd','powrót','nocleg','godzina'];
   const [a,b,m,j]=plain(run('podpowiedz',[0,1,2,3].map(i=>num('f'+i)))).split(' ').map(Number);
   text('out',(m?'Sugestia • '+labels[a]:'Remis. Zapytaj o pole.')+'\nDrugie miejsce • '+labels[b]+'\nRóżnica • '+m+'\nNajwiększy dodatni wkład • '+(labels[j]||'brak'));
 });
}
function krok(){
 ui(block('Zakres lekcji','<label>Projekt<select id="project"><option>Dom</option><option>Praca</option></select></label><label>Twoja wiadomość<input id="phrase" value="wolne tempo" maxlength="80"></label>'+
 actions(button('once','Tylko teraz'),button('remember','Zapamiętaj w projekcie',true),button('revoke','Wycofaj'))+
 '<p>Zapamiętanie zapisuje wyłącznie znacznik zgody i numer kroku na tym urządzeniu. Wpisz „nie wolne tempo” lub użyj cudzysłowu.</p>')+
 block('Przygotuj przesyłkę',output()+actions(button('next','Dalej'))+'<p id="method"></p>'));
 const steps=['Wybierz odpowiednie pudełko.','Zabezpiecz zawartość.','Zamknij pudełko.','Naklej etykietę.'];
 const key=()=>'aim.13.steps.'+$('project').value;
 let scope=0,step=0;
 function render(next=0){
  const phrase=$('phrase').value.trim().toLowerCase();
  const valid=phrase==='wolne tempo';
  const answer=plain(run('krok',[scope,+valid,+/["„”]/.test(phrase),+phrase.startsWith('nie '),step,4,next]));
  $('remember').disabled=$('once').disabled=!valid;
  $('next').disabled=answer==='ASK'||answer==='END';
  text('method',['Bez zapisu','Lekcja zapisana w projekcie '+$('project').value,'Tylko ta sesja'][scope]);
  if(answer==='ASK')return text('out',valid?'Wybierz, jak długo stosować tryb.':'Nie rozpoznaję samodzielnej prośby „wolne tempo”.');
  if(answer==='END')return text('out','Gotowe. Wszystkie kroki zakończone.');
  step=Number(answer);text('out',step+' / 4    '+steps[step-1]);
  if(scope===1)localStorage.setItem(key(),String(step));
 }
 function restore(){step=Number(localStorage.getItem(key()));scope=[1,2,3,4].includes(step)?1:0;if(!scope)step=0;render()}
 $('project').onchange=guard(restore);$('phrase').oninput=guard(()=>render());
 bind('next',()=>render(1));bind('once',()=>{scope=2;step=0;render()});
 bind('remember',()=>{scope=1;step=0;render()});
 bind('revoke',()=>{localStorage.removeItem(key());scope=step=0;render()});restore();
}
function lista(){
 ui(block('Polecenie','<label>Co dodać?<input id="task" maxlength="140" value="Dopisz filtr do wody na wyjazd"></label><label>Warunki zapisu<select id="fault"><option value="">Normalny zapis</option><option value="interrupt">Przerwa po zapisie</option><option value="before">Błąd przed zapisem</option><option value="wrong">Błędna lista</option></select></label>'+
 actions(button('send','Zatwierdź i dodaj',true),button('retry','Ponów tę operację'))+'<p>Każde nowe zatwierdzenie oznacza osobną sztukę. Możesz również wpisać „Dopisz kawę do domu”.</p>')+
 block('Odczyt po zapisie',output()+'<ul id="tasks"></ul>'));
 const db=new Map();let id=0,task=null;
 function submit(repeat){
  if(!repeat){task=$('task').value;id++}
  const code=add(run,db,task,id,repeat?'':$('fault').value);
  text('out','Operacja '+id+' • '+({ASK:'Podaj nazwę i cel „do domu” albo „na wyjazd”.',CHECK:'Brak potwierdzenia na właściwej liście. Sprawdź wpis.',RETRY:'Utracono odpowiedź. Ponów tę operację.',OK:'Potwierdzono wpis na właściwej liście.'})[code]);
  $('tasks').replaceChildren(...Array.from(db,([i,v])=>{const el=document.createElement('li');el.textContent=(v.target===1?'Dom':'Wyjazd')+' • '+v.text+' (#'+i+')';return el}));
  $('retry').disabled=code==='ASK';
 }
 $('retry').disabled=true;bind('send',()=>submit(false));bind('retry',()=>submit(true));
}
function okno(){
 ui(block('24 ceny','<label>Koszt kolejnych kwadransów w groszach<textarea id="prices">21 21 21 21 21 21 21 21\n5 5 5 5 5 5 5 5\n5 5 5 5 31 31 31 31</textarea></label><p>Wpisz wartości 0–254. Wstaw ? w miejscu brakującej ceny. Symulator nie włącza urządzeń.</p>')+
 block('Najtańsze okno',output()+'<pre id="all"></pre>'));
 auto(()=>{text('all','');const n=night(run,$('prices').value);text('out',n.best+' gr • '+n.times.join(', '));
 text('all',n.sums.map((s,i)=>String(Math.floor(i/4)).padStart(2,'0')+':'+String(i%4*15).padStart(2,'0')+'    '+String(s).padStart(4)+' gr'+(s===n.best?'   ←':'')).join('\n'))});
}
function cofnij(){
 const key='aim.13.task';
 ui(block('Podlej kwiaty','<p>Ćwiczenie na lipiec. Termin początkowy to 10 lipca. Przyciski wykonania zapisują stan ćwiczenia w tej przeglądarce.</p>'+
 actions(button('done','Wykonaj',true),button('undo','Cofnij'),button('redo','Ponów'))+
 '<p>W historii zapisano preferencję krótkiej odpowiedzi. Wycofaj ją i wczytaj dawne podsumowanie.</p>'+actions(button('forget','Wycofaj styl'),button('import','Wczytaj podsumowanie'),button('reset','Usuń dane')))+
 block('Najbliższy termin','<p class="metric" id="date"></p>'+output()));
 let done=0,revoked=0;
 function render(action=0,saveIt=true){
  const [day,style]=run('cofnij',[10,31,done,action,revoked,1]);
  done=+(day===11);
  text('date',day+' lipca');text('out',style?'Styl skrócony.':'Preferencja wycofana. Dawne podsumowanie nie przywraca zgody.');
  if(saveIt)localStorage.setItem(key,JSON.stringify([done,revoked]));
 }
 const old=JSON.parse(localStorage.getItem(key)||'[0,0]');
 if(Array.isArray(old)&&old.length===2&&old.every(n=>n===0||n===1))[done,revoked]=old;
 bind('done',()=>render(1));bind('undo',()=>render(2));bind('redo',()=>render(1));
 bind('forget',()=>{revoked=1;render()});bind('import',()=>render(0,false));
 bind('reset',()=>{localStorage.removeItem(key);done=revoked=0;render(0,false)});render(0,false);
}
function talie(){
 const start=performance.now(),db=deck(run);
 ui(block('Porównaj źródła',output('question')+actions(button('old','Stara talia'),button('new','Nowy import',true),button('undo','Cofnij'))+
 '<p>Plik testowy ma dwie grupy niejednoznacznych źródeł. Wybór dotyczy całej wskazanej grupy. Pierwotne fiszki pozostają bez zmian.</p>')+
 block('Kopia do pobrania',output()+'<p id="elapsed"></p>'+actions(button('export','Zatwierdź i pobierz TSV',true))));
 text('elapsed','Pierwsza analiza w przeglądarce • '+Math.ceil(performance.now()-start)+' ms');
 function refresh(){
  const g=db.groups[db.changes.length];
  const n=db.cards.filter(c=>c.group===1).length,m=db.cards.filter(c=>c.group===2).length;
  text('question',g?'Na przykład „'+g[0].title+'”. '+(g[0].key==='A'?'Źródła wskazują różne talie.':'Brak danych o pochodzeniu.')+' Gdzie umieścić '+g.length+' kart tej grupy?':'Każda karta ma przypisanie. Sprawdź liczby przed eksportem.');
  text('out','Stara talia • '+n+'\nNowy import • '+m+'\nDo wyjaśnienia • '+(db.cards.length-n-m)+'\nZmienione przypisania • '+db.changes.reduce((a,x)=>a+x.length,0));
  $('old').disabled=$('new').disabled=!g;$('undo').disabled=!db.changes.length;$('export').disabled=!!g;
 }
 bind('old',()=>{db.choose(1);refresh()});bind('new',()=>{db.choose(2);refresh()});bind('undo',()=>{db.undo();refresh()});
 bind('export',()=>save('talie.tsv',db.exportTSV()));refresh();
}
const actionsByKey={paczki:packs,wagi:weights,obserwacja:observe,odjazd,miary,krok,podpowiedz,lista,okno,cofnij,talie};
function start(){
 const id=Object.hasOwn(names,location.hash.slice(1))?location.hash.slice(1):'paczki';
 pick.value=id;text('title',names[id][0]);text('intro',names[id][1]);stage.oninput=null;
 $('source').href=['paczki','wagi','obserwacja'].includes(id)?'https://github.com/grzegorz2047/aim-language/blob/main/aim_generations_model.py':'./katalog.html#use13/'+id+'.aim';
 actionsByKey[id]();text('status','AIM • WebAssembly • obliczenia lokalne');
}
try{
 const response=await fetch('./lessons.json');
 if(!response.ok)throw Error('Nie udało się pobrać modeli.');
 modules=await response.json();run=machine(modules);
 pick.onchange=()=>{location.hash=pick.value};
 window.addEventListener('hashchange',guard(start));start();
}catch(e){text('alert','Nie udało się uruchomić programu. '+e.message)}
