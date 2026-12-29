// Słowny opis wyniku w katalogu. Czyta wyłącznie dane i porty modelu.
import { palette } from './project.mjs';
import { phrase, translate } from './teksty.mjs';

const RGB = ['black','white','red','green','blue','yellow'];
const STATES = ['rest','motion'];
const DIRECTIONS = ['→ right','↘ right and down','↓ down','↙ left and down','← left','↖ left and up','↑ up','↗ right and up'];
const SHAPES = ['Circle','Rectangle','Triangle','Diamond','Arrow up','Arrow right','Arrow down','Arrow left',
  'Plus','Cross','Check mark','Star','Not recognised'];
const TOPICS = ['a trip','a return','a night\'s stay','a time'];
const LAUNDRY = {
  ALARM:'The washing is done. Send the notification.', PENDING:'The machine reported the end. Waiting for a second confirmation.',
  IGNORE:'A false alarm after the connection came back.', WAIT:'Do nothing yet.',
  SYNC:'The saved state was restored after a restart.', REFUSE:'This data does not fit together.',
};
const DIGIT_NOTES = {BLANK:'blank field', INVALID:'a number above 16', INCOMPLETE:'incomplete image', '?':'uncertain reading'};

const pad = n=>String(n).padStart(2,'0');
const clock = minutes=>pad(Math.floor(minutes/60)%24)+':'+pad(minutes%60);

export function explain(entry,outputs,{inputs={},text='',lang='pl'}={}) {
  const t = (key,...values)=>translate(lang,key,...values);
  const zloty = gr=>(gr/100).toLocaleString(lang,{minimumFractionDigits:2})+' zł';
  const ratio = value=>{
    const [a,b] = value.split('/').map(Number);
    return (a/b).toLocaleString(lang,{maximumFractionDigits:2});
  };
  const colour = i=>palette[i] && phrase(lang,palette[i].name);
  // Kolejka to liczba zleceń, 24 czasy i termin. Bit 1 w masce oznacza drukarkę A.
  const printers = (queue,[,mask,a,b])=>{
    const jobs = queue.slice(1,1+queue[0]);
    const list = bit=>jobs.map((minutes,i)=>((mask>>i)&1)===bit ? t('no. {0} ({1} min)',i+1,minutes) : '').filter(Boolean).join(', ') || t('none');
    return t('Printer A, {0} min: {1}',a,list(1))+'\n'+t('Printer B, {0} min: {1}',b,list(0));
  };
  const values = Object.fromEntries(outputs.map(p=>[p.name,p.values]));
  const codes = values.status || [0], id = entry.id, o = values.output || [];
  const many = codes.length>1;
  const rows = (fn,failed='Check the data in this row.') => codes.map((code,i)=>
    (many ? (i+1)+'. ' : '')+(code ? t(failed) : fn(i))).join('\n');
  const answers = text.replace(/\n$/,'').split('\n');
  const lines = fn => codes.some(Boolean) || !text ? '' : answers.map((line,i)=>
    (answers.length>1 ? (i+1)+'. ' : '')+fn(line,i)).join('\n');
  const pick = (list,i,other='')=>list[i] ? t(list[i]) : other && t(other);

  if (entry.kind==='recognize') {
    const labels = ['The reading follows the rule. Verify the number.','Suggested correction','No matching number.',
      'The score is too low.','Invalid data.','Ambiguous result.','Calculation error.'];
    return codes.map((code,i)=>{
      const number = port=>String.fromCharCode(...values[port].slice(i*6,i*6+6));
      const change = code===1 ? ' · '+t('{0} → {1}. Needs confirmation.',number('original'),number('suggestion')) : '';
      return (many ? (i+1)+'. ' : '')+(pick(labels,code) || 'Status '+code)+change;
    }).join('\n');
  }
  if (entry.kind==='text' && values.decision) return rows(i=>
    pick(['Keep the word','Suggest a change','Send for checking'],values.decision[i])+' · '+t('word no. {0} fits best (no. 1 is the original)',values.best[i]+1));

  switch (id) {
    case 'train.aim': return lines(n=>pick(RGB,n));
    case 'modules/reader.aim': return lines(n=>n==='?' ? t('The program is not sure about the colour.') : pick(RGB,n));
    case 'histogram.aim': return lines(line=>line.split(' ').map((n,k)=>t(['Zeros','Ones','Twos','Threes'][k])+': '+n).join(', '));
    case 'frames/review.aim':
    case 'digits/reader.aim':
    case 'digits/adaptive.aim': return lines(x=>DIGIT_NOTES[x] ? t(DIGIT_NOTES[x]) : t('digit {0}',x));
    case 'frames/signal.aim':
    case 'adaptive/calibrate.aim': return lines(n=>pick(STATES,n));
    case 'adaptive/policy.aim': return lines(line=>/^[01]{3}$/.test(line) ?
      t('Locked model: {0}. Learning model before the lesson: {1}, after it: {2}.',...[...line].map(n=>t(STATES[n]))) :
      t('The reading was rejected by a fixed rule.'));
    case 'adaptive/transfer.aim': return lines(line=>/^[01]{3}$/.test(line) ?
      t('Student before learning: {0}. Teachers: {1}. Student after learning: {2}.',...[...line].map(n=>t(STATES[n]))) : '');
    case 'frames/ratio.aim': return codes.some(Boolean) ? rows(i=>answers[i] ? t('Result {0}',answers[i]) : t('The dividend is 0, no result.'),'You cannot divide by zero.') : '';
    case 'frames/press.aim': return lines(x=>x==='-' ? t('No jobs.') : x==='?' ? t('The risk must be from 0 to 15.') :
      x==='0' ? t('Even four stations are not enough.') : t('It is enough to turn on {0} of 4 stations.',x));
    case 'frames/loads.aim': return lines(line=>{
      const [a,b,longest] = line.split(',');
      return line==='?' ? t('Mark each job with 1 (printer A) or 0 (printer B).') :
        t('Printer A works {0} min, printer B {1} min.',a,b)+' '+(longest==='-' ? t('The queue is empty.') : t('The longest job is no. {0}.',Number(longest)+1));
    });
    case 'roadmap10/zmiana/zmiana.aim': return lines(line=>{
      const minutes = Number(/^OK (\d+) min$/.exec(line)?.[1]);
      return minutes ? t('Working time: {0} h {1} min.',Math.floor(minutes/60),minutes%60) :
        line.startsWith('ASK') ? t('Choose Yes or No in “Was there a break?” to find out the exact time.') : t('These hours do not fit together.');
    });
    case 'offers/porownaj.aim': return rows(i=>o[3*i]!==2 ? t('There is not enough data to choose an offer.') :
      t(values.ties[2*i] && values.ties[2*i+1] ? 'Both offers cost the same' : o[3*i+1]===0 ? 'The current offer is cheaper' : 'The new offer is cheaper')+
      ' · '+zloty(o[3*i+2]));
    case 'raster/load_chart.aim': return t('The top bar is printer A, the middle one is printer B and the yellow line is the deadline. The last number sets the colour of the thin bar at the bottom.');
    case 'lab5/mosaic.aim': return rows(i=>{
      const color = palette[o[i]];
      return color ? color.symbol+' · '+colour(o[i])+' · '+color.color : t('Check the transitions and the available colours.');
    });
    case 'batch/palette.aim': {
      if (codes.some(Boolean) || o.some(n=>!palette[n])) return rows(i=>colour(o[i]) || t('Check the transitions and the available colours.'));
      const used = (values.histogram || []).map((n,k)=>[n,colour(k)]).filter(([n])=>n).sort((a,b)=>b[0]-a[0]);
      return t('Beads needed: {0}',used.map(([n,name])=>name+' × '+n).join(', '))+'\n'+rows(i=>colour(o[i]));
    }
    case 'batch/marks.aim': return rows(i=>pick(['No change','Add the Polish mark: a tail, an accent, a stroke or a dot','Choose ź'],o[i],'Enter the letter a, c, e, l, n, o, s or z.'));
    case 'lab3/shoal.frame.aim': return lines(n=>pick(DIRECTIONS,n));
    case 'lab6/notes.aim': return rows(i=>o[2*i]===255 ? t('Sentence features are zeros and ones.') :
      pick(['Information','Task','Decision','Question'],o[2*i])+' · '+t(o[2*i+1] ? 'a deadline is given' : 'no deadline'));
    case 'decisions/delivery-index.aim': return rows(i=>{
      const [verdict,index,points] = o.slice(3*i,3*i+3);
      if (verdict===3) return t('No offer will arrive in time.');
      return verdict===2 ? t('The cheapest offer in time: no. {0} · {1} zł',index+1,255-points) : t('No decision.');
    });
    case 'lab8/pairs.aim': return rows(i=>pick(['Different photos','Similar photos','Identical thumbnails'],o[i],'Differences must be from 0 to 63.'));
    case 'lab9/gap.aim': return rows(i=>{
      const position = o[7*i];
      if (position===255) return t('Check the pause settings.');
      if (!position) return t('This pause stays as it is.');
      const count = j=>o[j]+256*o[j+1]+65536*o[j+2];
      return t('Shorten the pause. Keep {0} audio samples at its start and {1} at its end.',count(7*i+1),count(7*i+4));
    });
    case 'lab10/rysik.aim': return rows(i=>pick(SHAPES,o[i],'Not recognised'));
    case 'roadmap10/pytanie.aim': return rows(i=>pick(['I don\'t know, ask for an explanation','Trip','Return','Night\'s stay','Meeting point'],o[i]));
    case 'use11/pranie.aim': return lines(line=>LAUNDRY[line.split(' ')[0]] ? t(LAUNDRY[line.split(' ')[0]]) : '');
    case 'use13/odjazd.aim': return lines(line=>line==='?' ? t('One of the times is missing.') : /^\d+$/.test(line) ? line+' min' : t('At {0}',line));
    case 'use13/miary.aim': return lines(line=>{
      const match = /^(\d+\/\d+) (lyz|szkl)\. = (\d+\/\d+) g$/.exec(line);
      return match ? t(match[2]==='lyz' ? 'Spoons: {0} or {1} g' : 'Glasses: {0} or {1} g',ratio(match[1]),ratio(match[3])) : t('Fill in both measures and the servings.');
    });
    case 'use13/krok.aim': return lines(line=>line==='ASK' ? t('Ask whether to show the next step.') : line==='END' ? t('That was the last step.') : t('Show step {0}.',line));
    case 'use13/lista.aim': return lines(line=>{
      const key = {OK:'The entry is on the right list.',CHECK:'No confirmation. Check the list.',ASK:'Ask which list to add it to.'}[line];
      return key ? t(key) : '';
    });
    case 'use13/cofnij.aim': return rows(i=>values.length[i] ? t('Due date: day {0} of the month.',o[2*i])+' '+t(o[2*i+1] ? 'The preference applies.' : 'The preference is withdrawn.') : t('This data does not fit together.'));
    case 'use13/talie.aim': return rows(i=>o[i] ? t('Deck {0}',o[i]) : t('Not known. Choose a deck.'));
    case 'use13/podpowiedz.aim': return lines(line=>{
      const [first,second,margin,feature] = line.split(' ').map(Number);
      return margin ? t('The question is about {0}. Second guess: {1}, a difference of {2} pts.',t(TOPICS[first]),t(TOPICS[second]),margin)+
        (TOPICS[feature] ? ' '+t('The deciding feature: {0}.',t(TOPICS[feature])) : '') : t('A tie. You need to ask.');
    });
    case 'use13/okno.aim': return rows(i=>{
      if (!values.length[i]) return t('Fill in the missing prices.');
      const sums = Array.from({length:13},(_,k)=>o[26*i+2*k]+256*o[26*i+2*k+1]), best = Math.min(...sums);
      return t('Cheapest: {0} · {1} gr',sums.flatMap((n,k)=>n===best ? [clock(k*15)+'–'+clock(k*15+180)] : []).join(t(' or ')),best);
    });
  }

  if (entry.kind==='decide' && o.length===3*codes.length) return rows(i=>{
    const [verdict,mask,points] = o.slice(3*i,3*i+3);
    if (verdict===0) return t('No decision for the given candidates.');
    if (verdict===3) return t('No set meets the constraints.');
    const taken = Array.from({length:8},(_,k)=>mask & (1<<k) ? k+1 : 0).filter(Boolean);
    return t(verdict===2 ? 'The best set · {0} pts' : 'An acceptable set · {0} pts',points)+'\n'+
      (taken.length>1 ? t('Take items no. {0}',taken.join(', ')) : taken.length ? t('Take item no. {0}',taken[0]) : t('Nothing fits'));
  });
  if (entry.kind==='plan' && o.length===5) return rows(()=>o[0]===0 ? t('The best plan could not be confirmed.') :
    o[0]===2 ? t('This deadline cannot be met.') : t('The shortest possible time: {0} min',o[4])+'\n'+printers(inputs.input || [0],o),
    'Check the number of orders, their times and the deadline.');
  if (id==='pipeline/ticket.aim') {
    if (values.report?.[0]===2) return t('This deadline cannot be met. No confirmation was created.');
    if (codes[0]) return t('No confirmation was created. Check the number and the queue of orders.');
    return printers((inputs.input || []).slice(7),values.report);
  }
  if (id==='pipeline/read.aim' && codes[0]) return t('The number could not be read with certainty. No message was created.');
  if (codes.some(Boolean)) return codes.flatMap((code,i)=>code ? [(many ? t('Row {0}.',i+1)+' ' : '')+t('The program reported an error (status {0}). Check the data.',code)] : []).join('\n');
  return '';
}
