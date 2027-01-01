'use strict';
// Strona tylko pokazuje wyniki. Wszystkie obliczenia robi lokalny serwer (netdbg/session.py).

const $ = id => document.getElementById(id);
const S = {info: null, ids: [], words: [], chat: false, edits: [], stops: [], run: null, clean: null,
           at: {layer: 0, stage: 'mlp', pos: 0}, piece: null, target: null, contrast: null, path: [], turn: {}, copied: '', copiedAb: ''};

// Budowa elementów. Teksty trafiają do textContent, więc słowa modelu nie mogą stać się kodem HTML.
function h(tag, props = {}, ...kids) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) {
    if (v == null || v === false) continue;
    if (k.startsWith('on')) e.addEventListener(k.slice(2), v);
    else if (k === 'style') for (const [a, b] of Object.entries(v)) e.style.setProperty(a, b);
    else if (k === 'class') e.className = v;
    else e.setAttribute(k, v === true ? '' : v);
  }
  e.append(...kids.flat(9).filter(k => k != null && k !== false));
  return e;
}
const put = (e, ...kids) => e.replaceChildren(...kids.flat(9).filter(k => k != null && k !== false));
const fill = (id, ...kids) => put($(id), ...kids);
const num = (x, d = 2) => x.toLocaleString('pl-PL', {minimumFractionDigits: d, maximumFractionDigits: d});
const signed = (x, d = 2) => (x > 0 ? '+' : '') + num(x, d);
const pct = p => num(100 * p, 1) + '%';
const tiny = x => Math.abs(x) < 1e-3 && x !== 0 ? x.toExponential(1).replace('.', ',') : num(x, 4);
const word = w => h('span', {class: 'word'}, w);
const words = rows => h('span', {class: 'words'}, rows.map(r => h('span', {class: 'word', 'data-tip': `zgodność ${num(r.score)}`}, r.word)));
const piece = (name, extra) => h('button', {class: 'piece', title: `Pokaż ${name}`, onclick: () => openPiece(name)}, name, extra);
const at = (pos, w = S.words) => word(`${pos} ${w[pos]}`);
const none = text => h('p', {class: 'none'}, text);
const badge = {
  cause: () => h('span', {class: 'badge cause'}, '✓ przyczyna, sprawdzona zmianą'),
  alike: () => h('span', {class: 'badge alike'}, '≈ podobieństwo wag, nie dowód działania'),
  sum: rest => h('span', {class: 'badge ' + (Math.abs(rest) < 1e-3 ? 'sum' : 'wrong')}, Math.abs(rest) < 1e-3 ? 'Σ rachunek, suma się zgadza' : '✗ rachunek się nie domyka'),
};

async function api(name, args = {}) {
  let r;
  try {
    r = await fetch('/api/' + name, {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(args)});
  } catch {
    throw new Error('Debugger nie odpowiada. Sprawdź, czy jego okno nadal działa.');
  }
  const data = await r.json();
  if (!r.ok) throw new Error(data.error);
  return data;
}

function say(text, error = false) {
  $('message').hidden = !text;
  $('message').className = error ? 'error' : '';
  $('message').textContent = text || '';
}

// Uruchom zadanie dla panelu. Spóźniona odpowiedź nie nadpisze nowszej.
async function task(panel, work) {
  const turn = S.turn[panel] = (S.turn[panel] || 0) + 1;
  const fresh = () => S.turn[panel] === turn;
  try {
    await work(fresh);
  } catch (err) {
    if (fresh()) {
      say(err.message, true);
      if (panel !== 'run' && !err.keep) fill(panel, none('Nie udało się tego policzyć.'));
    }
  }
}

function bar(value, max, both = false) {
  const part = max ? Math.min(1, Math.abs(value) / max) * (both ? 50 : 100) : 0;
  return h('div', {class: 'track' + (both ? ' both' : '')}, h('i', {class: value < 0 ? 'minus' : '', style: {
    width: part + '%', left: (both ? (value < 0 ? 50 - part : 50) : 0) + '%'}}));
}
const heat = (v, top = 85) => `color-mix(in srgb, var(--blue) ${Math.round(top * Math.max(0, Math.min(1, v)))}%, var(--mid))`;
const twoSided = v => `color-mix(in srgb, var(${v < 0 ? '--red' : '--blue'}) ${Math.round(90 * Math.min(1, Math.abs(v)))}%, var(--mid))`;

// Przebieg i miejsce.
const common = () => ({ids: S.ids, chat: S.chat});

async function load(args, place) {
  await task('run', async fresh => {
    const run = await api('run', {...args, chat: S.chat, edits: S.edits});
    if (!fresh()) return;
    const clean = S.edits.length ? await api('run', {ids: run.ids, chat: S.chat}) : run;
    if (!fresh()) return;
    if (run.ids.join() !== S.ids.join()) {
      S.target = null; S.path = [];
      // Nie kasuj zdań wpisanych do mapy.
      if (args.text && $('ctexts').value === S.copied) { $('ctexts').value = S.copied = args.text.replace(/\n/g, ' '); $('cchat').checked = S.chat; }
      if (args.text && $('atexts').value === S.copiedAb) { $('atexts').value = S.copiedAb = args.text.replace(/\n/g, ' '); $('abchat').checked = S.chat; }
    }
    Object.assign(S, {run, clean, ids: run.ids, words: run.words});
    const last = run.ids.length - 1;
    S.at = place || {layer: S.info.layers - 1, stage: 'mlp', pos: last};
    S.at.pos = Math.min(S.at.pos, last);
    $('cost').textContent = `${run.ids.length} tokenów · ${num(run.ms, 0)} ms · zapis stanu ${num(run.mb, 1)} MB`;
    drawMap(); moved(); drawTrail(); drawCompare();
    if (S.piece) drawPiece();
  });
}

function drawMap() {
  // Przy krótkim zdaniu komórki są szersze, żeby zmieściły całe słowa.
  $('map').style.setProperty('--cell', Math.max(82, Math.min(150, ($('mapa').clientWidth - 90) / S.words.length)) + 'px');
  const rows = S.run.lens.map((row, l) => {
    const layer = l - 1;
    return h('tr', {'data-layer': layer}, h('th', {scope: 'row'}, layer < 0 ? 'wejście' : `L${layer}`),
      row.map(([w, p], pos) => h('td', {}, h('button', {
        class: 'cell' + (S.clean.lens[l][pos][0] !== w ? ' differs' : ''), tabindex: -1, 'data-pos': pos,
        style: {background: heat(p, 60)},
        'data-tip': `${w}  ${pct(p)}` + (S.clean.lens[l][pos][0] !== w ? `\nprzed zmianą: ${S.clean.lens[l][pos][0]}` : ''),
        onclick: () => go(layer, 'mlp', pos)}, w))));
  });
  fill('map', h('table', {}, h('thead', {}, h('tr', {}, h('th', {}),
    S.words.map((w, i) => h('th', {scope: 'col'}, h('small', {}, i + ' '), w)))), h('tbody', {}, rows)));
}

function go(layer, stage, pos) {
  S.at = {layer, stage: layer < 0 ? 'mlp' : stage, pos};
  moved();
}

function moved() {
  const {layer, stage, pos} = S.at;
  for (const tr of $('map').querySelectorAll('tbody tr')) {
    const l = +tr.dataset.layer;
    tr.classList.toggle('later', l > layer || l === layer && stage === 'uwaga');
    for (const c of tr.querySelectorAll('.cell')) c.classList.toggle('here', l === layer && +c.dataset.pos === pos);
  }
  const cell = $('map').querySelector('.cell.here'), box = $('map');
  if (cell && box.offsetParent) {
    const a = cell.getBoundingClientRect(), b = box.getBoundingClientRect();
    if (a.top < b.top + 26) box.scrollTop += a.top - b.top - 30;
    if (a.bottom > b.bottom) box.scrollTop += a.bottom - b.bottom + 6;
    if (a.left < b.left + 60) box.scrollLeft += a.left - b.left - 64;
    if (a.right > b.right) box.scrollLeft += a.right - b.right + 6;
  }
  $('place').textContent = (layer < 0 ? 'wejście' : `warstwa ${layer}, ${stage === 'uwaga' ? 'po uwadze' : 'po MLP'}`)
    + ` · słowo ${pos} „${S.words[pos]}”`;
  drawWatch();
}

function step(what) {
  if (!S.run) return;
  let {layer, stage, pos} = S.at;
  const last = S.info.layers - 1;
  if (what === 'start') return go(-1, 'mlp', 0);
  if (what === 'end') return go(last, 'mlp', S.words.length - 1);
  const [kind, by] = what.split(':');
  if (kind === 'word') pos = Math.max(0, Math.min(S.words.length - 1, pos + +by));
  else {
    const n = Math.max(0, Math.min(2 * last + 2, 2 * (layer + 1) - (stage === 'uwaga' ? 1 : 0) + +by));
    layer = Math.ceil(n / 2) - 1;
    stage = n % 2 ? 'uwaga' : 'mlp';
  }
  go(layer, stage, pos);
}

function drawWatch() {
  const place = {...S.at};
  task('watch', async fresh => {
    const r = await api('watch', {...common(), ...place, edits: S.edits});
    if (!fresh()) return;
    const top = Math.max(...r.answers.map(a => a.p));
    const parts = [h('div', {class: 'card'}, h('h3', {}, 'Odpowiedź, gdyby sieć skończyła tutaj'),
      h('table', {}, r.answers.map(a => h('tr', {}, h('td', {}, word(a.word)), h('td', {style: {width: '55%'}}, bar(a.p, top)),
        h('td', {class: 'num'}, pct(a.p))))))];
    if (r.attention) {
      const n = place.pos + 1, grid = [h('span', {class: 'label'})];
      for (let i = 0; i < n; i++) grid.push(h('span', {class: 'label top'}, S.words[i]));
      r.attention.forEach((row, i) => {
        const name = `L${place.layer}.H${i}`;
        grid.push(piece(name));
        row.forEach((v, s) => grid.push(h('button', {class: 'cell', 'data-tip': `${name}: „${S.words[place.pos]}” patrzy na „${S.words[s]}”: ${pct(v)}`,
          style: {'background-color': heat(v)}, onclick: () => openPiece(name)})));
      });
      parts.push(h('div', {class: 'card'}, h('h3', {}, `Na co patrzą głowice warstwy ${place.layer}`),
        h('div', {class: 'scroll'}, h('div', {class: 'heat', style: {'grid-template-columns': `max-content repeat(${n}, 17px)`}}, grid))));
    }
    if (r.neurons) {
      const max = Math.max(...r.neurons.map(x => x.size));
      parts.push(h('div', {class: 'card'}, h('h3', {}, 'Neurony, które dopisały najwięcej'), h('table', {},
        h('tr', {}, h('th', {}, 'neuron'), h('th', {}, 'długość zapisu'), h('th', {class: 'num'}, 'wartość')),
        r.neurons.map(x => h('tr', {}, h('td', {}, piece(x.piece)), h('td', {style: {width: '45%'}}, bar(x.size, max)), h('td', {class: 'num'}, signed(x.act)))))));
    }
    const max = Math.max(...r.state.biggest.map(x => Math.abs(x.value)));
    parts.push(h('div', {class: 'card'}, h('h3', {}, `Stan: ${S.info.width} liczb, długość ${num(r.state.length, 1)}`),
      h('table', {}, r.state.biggest.map(x => h('tr', {}, h('td', {class: 'word'}, `R${x.dim}`), h('td', {style: {width: '55%'}}, bar(x.value, max, true)),
        h('td', {class: 'num'}, signed(x.value)))))));
    fill('watch', h('div', {class: 'cols'}, parts));
  });
}

// Ślad.
function drawTrail() {
  task('trail', async fresh => {
    const contrast = S.contrast === 'second' ? '#' + S.clean.answer.find(a => a.id !== (S.target ?? S.clean.answer[0].id)).id : S.contrast;
    const args = {ids: S.ids, target: S.target, contrast};
    const r = await api('trail', {...args, path: S.path, count: 14});
    if (!fresh()) return;
    const parent = S.path.length ? S.path.at(-1) : null;
    const open = path => { S.path = path; drawTrail(); };
    const deeper = (name, pos) => h('button', {title: 'Rozłóż dalej: skąd ta część to wzięła', 'aria-label': `Rozłóż dalej ${name}`, onclick: () => open([...S.path, [name, pos]])}, h('span', {class: 'long'}, 'dalej '), '›');
    const checks = [], cells = [];
    const cell = (edit, value) => { const td = h('td', {}, '…'); checks.push({edit, value}); cells.push(td); return td; };
    const max = Math.max(...r.parts.map(p => Math.abs(p.value)), 1e-9);

    const choose = h('select', {'aria-label': 'Śledzone słowo', onchange: e => { S.target = +e.target.value; S.path = []; drawTrail(); drawCompare(); }},
      [...S.clean.answer, ...(S.clean.answer.some(a => a.id === r.target.id) ? [] : [r.target])]
        .map(a => h('option', {value: a.id, selected: a.id === r.target.id}, `${a.word}  ${pct(a.p)}`)));
    const versus = h('select', {'aria-label': 'Z czym porównać', onchange: e => { S.contrast = e.target.value || null; drawTrail(); }},
      [['', 'sam logit'], ['mean', 'ponad średnią wszystkich słów'], ['second', 'względem drugiej odpowiedzi']]
        .map(([v, t]) => h('option', {value: v, selected: v === (S.contrast || '')}, t)));
    const crumbs = [h('button', {'aria-current': !S.path.length, onclick: () => open([])}, `odpowiedź „${r.target.word}”`),
      S.path.map(([name, pos], i) => ['‹', h('button', {'aria-current': i === S.path.length - 1, onclick: () => open(S.path.slice(0, i + 1))}, `${name} przy „${S.words[pos]}”`)])];

    const body = [h('div', {class: 'actions'}, 'Śledź słowo', choose, versus, badge.sum(r.remainder)), h('div', {class: 'path'}, crumbs)];
    if (r.leaf) body.push(h('p', {}, 'To wektor samego słowa ', at(parent[1]), `, prosto z tabeli słów. Wkład: ${signed(r.value, 3)}. Tu ślad się kończy.`));
    else {
      body.push(h('p', {}, `${num(r.value, 5)} = ${num(r.sum, 5)} (suma części) + `, h('strong', {}, `${tiny(r.remainder)} reszty`),
        h('span', {class: 'muted'}, ' Reszta to zaokrąglenia FP32.')));
      if (r.sources) body.push(h('h3', {}, 'Skąd głowica przenosi'), h('div', {class: 'scroll'}, h('table', {},
        h('tr', {}, h('th', {}, 'słowo'), h('th', {class: 'num'}, 'uwaga'), h('th', {class: 'num'}, 'wkład'), h('th', {}, 'gdyby tam nie patrzyła'), h('th', {})),
        r.sources.slice(0, 3).map(x => h('tr', {}, h('td', {}, at(x.pos)), h('td', {class: 'num'}, pct(x.weight)), h('td', {class: 'num'}, signed(x.value)),
          cell(`${parent[0]}[${parent[1]}:${x.pos}]=off`, x.value),
          h('td', {}, h('button', {onclick: () => showWhy(parent[0], parent[1], x.pos)}, 'dlaczego tam?')))))), h('div', {id: 'why'}));
      const list = (rows, limit) => rows.map(p => {
        const emb = p.piece === 'emb', edit = parent ? `${p.piece}[${p.pos ?? parent[1]}]->${parent[0]}=off` : `${p.piece}[${p.pos}]=off`;
        return h('tr', {}, h('td', {}, emb ? 'słowo' : piece(p.piece)), h('td', {}, at(p.pos ?? parent[1])),
          h('td', {class: 'long', style: {width: '26%'}}, bar(p.value, limit, true)), h('td', {class: 'num'}, signed(p.value)),
          parent || !emb ? cell(edit, p.value) : h('td', {}, '–'), h('td', {}, deeper(p.piece, p.pos ?? parent[1])));
      });
      body.push(h('h3', {}, parent ? `Z czego składa się wejście ${parent[0]}` : 'Co dołożyło się do odpowiedzi'),
        h('div', {class: 'scroll'}, h('table', {}, h('tr', {}, h('th', {}, 'część'), h('th', {}, 'przy słowie'), h('th', {class: 'long'}), h('th', {class: 'num'}, 'wkład'),
          h('th', {}, parent ? 'po przecięciu tego połączenia' : 'po wyłączeniu w tym miejscu'), h('th', {})), list(r.parts, max))),
        h('p', {class: 'muted'}, `Pozostałe ${r.rest.count} części razem: ${signed(r.rest.value)}.`));
      if (r.neurons) body.push(h('details', {}, h('summary', {}, 'Neurony tej warstwy'), h('table', {}, r.neurons.map(n =>
        h('tr', {}, h('td', {}, piece(n.piece)), h('td', {style: {width: '40%'}}, bar(n.value, Math.abs(r.neurons[0].value), true)),
          h('td', {class: 'num'}, signed(n.value)), h('td', {}, deeper(n.piece, parent[1])))))));
      body.push(h('p', {class: 'muted'}, `Wkład to rachunek na wartościach z tego przebiegu. Szansa po wyłączeniu to pomiar. „Potwierdzone” znaczy, że szansa słowa zmieniła się w stronę zgodną z wkładem o co najmniej ${num(100 * S.info.min_drop, 0)}% swojej wartości. Ślad liczymy bez Twoich zmian.`));
    }
    fill('trail', body);
    if (!checks.length) return;
    const results = await api('verify', {ids: S.ids, checks, target: r.target.id});
    if (!fresh()) return;
    results.forEach((c, i) => put(cells[i], h('span', {'data-tip': `${c.edit}\nszansa ${pct(c.before)} → ${pct(c.p)}, logit ${signed(c.dlogit)}`},
      h('strong', {}, pct(c.p)), ' ', {potwierdzone: '✓ potwierdzone', przeciwnie: '⇄ przeciwnie', 'bez wpływu': '○ bez wpływu'}[c.verdict]),
      c.changed && [' → ', word(c.answer)]));
  });
}

async function showWhy(name, pos, source) {
  try {
    const r = await api('why', {ids: S.ids, piece: name, pos, source});
    const side = (title, x, p) => h('div', {}, h('h3', {}, title), h('table', {}, x.parts.map(q =>
      h('tr', {}, h('td', {}, q.piece === 'emb' ? 'słowo' : piece(q.piece)), h('td', {style: {width: '45%'}}, bar(q.value, Math.abs(x.parts[0].value), true)),
        h('td', {class: 'num'}, signed(q.value))))), h('p', {class: 'muted'}, `Reszta: ${tiny(x.remainder)}`));
    fill('why', h('div', {class: 'card'}, h('p', {}, `${name}: ocena zgodności „${S.words[pos]}” z „${S.words[source]}” przed softmax to ${num(r.score)}, a uwaga ${pct(r.weight)}. Oba rozkłady sumują się do tej oceny.`),
      h('div', {class: 'cols'}, side(`Co w „${S.words[source]}” przyciąga uwagę`, r.key), side(`Czego szuka „${S.words[pos]}”`, r.query))));
  } catch (err) { say(err.message, true); }
}

// Porównanie.
function lineChart(before, after) {
  const W = 400, H = 120, n = before.length - 1, NS = 'http://www.w3.org/2000/svg';
  const make = (tag, attrs) => { const e = document.createElementNS(NS, tag); for (const k in attrs) e.setAttribute(k, attrs[k]); return e; };
  const svg = make('svg', {viewBox: `0 0 ${W} ${H}`, class: 'lines', role: 'img', 'aria-label': 'Szansa śledzonego słowa po każdej warstwie, przed zmianą i po niej', preserveAspectRatio: 'none'});
  const points = row => row.map((v, i) => `${4 + i * (W - 8) / n},${H - 4 - v * (H - 8)}`).join(' ');
  svg.append(make('line', {x1: 0, x2: W, y1: H - 4, y2: H - 4, stroke: 'var(--line)'}));
  for (const [row, color] of [[before, 'var(--soft)'], [after, 'var(--red)']])
    svg.append(make('polyline', {points: points(row), fill: 'none', stroke: color, 'stroke-width': 2, 'vector-effect': 'non-scaling-stroke'}));
  before.forEach((v, i) => svg.append(Object.assign(make('rect', {x: 4 + (i - .5) * (W - 8) / n, y: 0, width: (W - 8) / n, height: H, fill: 'transparent',
    'data-tip': `${i ? 'po L' + (i - 1) : 'wejście'}\nprzed: ${pct(v)}\npo zmianie: ${pct(after[i])}`}))));
  return svg;
}

function drawCompare() {
  if (!S.edits.length) return fill('compare', none('Nie ma żadnej zmiany. Dodaj ją u góry albo przyciskiem przy wybranej części, a sieć policzy resztę od tego miejsca.'));
  task('compare', async fresh => {
    const r = await api('compare', {...common(), edits: S.edits, target: S.target});
    if (!fresh()) return;
    const list = rows => h('table', {}, rows.map(a => h('tr', {}, h('td', {}, word(a.word)), h('td', {style: {width: '45%'}}, bar(a.p, 1)), h('td', {class: 'num'}, pct(a.p)))));
    fill('compare', r.identical ? h('p', {class: 'verdict'}, 'Nie zmienił się ani jeden bit wyniku.') :
      [h('p', {class: 'verdict'}, r.changed ? 'Ta zmiana zmieniła odpowiedź.' : 'Odpowiedź została ta sama.'), badge.cause()],
      h('p', {}, 'Szansa ', word(r.word), `: ${pct(r.p_before)} → ${pct(r.p_after)}, logit ${num(r.logit_before)} → ${num(r.logit_after)}.`),
      h('div', {class: 'cols'}, h('div', {}, h('h3', {}, 'Przed'), list(r.before)), h('div', {}, h('h3', {}, 'Po'), list(r.after))),
      h('h3', {}, 'Szansa tego słowa po kolejnych warstwach'), lineChart(r.layers_before, r.layers_after),
      h('p', {class: 'muted'}, h('span', {style: {color: 'var(--soft)'}}, '━'), ' przed  ', h('span', {style: {color: 'var(--red)'}}, '━'), ` po zmianie. Oś od 0 do 100%, od wejścia do warstwy ${S.info.layers - 1}.`),
      h('p', {class: 'muted'}, `Policzone ponownie od warstwy ${Math.min(r.from_layer, S.info.layers - 1)}, ${num(r.ms, 0)} ms. Największa zmiana logitu: ${num(r.max_change)}. Wynik dotyczy tylko tego zdania.`));
  });
}

// Wybrana część.
function openPiece(name) {
  S.piece = name;
  document.body.dataset.tab === 'czesc' || showTab('czesc');
  drawPiece();
  if (matchMedia('(min-width: 1001px)').matches) {
    const top = $('czesc').getBoundingClientRect().top + scrollY - document.querySelector('header').offsetHeight - 10;
    scrollTo({top, behavior: matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth'});
  }
}

const VERDICTS = {tak: 'tak', slabo: 'słaby ślad', odwrotnie: 'odwrotnie, osłabia je', nie: 'nic nie znaleziono'};

function drawPiece() {
  const name = S.piece, pos = S.at.pos;
  const pick = h('form', {class: 'actions', onsubmit: e => { e.preventDefault(); openPiece(e.target.elements[0].value.trim()); }},
    h('input', {'aria-label': 'Nazwa części', value: name || '', placeholder: 'np. L23.H4, L10.N17, L5.K2, L7.MLP', size: 24, spellcheck: 'false'}), h('button', {}, 'Pokaż'));
  if (!name) return fill('piece', none('Kliknij nazwę głowicy lub neuronu w dowolnym widoku albo wpisz ją tutaj.'), pick);
  task('piece', async fresh => {
    const box = h('div', {class: 'flow'}, none('Czytam wagi…'));
    fill('piece', pick, box);
    const w = await api('weights', {piece: name});
    const t = await api('here', {...common(), piece: name, pos, edits: S.edits});
    if (!fresh()) return;
    const runs = ['H', 'N', 'MLP'].includes(w.kind), tools = [h('strong', {class: 'word'}, w.piece)];
    if (runs) {
      tools.push(h('button', {onclick: () => addEdit(`${name}=off`)}, 'Wyłącz'), h('button', {onclick: () => addEdit(`${name}[${pos}]=off`)}, `Wyłącz tylko przy „${S.words[pos]}”`));
      if (w.kind === 'N') tools.push(h('button', {onclick: () => { const v = prompt('Nowa wartość neuronu', num(t.act[pos]).replace(',', '.')); if (v) addEdit(`${name}=${v.replace(',', '.')}`); }}, 'Ustaw wartość…'));
      if (w.kind === 'H') { const row = t.attention[pos], s = row.indexOf(Math.max(...row)); tools.push(h('button', {onclick: () => addStop(`${name}[${pos}:${s}]>0.5`)}, `Zatrzymaj, gdy patrzy na „${S.words[s]}”`)); }
      if (w.kind === 'N') tools.push(h('button', {onclick: () => addStop(`${name}>${Math.max(.1, Math.abs(t.act[pos]) / 2).toFixed(2)}`)}, 'Zatrzymaj, gdy się włączy'));
    }
    pick.append(...tools);
    put(box, numbersCard(w), runs && hereCard(w, t, pos), wordsCard(w), w.copying && signCard(w), w.partners && partnersCard(w),
      w.repeats && repeatsCard(w), runs && aimCard(w), findingsCard(w));
  });
}

const card = (title, kind, ...kids) => h('div', {class: 'card'}, h('h3', {}, title), kind && h('p', {}, badge[kind]()), kids);

function numbersCard(w) {
  const n = w.numbers || {}, rows = [];
  const names = {norm_q: 'długość Q (czego szuka)', norm_k: 'długość K (po czym poznaje)', norm_v: 'długość V (co bierze)', norm_o: 'długość O (co zapisuje)',
    norm_gate: 'długość bramki', norm_up: 'długość wejścia', norm_down: 'długość zapisu', gate_up: 'zgodność bramki z wejściem', norm: 'długość macierzy'};
  for (const k in names) if (k in n) rows.push(h('tr', {}, h('td', {}, names[k]), h('td', {class: 'num'}, num(n[k]))));
  const list = (title, xs) => xs && xs.length ? h('p', {}, title, xs.map(x => piece(x))) : null;
  return card('Liczby', null, h('table', {}, rows), list('Te same K i V mają też: ', n.sharing), list('Należy do: ', w.part_of),
    w.biggest && h('div', {}, h('p', {}, 'Neurony z największym iloczynem długości wejścia i zapisu:'), w.biggest.map(x => piece(x.piece))));
}

function hereCard(w, t, pos) {
  const body = [];
  if (t.attention) {
    const n = S.words.length, grid = [h('span', {class: 'label'})];
    S.words.forEach(x => grid.push(h('span', {class: 'label top'}, x)));
    t.attention.forEach((row, p) => { grid.push(h('span', {class: 'label'}, S.words[p])); row.forEach((v, s) => grid.push(s > p ? h('span') :
      h('button', {class: 'cell', 'data-tip': `„${S.words[p]}” patrzy na „${S.words[s]}”: ${pct(v)}\nKliknij, aby wyłączyć to spojrzenie.`, style: {'background-color': heat(v)}, onclick: () => addEdit(`${w.piece}[${p}:${s}]=off`)}))); });
    body.push(h('p', {class: 'muted'}, 'Wiersz to słowo, kolumna to miejsce, na które patrzy.'),
      h('div', {class: 'scroll'}, h('div', {class: 'heat', style: {'grid-template-columns': `max-content repeat(${n}, 17px)`}}, grid)));
  } else {
    const values = t.act || t.size, max = Math.max(...values.map(Math.abs));
    body.push(h('table', {}, h('tr', {}, h('th', {}, 'słowo'), h('th', {}, t.act ? 'wartość neuronu' : 'długość zapisu'), h('th', {})),
      values.map((v, i) => h('tr', {}, h('td', {}, at(i)), h('td', {style: {width: '50%'}}, bar(v, max, !!t.act)), h('td', {class: 'num'}, num(v))))));
  }
  body.push(h('h3', {style: {'margin-top': '10px'}}, `Zapis przy „${S.words[pos]}” ciągnie w stronę słów`), words(t.writes.more), h('p', {class: 'muted'}, `Długość zapisu: ${num(t.size[pos])}`));
  return card('Na tym zdaniu', null, body);
}

function wordsCard(w) {
  const row = (a, b) => h('p', {}, h('span', {class: 'muted'}, a), b);
  const note = h('p', {class: 'muted'}, 'Słowa wejściowe bierzemy po MLP warstwy 0, bo tam sieć przerabia każde słowo. Zmian z dalszych warstw nie widać.');
  if (w.channels) return card('Słowa: co czyta i co zapisuje', 'alike', w.channels.length ? w.channels.map(c => h('div', {style: {'border-top': '1px solid var(--line)', 'padding-top': '6px'}},
    h('p', {class: 'muted'}, `Kanał z ${pct(c.share)} siły`), c.sides.map(s => h('div', {}, row('czyta ', words(s.reads)), row('→ zapisuje ', words(s.writes)))))) : none('Ta głowica nic nie zapisuje.'), note);
  if (w.reads) return card('Słowa: co czyta', 'alike', w.reads.map(c => h('div', {}, row(`${pct(c.share)} siły `, words(c.more)), row('przeciwnie ', words(c.less)))), note);
  if (w.kind === 'N') return card('Słowa: co czyta i co zapisuje', 'alike', [['gate', 'bramkę otwiera '], ['up', 'na plus działa '], ['down', '→ zapisuje ']].map(([k, title]) =>
    h('div', {}, row(title, words(w[k].more)), row('przeciwnie ', words(w[k].less)))), h('p', {class: 'muted'}, 'Gdy wejście jest ujemne, neuron zapisuje słowa „przeciwne”.'), note);
  return null;
}

function signCard(w) {
  const one = (title, x) => h('div', {}, h('p', {}, h('strong', {}, title + ': ' + VERDICTS[x.verdict])), h('p', {class: 'muted'}, `Wskaźnik ${num(x.score)}, próg losowy ${num(x.limit)}.`,
    x.ranks ? ` To samo słowo trafia do pierwszej dziesiątki dla ${pct(x.ranks.top10)} z ${x.ranks.sample} słów. Losowo byłoby to ${num(100 * x.ranks.random_top10, 2)}%.` : ''));
  return card('Kopiuje? Dopasowuje?', 'alike', one('Kopiuje słowo, na które patrzy', w.copying), one('Szuka takiego samego słowa', w.matching),
    h('p', {class: 'muted'}, 'Dopasowanie w odległości ', Object.entries(w.matching.distances).map(([d, v]) => `${d}: ${num(v)}`).join(', '), '. „Tak” wymaga przekroczenia progu i co najmniej 10% trafień.'));
}

function partnersCard(w) {
  const port = {Q: 'Q', K: 'K', V: 'V', gate: 'bramka', up: 'wejście'};
  const block = (title, sides) => h('div', {}, h('h3', {}, title), sides.map(x => {
    const kind = x.kind === 'H' ? 'głowice' : 'neurony';
    if (!x.found.length) return h('p', {class: 'none'}, `${kind}: nic nie znaleziono${x.checked ? ` (${x.checked.toLocaleString('pl-PL')} sprawdzonych)` : ', bo dalej nie ma warstw'}`);
    return h('table', {}, h('tr', {}, h('th', {}, kind), h('th', {}, 'łączy się przez'), h('th', {class: 'num', 'data-tip': `próg losowy: ${num(x.limit, 3)}`}, '× próg')),
      x.found.slice(0, 6).map(r => h('tr', {}, h('td', {}, piece(r.piece)), h('td', {}, port[r.port] || port[r.mine] || ''), h('td', {class: 'num', 'data-tip': `siła ${num(r.strength, 3)}`}, num(Math.abs(r.strength) / x.limit, 1)))));
  }));
  return card('Najsilniejsi partnerzy', 'alike', block('Wcześniejsi zapisują to, co ta część czyta', w.partners.earlier), block('Późniejsi czytają to, co ta część zapisuje', w.partners.later),
    h('p', {class: 'muted'}, '1,0 to najlepszy wynik losowych ułożeń z zapasem. Czy połączenie działa, sprawdzi zmiana typu L0.H0->L1.H0=off.'));
}

function repeatsCard(w) {
  const titles = {output: 'Zapisuje to samo', attention: 'Patrzy tak samo', whole: 'Cały neuron podobny'};
  return card('Najbliższe powtórki', 'alike', Object.entries(w.repeats).map(([k, x]) => h('div', {}, h('h3', {}, titles[k]),
    x.found.length ? h('table', {}, x.found.map(r => h('tr', {}, h('td', {}, piece(r.piece)), h('td', {style: {width: '45%'}}, bar(r.strength, 1, true)), h('td', {class: 'num'}, signed(r.strength))))) :
      h('p', {class: 'none'}, `nic nie znaleziono, najbliżej jest ${x.best.piece} (${signed(x.best.strength)}, próg ${num(x.limit)})`))),
    h('p', {class: 'muted'}, '1 to ten sam kierunek, −1 dokładnie przeciwny, 0 brak związku.'));
}

function aimCard(w) {
  const body = h('div', {}, none('Kompiluję i porównuję…'));
  const show = async mode => {
    body.replaceChildren(none('Kompiluję i porównuję…'));
    try {
      const r = await api('aim', {piece: w.piece, ids: S.ids, mode});
      const code = h('pre', {tabindex: 0}, r.source.split(/(#[^\n]*|\b(?:net|fn|let|return|weights?|opset|ir)\b)/).map(x =>
        x.startsWith('#') ? h('span', {class: 'c'}, x) : /^(net|fn|let|return|weights?|opset|ir)$/.test(x) ? h('span', {class: 'k'}, x) : x));
      const status = mode === 'exact' ? [h('p', {class: 'verdict'}, r.exact ? '✓ Kod dokładny' : '✗ Kod niezgodny z siecią'),
        h('p', {}, `Uruchomiony na tym zdaniu obok sieci. W FP64 po zaokrągleniu do FP32 różni się ${r.f64.different} z ${r.f64.values} liczb. W FP32 różni się ${r.f32.different}, najwyżej o ${r.f32.max.toExponential(1).replace('.', ',')}, bo inna jest kolejność sumowania.`),
        h('p', {class: 'muted'}, `Działania są w kodzie, a ${num(r.size / 1e6, 2)} MB liczb w pliku wag. Pliki zapisze polecenie `, h('code', {}, `kod ${w.piece} "zdanie" --zapisz katalog`), '.')] :
        [h('p', {class: 'verdict'}, '✎ Szkic, nie dokładny opis'), h('p', {}, `Reguła: ${r.text}. Na tym zdaniu pokrywa ${pct(r.overlap)} uwagi głowicy.`),
          h('p', {}, `Po wstawieniu tej reguły zamiast uwagi głowicy szansa odpowiedzi zmienia się z ${pct(r.test.before)} na ${pct(r.test.p)}${r.test.changed ? ' i zmienia się odpowiedź' : ''}. `, badge.cause()),
          h('p', {class: 'muted'}, 'Inne reguły: ', r.fits.slice(1, 4).map(f => `${f.rule} ${pct(f.overlap)}`).join(', '), '.'),
          h('div', {class: 'actions'}, h('button', {onclick: () => addEdit(`${w.piece}~${r.rule}`)}, 'Wstaw regułę do sieci'))];
      put(body, status, code);
    } catch (err) { body.replaceChildren(none(err.message)); }
  };
  show('exact');
  return card('Kod AIM', null, h('div', {class: 'actions'}, h('button', {onclick: () => show('exact')}, 'Dokładny'), w.kind === 'H' && h('button', {onclick: () => show('sketch')}, 'Czytelny szkic')), body);
}

function findingRow(r) {
  const test = r.kind === 'connection' && r.b && h('button', {title: 'Przetnij to połączenie na bieżącym zdaniu', onclick: () => addEdit(`${r.a}->${r.b}=off`)}, 'przetnij');
  return h('tr', {}, h('td', {}, r.label), h('td', {}, piece(r.a), r.b && r.b !== r.a ? ['– ', piece(r.b)] : ''), h('td', {class: 'num'}, num(r.strength)),
    h('td', {class: 'num'}, typeof r.certainty === 'number' ? num(r.certainty) : r.certainty), h('td', {}, r.pass_text), h('td', {}, r.note), h('td', {}, test || ''));
}
const findingTable = rows => h('div', {class: 'scroll'}, h('table', {}, h('tr', {}, ['rodzaj', 'części', 'siła', 'pewność', 'przebieg detektora', 'uwaga', ''].map(x => h('th', {}, x))), rows.map(findingRow)));

function findingsCard(w) {
  return card('Znaleziska z pliku', null, w.findings.length ? [h('p', {}, badge.alike()), findingTable(w.findings)] : none('Plik nie ma wpisów o tej części.'));
}

function drawFindings(f) {
  const file = h('input', {type: 'file', accept: '.json,application/json', 'aria-label': 'Plik findings.json', onchange: async e => {
    const x = e.target.files[0];
    if (!x) return;
    try { S.info.findings = await api('load_findings', {text: await x.text(), name: x.name}); drawFindings(S.info.findings); if (S.piece) drawPiece(); say(''); }
    catch (err) { say(err.message, true); }
  }});
  fill('findings', h('p', {}, 'Wczytaj findings.json z detektora porządku: ', file), f.source && h('p', {}, `${f.source}: ${f.rows.length} przyjętych, ${f.rejected.length} odrzuconych. `, badge.alike()),
    f.rows.length ? findingTable(f.rows.slice(0, 200)) : none('Nie wczytano jeszcze żadnych znalezisk.'),
    f.rows.length > 200 && h('p', {class: 'muted'}, 'Pokazujemy 200 najsilniejszych. Pozostałe są przy swoich częściach.'),
    f.rejected.length > 0 && h('details', {}, h('summary', {}, 'Odrzucone wpisy'), h('ul', {}, f.rejected.slice(0, 50).map(r => h('li', {}, `Wpis ${r.id}: ${r.reason}`)))));
}

// Mapa przyczyn.
const effect = (x, key = 'effect') => x[key] == null ? h('span', {class: 'none'}, 'nie zmierzono') : signed(x[key], 3);
const several = x => x.sd == null ? null : `±${num(x.sd, 2)}, dodatni w ${x.helps} z ${x.n}`;

// Panel postępu powstaje raz. Potem zmieniają się tylko liczby, więc przycisk nie ucieka spod palca ani klawiatury.
function progressPanel(panel) {
  const text = h('span'), line = h('progress', {'aria-label': 'Postęp liczenia'});
  const stop = h('button', {type: 'button', onclick: async () => {
    stop.disabled = true; stop.textContent = 'Przerywam…';
    try { await api('map_stop'); } catch (err) { say(err.message, true); stop.disabled = false; stop.textContent = 'Przerwij'; }
  }}, 'Przerwij');
  fill(panel, h('p', {}, text, ' ', stop), line);
  return r => {
    text.textContent = `${r.stage[0].toUpperCase() + r.stage.slice(1)}: ${r.done} z ${r.total || '…'}, ${num(r.seconds, 0)} s`;
    line.max = r.total || 1; line.value = r.done;
  };
}

// Mapa i porównanie A/B liczą się w tle, ale nigdy naraz. kind mówi, na które z nich czeka ten panel.
async function follow(panel, kind, draw, fresh, opening = false) {
  let show;
  for (;;) {
    const r = await api('map_status');
    if (!fresh()) return;
    if (r.kind !== kind) return fill(panel);
    if (r.state === 'error' && !opening) throw new Error(r.error);
    if (r.result) return draw(r.result);
    if (r.state !== 'running') return fill(panel);
    opening = false;
    show ||= progressPanel(panel);
    show(r);
    await new Promise(ok => setTimeout(ok, 400));
  }
}

function drawCauses(r, all = false) {
  const texts = r.texts.map(t => t.text);
  const by = Object.fromEntries(r.parts.map(p => [p.piece, p])), many = r.texts.length > 1;
  const known = r.parts.filter(p => p.effect != null), max = Math.max(...known.map(p => Math.abs(p.effect)), 1e-9);
  // Jedna bardzo ważna część nie może wygasić reszty, więc kolor kończy się na dziesiątym wyniku.
  const top = Math.max(Math.abs((known[9] || known.at(-1) || {effect: 1}).effect), 0.1);
  const cell = name => {
    const p = by[name];
    return h('button', {type: 'button', class: 'cell' + (p.effect == null ? ' none' : ''), 'aria-label': `${name}: ${p.effect == null ? p.reason : signed(p.effect, 3)}`,
      'data-tip': p.effect == null ? `${name}: ${p.reason}` : `${name}\nskutek ${signed(p.effect, 3)}\nwkład ${signed(p.share, 3)}`,
      style: p.effect == null ? null : {'background-color': twoSided(p.effect / top)}, onclick: () => openPiece(name)});
  };
  const grid = h('div', {class: 'heat', style: {'grid-template-columns': `max-content repeat(${S.info.heads}, 17px) 30px`}},
    h('span', {class: 'label'}), Array.from({length: S.info.heads}, (_, i) => h('span', {class: 'label'}, `H${i}`)), h('span', {class: 'label'}, 'MLP'),
    Array.from({length: S.info.layers}, (_, l) => [h('span', {class: 'label'}, `L${l}`), Array.from({length: S.info.heads}, (_, i) => cell(`L${l}.H${i}`)), cell(`L${l}.MLP`)]));
  const save = () => {
    const a = h('a', {href: URL.createObjectURL(new Blob([JSON.stringify(r, null, 1)], {type: 'application/json'})), download: 'mapa-przyczyn.json'});
    a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  };
  const one = r.texts.length === 1 && r.measure === 'odpowiedz' && r.places[0].words && r.loss[0] != null;
  const shown = all ? r.parts : r.parts.slice(0, 20);
  const sets = (title, rows, note) => h('div', {}, h('h3', {}, title), h('div', {class: 'scroll sets'}, h('table', {}, h('tr', {}, h('th', {}, 'części'), h('th', {class: 'num'}, 'razem'), h('th', {class: 'num'}, 'dodatek'), many && h('th', {}, 'rozrzut dodatku')),
    rows.map(x => h('tr', {}, h('td', {}, x.pieces.map((p, i) => [i ? '+ ' : '', piece(p)])), h('td', {class: 'num'}, effect(x.together)), h('td', {class: 'num'}, effect(x.extra)), many && h('td', {class: 'muted'}, several(x.extra)))))), note);
  const pairs = r.pairs && r.pairs.filter(x => x.extra.effect != null).sort((a, b) => b.extra.effect - a.extra.effect);
  const missing = r.reached.pairs.all - (pairs ? pairs.length : 0);
  const cut = pairs && !all && pairs.length > 12;
  fill('causes',
    r.notes.map(t => h('p', {class: r.stopped && t === r.notes[0] ? 'verdict' : ''}, t)),
    h('p', {}, r.kind === 'ciagi' ? `Losowe ciągi z powtórką, ziarno ${r.source.seed}.` : [texts.slice(0, 3).map(t => h('q', {}, t)), texts.length > 3 && h('details', {}, h('summary', {}, `Pozostałe zdania: ${texts.length - 3}`), texts.slice(3).map(t => h('q', {}, t))), r.source.chat && ' Zapisane jako pytania w rozmowie.']),
    h('p', {}, h('span', {class: 'badge cause'}, 'pomiar po wyłączeniu'), ` Tekstów: ${r.texts.length}. Pomiar: ${r.measure_text}. Wyłączanie: ${r.method_text}.`, r.fixed.length > 0 && ` Stale wyłączone: ${r.fixed.join(', ')}.`,
      one && [' Śledzone słowo: ', word(r.places[0].words[0]), `, szansa ${pct(Math.exp(-r.loss[0]))} w sieci bez zmian.`], ' Wynik dotyczy tylko tych tekstów i tego sposobu wyłączania.'),
    h('div', {class: 'actions'}, h('button', {type: 'button', onclick: save}, 'Zapisz JSON'), h('button', {type: 'button', onclick: () => drawCauses(r, !all)}, all ? 'Pokaż najważniejsze' : 'Pokaż wszystkie')),
    h('div', {class: 'causes'},
      h('div', {}, h('div', {class: 'scroll'}, grid), h('p', {class: 'muted', style: {'margin-top': '8px'}}, 'przeszkadza ', h('span', {class: 'scale', style: {background: 'linear-gradient(90deg, var(--red), var(--mid), var(--blue))'}}), ' pomaga', h('br'), `pełny kolor od ${num(top)} nata`, h('br'), 'kreski: nie zmierzono')),
      h('div', {}, h('div', {class: 'scroll'}, h('table', {}, h('tr', {}, h('th', {}, 'część'), h('th', {class: 'long'}), h('th', {class: 'num'}, 'skutek'), h('th', {class: 'num'}, 'wkład'), many && h('th', {class: 'long'}, 'rozrzut skutku'), h('th', {})),
        shown.map(p => h('tr', {}, h('td', {}, piece(p.piece)), h('td', {class: 'long', style: {width: '26%'}}, p.effect != null && bar(p.effect, max, true)), h('td', {class: 'num'}, p.effect == null ? h('span', {class: 'none'}, p.reason) : effect(p)),
          h('td', {class: 'num'}, p.share == null ? '–' : signed(p.share, 3)), many && h('td', {class: 'muted long'}, several(p)), h('td', {class: 'mark'}, p.mark && '⚠ ' + p.mark, many && h('span', {class: 'short muted'}, several(p))))))),
        h('p', {class: 'muted'}, `Skutek to wzrost błędu w natach po wyłączeniu. 0,1 nata to szansa mniejsza o około 10%, a 0,7 o połowę. Wkład to rachunek ze śladu, ponad średnią wszystkich słów. Znak ⚠ pojawia się, gdy jedno wynosi co najmniej ${num(r.limits.big, 1)}, a drugie mniej niż ${num(r.limits.big, 1)} i jest co najmniej ${r.limits.ratio} razy mniejsze. Znak plus albo minus pomijamy.`),
        ['duży wkład, mały skutek', 'mały wkład, duży skutek'].map(mark => {
          const found = r.parts.filter(p => p.mark === mark);
          return h('p', {}, h('strong', {}, `${mark[0].toUpperCase() + mark.slice(1)}: `), found.length ? [found.slice(0, 12).map(p => piece(p.piece)), found.length > 12 && ` oraz inne: ${found.length - 12}`] : 'nic nie znaleziono');
        }))),
    r.sets.length > 0 && sets('Własne zestawy', r.sets),
    pairs && pairs.length > 0 && sets(cut ? 'Pary: największe dodatki w obie strony' : 'Pary', cut ? [...pairs.slice(0, 6), ...pairs.slice(-6)] : pairs,
      h('p', {class: 'muted'}, 'Dodatek to skutek pary minus oba skutki osobno. Dodatni sugeruje zapas: jedna część zastępuje drugą. Ujemny sugeruje wspólną drogę, ale wychodzi też wtedy, gdy jedna część psuje już prawie wszystko.')),
    missing > 0 && h('p', {class: 'none'}, `Pary: nie zmierzono ${missing} z ${r.reached.pairs.all}.`),
    !r.wanted_pairs && h('p', {class: 'none'}, 'Pary: nie zmierzono.'));
}

$('causeform').onsubmit = e => {
  e.preventDefault();
  const list = id => $(id).value.replace(/\s*\+\s*/g, '+').split(/[\s,;]+/).filter(Boolean), sequences = +$('cseq').value || 0;
  task('causes', async fresh => {
    say('');
    const args = {texts: sequences ? [] : $('ctexts').value.split('\n'), sequences, seed: +$('cseed').value, chat: $('cchat').checked, measure: $('cmeasure').value || null, method: $('cmethod').value,
      fixed: list('cfixed'), sets: list('csets').map(x => x.split('+')), pairs: $('cpairs').checked};
    await start('map_start', args, 'mapa');
    await follow('causes', 'mapa', drawCauses, fresh);
  });
};

async function start(name, args, kind) {
  try {
    await api(name, args);
  } catch (err) {   // Gdy takie samo zadanie już się liczy, pokazuj dalej jego postęp.
    const now = await api('map_status');
    if (now.state !== 'running' || now.kind !== kind) throw Object.assign(err, {keep: true});   // Nic nie ruszyło, więc poprzedni wynik zostaje.
    say(err.message, true);
  }
}

// Porównanie A/B.
// Mała liczba nie może wyglądać jak dokładne zero.
const about = (x, d) => x === 0 ? '0' : Math.abs(x) < 0.5 * 10 ** -d ? '≈ 0' : signed(x, d);
const size = x => x === 0 ? '0 (dokładnie)' : Math.abs(x) < 1e-3 ? tiny(x) : num(x, 4);
const change = x => (x > 0 ? '+' : '') + size(x);
const AB_PARTS = [[/^emb$/, '„emb” to początkowy stan, wzięty z tabeli słów.'], [/^out$/, '„out” to połączenia prowadzące wprost do odpowiedzi.'],
  [/\.stan$/, '„stan” to liczby stanu ustawione zmianą.'], [/^norma$/, '„norma” to ostatnia normalizacja, przed samą odpowiedzią.']];
const abName = name => /^L\d+\.(H\d+|MLP)$/.test(name) ? piece(name) : h('span', {class: 'word'}, name);
function abFirst(rel, limit) {   // Najpierw etap, potem słowo. Tak samo liczy netdbg/ab.py.
  for (let stage = 0; stage < rel.length; stage++) {
    const word = rel[stage].findIndex(v => v > 0 && v >= limit);
    if (word >= 0) return {stage, word, size: rel[stage][word]};
  }
  return null;
}
const share = x => x === 0 ? '0%' : x < 1e-4 ? (100 * x).toExponential(1).replace('.', ',') + '%' : num(100 * x, x < 0.01 ? 3 : 1) + '%';

function abSide(name, x, n) {
  const w = x.weights, text = x.texts?.[n];
  return h('p', {}, h('strong', {}, name + ': '), `wagi ${w.kind}`, w.round && ` ${w.round.toUpperCase()}`, `, zmiany: ${x.edits.join('; ') || 'brak'}`, text != null && `, zdanie${x.chat ? ' jako pytanie w rozmowie' : ''}: „${text}”`,
    w.round && h('span', {class: 'muted'}, ` Zaokrąglone części: ${w.parts.length < 7 ? w.parts.join(', ') : w.parts.length}. ${w.rule}`));
}

// Pokaż miejsce w widokach na górze. One znają tylko wagi bez zmian.
async function abJump(side, n, layer, pos) {
  S.edits = [...side.edits]; S.chat = side.chat; $('chat').checked = side.chat;
  if (side.texts) $('text').value = side.texts[n];
  drawChips(); say('');
  await load({ids: side.rows[n]}, {layer, stage: 'mlp', pos});
  showTab('mapa'); $('mapa').scrollIntoView({block: 'nearest'});
}

function drawAb(r, view = {}) {
  const v = {n: r.sentences.findIndex(x => x), limit: r.limit, all: false, ...view}, x = r.sentences[v.n];
  const again = more => drawAb(r, {...v, ...more});
  const out = [r.notes.map(t => h('p', {class: r.stopped && t === r.notes[0] || t.startsWith('BŁĄD') ? 'verdict' : ''}, t)), abSide('A', r.sides[0], Math.max(v.n, 0)), abSide('B', r.sides[1], Math.max(v.n, 0))];
  if (!x) return fill('abresult', out, none('Nie zmierzono żadnego zdania.'));
  const save = () => {
    const a = h('a', {href: URL.createObjectURL(new Blob([JSON.stringify({...r, limit: v.limit}, null, 1)], {type: 'application/json'})), download: 'porownanie-ab.json'});
    a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  };
  const several = r.sentences.length > 1, [wa, wb] = x.words;
  const at = (pos, name = 'słowo') => [`${name} ${pos} „`, word(wa[pos]), wa[pos] !== wb[pos] && [' / ', word(wb[pos])], '”'];
  const place = f => f ? [r.stages[f.stage], ', ', at(f.word), `, ${share(f.size)} wielkości stanu`] : 'nie ma';
  const limit = h('input', {type: 'number', id: 'ablimit', min: 0, max: 200, step: 'any', value: +(100 * v.limit).toPrecision(6), onchange: e => { v.limit = Math.max(0, +e.target.value / 100); fill('abover', place(abFirst(x.rel, v.limit))); }});
  const real = r.sides.map((s, i) => [s, 'AB'[i]]).filter(([s]) => s.weights.kind === 'bez zmian');
  const w = x.word;
  out.push(
    h('div', {class: 'actions'}, h('button', {type: 'button', onclick: save}, 'Zapisz JSON'),
      several && h('label', {}, 'Zdanie ', h('select', {id: 'absentence', onchange: e => again({n: +e.target.value, cell: null})},
        r.sentences.map((s, n) => h('option', {value: n, disabled: !s, selected: n === v.n}, `${n + 1}. ${(r.sides[0].texts?.[n] || '').slice(0, 60)}${s ? '' : ' (nie zmierzono)'}`))))),
    h('h3', {}, 'Gdzie się rozchodzą'),
    h('table', {class: 'sets', id: 'abfacts'},
      h('tr', {}, h('th', {}, 'pierwsza różnica w ogóle'), h('td', {}, place(abFirst(x.rel, 0)))),
      h('tr', {}, h('th', {}, h('label', {}, 'pierwsza znacząca, od ', limit, ' %')), h('td', {id: 'abover'}, place(abFirst(x.rel, v.limit)))),
      h('tr', {}, h('th', {}, 'pierwsza inna odpowiedź'), h('td', {}, w == null ? 'Końcowe odpowiedzi są wszędzie takie same.' : ['po ', at(w, 'słowie'), ': A „', word(x.answers[0].at(-1)[w]), `” ${pct(x.top[0][w])}, B „`, word(x.answers[1].at(-1)[w]), `” ${pct(x.top[1][w])}. `,
        r.where === 'koniec' && w < wa.length - 1 && 'Odległość i lista części niżej dotyczą tylko odpowiedzi po ostatnim słowie. To miejsce obejmie pomiar po każdym słowie.',
        h('br'), badgeCount(), ` W odczycie ze stanów pośrednich inna na stałe od warstwy ${x.since[w]}. `,
        h('div', {class: 'actions'}, real.map(([s, name]) => h('button', {type: 'button', onclick: () => abJump(s, v.n, x.since[w], w)}, `Pokaż w mapie ${name}`)),
        h('button', {type: 'button', onclick: () => choose(2 * x.since[w] + 2, w)}, 'Skocz w tabeli niżej'))])),
      h('tr', {}, h('th', {}, 'po ostatnim słowie'), h('td', {}, 'A „', word(x.answers[0].at(-1).at(-1)), `” ${pct(x.top[0].at(-1))}, B „`, word(x.answers[1].at(-1).at(-1)), `” ${pct(x.top[1].at(-1))}`)),
      h('tr', {}, h('th', {}, 'odległość odpowiedzi'), h('td', {}, `${r.where_text}: ${size(x.distance)}${x.distance ? ' nata' : ''}`,
        x.change != null && x.targets.length === 1 && [`, szansa słowa `, word(x.targets[0]), `: zmiana logarytmu z A na B ${change(x.change)}`],
        x.change != null && x.targets.length > 1 && `, średnia zmiana logarytmu szansy śledzonych słów z A na B ${change(x.change)}`,
        h('div', {class: 'muted'}, 'Zero znaczy, że wszystkie słowa mają w A i B dokładnie te same szanse. Im większa odległość, tym bardziej szanse się różnią. Kolejność stron jej nie zmienia.')))));
  const cells = [];
  const tell = (stage, pos) => cells[stage][pos].getAttribute('data-tip').replaceAll('\n', ', ');
  const choose = (stage, pos) => {
    const on = $('abresult').querySelector('.chosen');
    if (on) on.classList.remove('chosen');
    v.cell = [stage, pos]; cells[stage][pos].classList.add('chosen');
    cells[stage][pos].scrollIntoView({block: 'nearest', inline: 'nearest'});
    fill('abcell', tell(stage, pos));
  };
  const keys = e => {
    const [ds, dp] = {ArrowUp: [-1, 0], ArrowDown: [1, 0], ArrowLeft: [0, -1], ArrowRight: [0, 1]}[e.key] || [];
    if (ds == null) return;
    e.preventDefault();
    const [s, p] = v.cell || [0, 0], keep = (a, n) => Math.max(0, Math.min(n - 1, a));
    choose(keep(v.cell ? s + ds : s, x.rel.length), keep(v.cell ? p + dp : p, wa.length));
  };
  // Skala logarytmiczna: od 0,01% do 100% wielkości stanu.
  const tint = d => heat(1 + Math.log10(Math.max(d, 1e-4)) / 4);
  out.push(h('h3', {}, 'Jak różnica rośnie'),
    h('div', {class: 'scroll growth', tabindex: 0, onkeydown: keys, 'aria-label': 'Wielkość różnicy po każdym etapie i słowie. Strzałki wybierają komórkę.'}, h('div', {class: 'heat', style: {'grid-template-columns': `max-content repeat(${wa.length}, minmax(26px, 74px))`}},
      h('span', {class: 'word corner'}), wa.map((t, i) => h('span', {class: 'word', title: `${i} ${t}`}, t)),
      x.rel.map((row, stage) => [h('span', {class: 'label'}, r.stages[stage]), row.map((d, pos) => {
        const l = stage === r.stages.length - 1 ? x.other.length - 1 : stage && stage % 2 === 0 ? stage / 2 - 1 : -1, other = l >= 0 && x.other[l][pos];
        const chosen = v.cell && v.cell[0] === stage && v.cell[1] === pos;
        const cell = h('span', {onclick: () => choose(stage, pos), class: 'cell' + (d === 0 ? ' exact' : '') + (other ? ' other' : '') + (chosen ? ' chosen' : ''), style: d === 0 ? null : {'background-color': tint(d)},
          'data-tip': `${r.stages[stage]}, słowo ${pos} „${wa[pos]}”
różnica: ${share(d)} wielkości stanu` + (l >= 0 ? `
odpowiedź A: ${x.answers[0][l][pos]}
odpowiedź B: ${x.answers[1][l][pos]}` : '')});
        (cells[stage] ||= [])[pos] = cell;
        return cell;
      })]))),
    h('p', {id: 'abcell', role: 'status'}, v.cell ? tell(...v.cell) : 'Kliknij komórkę albo użyj strzałek w tabeli, żeby zobaczyć liczbę.'),
    h('p', {class: 'muted'}, h('span', {class: 'scale', style: {background: `linear-gradient(90deg, ${heat(0)}, ${heat(0.5)}, ${heat(1)})`}}), ' od 0,01% do 100% wielkości stanu, skala logarytmiczna. Pusta komórka: dokładnie zero. Czerwony brzeg: inna najlepsza odpowiedź w odczycie z tego miejsca.'));
  if (several) {
    const done = r.sentences.filter(Boolean), stat = done[0].rel.map((_, s) => {
      const m = done.map(y => y.rel[s].reduce((a, b) => a + b) / y.rel[s].length), mean = m.reduce((a, b) => a + b) / m.length;
      return [mean, m.length > 1 ? Math.sqrt(m.reduce((a, b) => a + (b - mean) ** 2, 0) / (m.length - 1)) : null];
    }), top = Math.max(...stat.map(s => s[0]), 1e-12);
    out.push(h('details', {}, h('summary', {}, `Średnio po wszystkich zdaniach (${done.length})`), h('div', {class: 'scroll sets'}, h('table', {}, h('tr', {}, h('th', {}, 'etap'), h('th', {}, 'różnica względem stanu'), h('th', {class: 'num'}, 'średnia'), h('th', {class: 'num'}, 'rozrzut')),
      stat.map(([m, sd], s) => h('tr', {}, h('td', {}, r.stages[s]), h('td', {style: {width: '45%'}}, bar(m, top)), h('td', {class: 'num'}, share(m)), h('td', {class: 'num'}, sd == null ? '–' : '±' + share(sd))))))));
  }
  out.push(abLists(r, v, again));
  fill('abresult', out);
}
const badgeCount = () => h('span', {class: 'badge sum'}, 'rachunek, nie przyczyna');

function abLists(r, v, again) {
  if (!r.causes) return none('Części: nie zmierzono.');
  const d = r.distance;
  if (d.effect == null) return none('Części: nie zmierzono.');
  if (d.effect === 0) return none(r.sentences.some(x => x && abFirst(x.rel, 0)) ? `Odległość jest dokładnie zero (${r.where_text}), więc nie ma czego przypisać częściom. Różnica jest tylko w innych miejscach.${r.where === 'koniec' ? ' Obejmie je pomiar po każdym słowie.' : ''}`
    : 'Nie ma różnicy, więc nie ma czego przypisać częściom.');
  const lists = [r.restore, r.insert].map(rows => rows.filter(x => x.gone.effect != null));
  const rank = lists.map(rows => new Map(rows.map((x, i) => [x.part, i + 1])));
  const missing = [r.restore, r.insert].map(rows => rows.filter(x => x.reason === 'nie zmierzono').length), equal = r.restore.filter(x => x.reason === 'taka sama w A i B').length;
  const max = Math.max(...lists.flat().map(x => Math.abs(x.gone.effect)), 1e-12), many = d.n > 1;
  const chance = lists.flat().some(x => x.chance.effect != null);
  const list = (k, title, what) => {
    const rows = lists[k], cut = v.all || rows.length <= 16 ? rows : [...rows.slice(0, 10), null, ...rows.slice(-5)];
    return h('div', {class: 'ablist'}, h('h4', {}, title), h('p', {class: 'muted'}, what), missing[k] > 0 && h('p', {class: 'none'}, `Nie zmierzono części: ${missing[k]}.`),
      h('div', {class: 'scroll'}, h('table', {}, h('tr', {}, h('th', {}, 'część'), h('th', {class: 'long'}), h('th', {class: 'num'}, 'znika'), h('th', {class: 'num'}, 'naty'), chance && h('th', {class: 'num long', title: 'jaka część zmiany szansy śledzonego słowa idzie za tą częścią'}, 'szansa słowa'), h('th', {class: 'num'}, 'na drugiej liście')),
        cut.map(x => x ? h('tr', {}, h('td', {}, abName(x.part)), h('td', {class: 'long', style: {width: '22%'}}, bar(x.gone.effect, max, true)), h('td', {class: 'num'}, x.share == null ? '–' : about(100 * x.share, 1) + '%'),
          h('td', {class: 'num'}, about(x.gone.effect, 4), many && h('div', {class: 'muted'}, x.gone.sd == null ? '' : `±${size(x.gone.sd)}, dodatni w ${x.gone.helps} z ${x.gone.n}`)),
          chance && h('td', {class: 'num long'}, x.chance.effect == null ? '–' : about(x.chance.effect, 3)), h('td', {class: 'num'}, rank[1 - k].has(x.part) ? `${rank[1 - k].get(x.part)}. z ${lists[1 - k].length}` : 'nie zmierzono'))
          : h('tr', {}, h('td', {colspan: 6, class: 'muted'}, `… oraz inne: ${rows.length - 15}`))))));
  };
  return [h('h3', {}, 'Która część odpowiada za różnicę'),
    h('p', {}, h('span', {class: 'badge cause'}, 'pomiar po zamianie części'), ` Odległość A i B (${r.where_text}): ${size(d.effect)} nata`, many && ` (średnia, rozrzut ±${size(d.sd)}, zdań: ${d.n})`, '. „Znika” mówi, jaka jej część przepada po zamianie jednej części sieci. Wartość ujemna: po zamianie jest dalej niż było.'),
    h('div', {class: 'lists'}, list(0, 'W B część wzięta z A', 'O ile B zbliża się do A, gdy bierze z A tylko tę część.'), list(1, 'W A część wzięta z B', 'O ile A zbliża się do B, gdy bierze z B tylko tę część.')),
    h('p', {class: 'muted'}, 'Listy mogą się nie zgadzać. To znaczy, że znaczenie części zależy od reszty sieci. Udziały nie muszą sumować się do 100%.', chance && h('span', {class: 'long'}, ' „Szansa słowa” to ta część zmiany logarytmu szansy śledzonego słowa, która idzie za daną częścią sieci.'),
      r.kind === 'wyniki' && AB_PARTS.filter(([p]) => lists.flat().some(x => p.test(x.part))).map(([, text]) => ' ' + text),
      equal > 0 && ` Części takie same w A i B: ${equal}. Nie ma ich na liście.`, r.exact != null && ` Kontrola: wszystkie części naraz dają dokładnie drugą stronę: ${r.exact ? 'tak' : 'NIE'}.`, ' Wynik dotyczy tylko tych zdań.'),
    lists.some(rows => rows.length > 16) && h('button', {type: 'button', onclick: () => again({all: !v.all})}, v.all ? 'Pokaż najważniejsze' : 'Pokaż wszystkie części')];
}

$('abform').onsubmit = e => {
  e.preventDefault();
  const split = (id, by) => $(id).value.split(by).map(x => x.trim()).filter(Boolean), texts = split('atexts', '\n'), other = split('btexts', '\n');
  const parts = split('abparts', /[\s,;]+/);
  if (parts.length && !['aweights', 'bweights'].some(id => $(id).value.startsWith('int'))) return say('Pole „Co zaokrąglić” działa z wagami INT8 albo INT4. Wybierz je dla A albo B.', true);
  const side = (texts, name) => {
    const kind = $(name + 'weights').value;
    return {texts, edits: split(name + 'edits', ';'), chat: $('abchat').checked, weights: kind === 'other' ? {other: true} : kind ? {round: kind, parts} : null};
  };
  task('abresult', async fresh => {
    say('');
    await start('ab_start', {a: side(texts, 'a'), b: side(other.length ? other : texts, 'b'), where: $('abwhere').value, target: $('abword').value.trim() || null, causes: $('abcauses').checked}, 'ab');
    await follow('abresult', 'ab', drawAb, fresh);
  });
};
$('abswap').onclick = () => {
  if ($('btexts').value.trim()) [$('atexts').value, $('btexts').value] = [$('btexts').value, $('atexts').value];
  [$('aedits').value, $('bedits').value] = [$('bedits').value, $('aedits').value];
  [$('aweights').value, $('bweights').value] = [$('bweights').value, $('aweights').value];
};

function drawHeads() {
  task('heads', async () => {
    fill('heads', none('Czytam wagi wszystkich głowic…'));
    const o = await api('heads');
    const grid = (title, rows, limit) => h('div', {}, h('h3', {}, title), h('div', {class: 'heat', style: {'grid-template-columns': `max-content repeat(${S.info.heads}, 17px)`}},
      h('span', {class: 'label'}), rows[0].map((_, i) => h('span', {class: 'label'}, `H${i}`)),
      rows.map((row, l) => [h('span', {class: 'label'}, `L${l}`), row.map((v, i) => h('button', {class: 'cell', 'aria-label': `L${l}.H${i}: ${num(v)}`, 'data-tip': `L${l}.H${i}: ${num(v)}${Math.abs(v) < limit ? '\nponiżej progu losowego' : ''}`,
        style: {'background-color': Math.abs(v) < limit ? 'var(--mid)' : twoSided(v)}, onclick: () => openPiece(`L${l}.H${i}`)}))])));
    fill('heads', h('p', {}, badge.alike()), h('div', {class: 'cols'}, grid('Kopiuje słowo', o.copying, o.limit_copying), grid('Szuka takiego samego słowa', o.matching['1'], o.limit_matching)),
      h('p', {class: 'muted', style: {'margin-top': '8px'}}, 'osłabia ', h('span', {class: 'scale', style: {background: 'linear-gradient(90deg, var(--red), var(--mid), var(--blue))'}}), ' wzmacnia. Szare pola są poniżej progu losowego. Kliknij pole, aby zobaczyć głowicę.'));
  });
}

// Zmiany i zatrzymania.
const chip = (text, remove) => h('span', {class: 'chip'}, text, h('button', {'aria-label': `Usuń ${text}`, onclick: remove}, '×'));
function drawChips() {
  document.body.classList.toggle('edited', S.edits.length > 0);  // Wtedy porównanie stoi wyżej.
  fill('stops', S.stops.map((x, i) => chip(x, () => { S.stops.splice(i, 1); drawChips(); })));
  fill('edits', S.edits.map((x, i) => chip(x, () => { S.edits.splice(i, 1); drawChips(); say(''); load({ids: S.ids}, S.at); })));
}
async function addEdit(text) {
  if (!text || S.edits.includes(text)) return;
  try {
    await api('run', {...common(), edits: [...S.edits, text]});
    S.edits.push(text); say(''); drawChips();
    await load({ids: S.ids}, S.at);
    say(`Dodano zmianę ${text}. Porównanie jest w panelu „Przed zmianą i po niej”. Mapa pokazuje już sieć po zmianie.`);
  } catch (err) { say(err.message, true); }
}
function addStop(text) {
  if (text && !S.stops.includes(text)) S.stops.push(text);
  drawChips(); say('');
}

$('go').onclick = () => task('run', async fresh => {
  const end = S.at.layer === S.info.layers - 1 && S.at.stage === 'mlp';
  const r = await api('stop', {...common(), stops: S.stops, edits: S.edits, max_new: +$('maxnew').value || 0,
    after: end || S.at.layer < 0 ? null : [S.at.layer, S.at.stage]});
  if (!fresh()) return;
  if (!r.hit) return say(`Żaden warunek nie został spełniony${end ? '' : ' od tego miejsca'}.${r.new ? ` Sprawdzony tekst: ${r.words_text.join('')}` : ''}`);
  await load({ids: r.ids}, {layer: r.layer, stage: r.stage, pos: r.words.at(-1)});
  say(`Stop na ${r.hit}: warstwa ${r.layer}, ${r.stage === 'uwaga' ? 'po uwadze' : 'po MLP'}, słowa: ${r.words.map(i => `${i} „${r.words_text[i]}”`).join(', ')}.` + (r.new ? ` Dopisano ${r.new}.` : ''));
});
$('append').onclick = () => S.run && load({ids: [...S.ids, S.run.answer[0].id]});
$('sentence').onsubmit = e => {
  e.preventDefault();
  S.chat = $('chat').checked;
  S.edits = []; drawChips(); say('');
  load({text: $('text').value});
};
$('addstop').onsubmit = e => { e.preventDefault(); const i = e.target.elements[0]; addStop(i.value.trim()); i.value = ''; };
$('addedit').onsubmit = async e => { e.preventDefault(); const i = e.target.elements[0]; await addEdit(i.value.trim()); if (S.edits.includes(i.value.trim())) i.value = ''; };
$('steps').addEventListener('click', e => { const b = e.target.closest('[data-step]'); if (b) step(b.dataset.step); });
$('map').addEventListener('keydown', e => {
  const s = {ArrowUp: 'layer:-1', ArrowDown: 'layer:1', ArrowLeft: 'word:-1', ArrowRight: 'word:1', Home: 'start', End: 'end'}[e.key];
  if (s) { e.preventDefault(); step(s); }
});

// Dymek z liczbą. Bez myszy te same liczby są w tabelach, w opisach albo pod wybraną komórką.
const tip = h('div', {id: 'tip', hidden: true});
document.body.append(tip);
document.addEventListener('pointerover', e => {
  const x = e.target.closest?.('[data-tip]');
  tip.hidden = !x;
  if (x) tip.textContent = x.getAttribute('data-tip');
});
document.addEventListener('pointermove', e => {
  if (tip.hidden) return;
  tip.style.left = Math.min(e.clientX + 12, innerWidth - tip.offsetWidth - 6) + 'px';
  tip.style.top = Math.min(e.clientY + 14, innerHeight - tip.offsetHeight - 6) + 'px';
});

function showTab(name) {
  document.body.dataset.tab = name;
  for (const b of $('tabs').children) b.toggleAttribute('aria-current', b.dataset.tab === name);
  if (name === 'mapa' && S.run) moved();
}

const HELP = [['Zmiany'], ['L23.H4=off', 'wyłącz głowicę'], ['L23.H4[4]=off', 'tylko przy słowie 4'], ['L23.H4[4:3]=off', 'słowo 4 nie patrzy na słowo 3'], ['L23.H4*0.5', 'osłab o połowę'],
  ['L23.H4~pierwsze', 'zastąp uwagę regułą'], ['L23.H4<-The capital of Poland is', 'weź wynik z innego zdania o tej samej liczbie tokenów'], ['L10.N17=2.5', 'ustaw neuron'], ['L10.MLP=off', 'wyłącz MLP'],
  ['L10=off', 'wyłącz całą warstwę'], ['L10.R40=0', 'ustaw jedną liczbę stanu'], ['L0.MLP->L23.H4=off', 'przetnij jedno połączenie'], ['L0.MLP->L23.Q4<-The capital of Poland is', 'jedno połączenie widzi wynik z innego zdania'],
  ['L23.H4->out=off', 'odetnij część od samej odpowiedzi'],
  ['Zatrzymania'], ['L10', 'po warstwie 10'], ['L23.H4[:3]>0.5', 'głowica patrzy na słowo 3'], ['L10.N17>3', 'neuron powyżej progu'], ['L10.R40<-5', 'liczba stanu poniżej progu'],
  ['slowo=␣is', 'krok dochodzi do słowa'], ['odpowiedz=␣Paris', 'to słowo jest już najlepszą odpowiedzią']];

(async () => {
  $('helptext').append(...HELP.flatMap(([a, b]) => b ? [h('code', {}, a), h('span', {}, b)] : [h('strong', {}, a), h('span')]));
  $('tabs').append(...[...document.querySelectorAll('section')].map(s => h('button', {'data-tab': s.id, 'aria-current': s.id === 'mapa', onclick: () => showTab(s.id)}, s.dataset.title)));
  try {
    S.info = await api('info');
  } catch (err) { return say(err.message, true); }
  const i = S.info;
  $('model').textContent = `${i.model}: ${i.layers} warstw, ${i.heads} głowic w ${i.groups} grupach, ${i.neurons} neuronów w warstwie`;
  $('examples').append(...i.examples.map(x => h('option', {value: x})));
  $('text').value = i.examples[0];
  for (const id of ['aweights', 'bweights']) $(id).append(...[['', 'bez zmian'], ['int8', 'INT8'], ['int4', 'INT4'], ...(i.other ? [['other', 'drugi katalog']] : [])].map(([v, t]) => h('option', {value: v}, t)));
  drawFindings(i.findings); drawPiece();
  await load({text: i.examples[0]});
  task('causes', fresh => follow('causes', 'mapa', drawCauses, fresh, true));
  task('abresult', fresh => follow('abresult', 'ab', drawAb, fresh, true));  // Mapa zaczęta przed odświeżeniem strony liczy się dalej.
  drawHeads();
})();
