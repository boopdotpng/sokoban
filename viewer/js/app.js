import { parseLevel, parseLevelFile, initialState, step, simulate, isSolved, boxesOnGoals, stateToRows } from './engine.js';
import { Board } from './render.js';
import { solve, ACTION_OF } from './solver.js';

const $ = (id) => document.getElementById(id);
const reduceMotion = matchMedia('(prefers-reduced-motion: reduce)').matches;
const MOVE_MS = reduceMotion ? 1 : 115;
const fmt = (x, d = 2) => (x == null || Number.isNaN(x) ? '–' : Number(x).toFixed(d));
const signed = (x) => (x == null ? '–' : (x > 0 ? '+' : x < 0 ? '−' : '') + Math.abs(x).toFixed(2));
const el = (tag, cls, text) => {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text != null) e.textContent = text;
  return e;
};

// ======================================================== modes

let mode = 'play';
function setMode(m) {
  mode = m;
  for (const b of document.querySelectorAll('.modes button')) b.setAttribute('aria-pressed', String(b.dataset.mode === m));
  $('play-view').hidden = m !== 'play';
  $('watch-view').hidden = m !== 'watch';
  localStorage.setItem('sokoban:mode', m);
  requestAnimationFrame(() => {
    play.board.resize();
    watch.focusBoard.resize();
    for (const c of watch.cards) c.board.resize();
    play.dirty = watch.dirty = true;
  });
  if (m === 'watch' && !watch.runsLoaded) loadRuns();
}
for (const b of document.querySelectorAll('.modes button')) b.addEventListener('click', () => setMode(b.dataset.mode));

// ======================================================== play

const play = {
  sets: [],
  set: 0,
  idx: 0,
  lv: null,
  frames: [],
  animStart: 0,
  bump: null, // { a, start } when walking into a wall
  board: new Board($('play-canvas')),
  dirty: true,
};

const FALLBACK = [{ name: 'Warm-up', rows: ['#######', '#     #', '# @$ .#', '#     #', '#######'] }];
const doneKey = (setName, lvName) => `sokoban:done:${setName}:${lvName}`;

async function loadLevelSets() {
  let files = ['starter.txt'];
  try {
    const r = await fetch('/api/levels');
    if (r.ok) files = await r.json();
  } catch { /* no server API: try the default file */ }
  for (const f of files) {
    try {
      const r = await fetch(`/levels/${f}`);
      if (!r.ok) continue;
      const levels = parseLevelFile(await r.text());
      if (levels.length) play.sets.push({ name: f.replace(/\.(txt|xsb|sok)$/, ''), levels });
    } catch { /* skip unreadable files */ }
  }
  if (!play.sets.length) play.sets.push({ name: 'built-in', levels: FALLBACK });
  const last = JSON.parse(localStorage.getItem('sokoban:last') || 'null');
  const si = last ? play.sets.findIndex((s) => s.name === last.set) : -1;
  renderSetSelect();
  openLevel(Math.max(0, si), si >= 0 ? last.idx : 0);
}

function renderSetSelect() {
  const sel = $('set-select');
  sel.replaceChildren(...play.sets.map((s, i) => {
    const o = el('option', null, `${s.name} (${s.levels.length} levels)`);
    o.value = i;
    return o;
  }));
  sel.value = play.set;
}
$('set-select').addEventListener('change', (e) => openLevel(Number(e.target.value), 0));

function openLevel(setIdx, idx) {
  const set = play.sets[setIdx];
  idx = Math.max(0, Math.min(set.levels.length - 1, idx));
  play.set = setIdx;
  play.idx = idx;
  $('set-select').value = setIdx;
  const level = set.levels[idx];
  try {
    play.lv = parseLevel(level.rows);
  } catch (err) {
    $('level-name').textContent = `Can't load this level: ${err.message}`;
    return;
  }
  play.frames = [{ state: initialState(play.lv), ev: null }];
  play.bump = null;
  play.board.setLevel(play.lv);
  $('solved-banner').hidden = true;
  $('level-num').textContent = idx + 1;
  // Level names in our files start with their number; don't show it twice.
  $('level-name').textContent = level.name.replace(new RegExp(`^${idx + 1}\\s+`), '');
  localStorage.setItem('sokoban:last', JSON.stringify({ set: set.name, idx }));
  stopDemo();
  renderStrip();
  updatePlayStats();
  play.dirty = true;
  play.best = null;
  $('solver-best').textContent = 'Finding the fewest moves…';
  const lv = play.lv;
  solve(level.rows).then((r) => {
    if (play.lv !== lv) return;
    play.best = r.status === 'solved' ? r : null;
    const solverOn = r.status !== 'unavailable';
    $('hint').hidden = $('show-solution').hidden = !solverOn || !play.best;
    if (r.status === 'solved') {
      $('solver-best').innerHTML = '';
      $('solver-best').append(`Fewest possible: ${r.moves} moves`, el('span', 'dim', ` (${r.pushes} pushes)`));
    } else {
      $('solver-best').textContent = {
        unavailable: 'Run make and serve.py to see the fewest moves.',
        unsolvable: 'This level has no solution.',
        limit: 'Too big for the solver.',
      }[r.status] ?? '';
    }
  });
}

const STRIP = 40;
function renderStrip() {
  const set = play.sets[play.set];
  // big sets (Boxoban has thousands): show a window around the current level plus a jump box
  const big = set.levels.length > STRIP + 10;
  const start = big ? Math.max(0, Math.min(set.levels.length - STRIP, play.idx - STRIP / 2)) : 0;
  const end = big ? start + STRIP : set.levels.length;
  const btns = set.levels.slice(start, end).map((lvl, k) => {
    const i = start + k;
    const b = el('button', localStorage.getItem(doneKey(set.name, lvl.name)) ? 'done' : '', String(i + 1));
    b.type = 'button';
    b.title = lvl.name;
    if (i === play.idx) b.setAttribute('aria-current', 'true');
    b.addEventListener('click', () => openLevel(play.set, i));
    return b;
  });
  if (big) {
    const lab = el('label', 'goto', 'Go to level');
    const inp = el('input');
    inp.type = 'number';
    inp.min = 1;
    inp.max = set.levels.length;
    inp.value = play.idx + 1;
    inp.addEventListener('change', () => openLevel(play.set, Number(inp.value) - 1));
    lab.append(inp, `of ${set.levels.length}`);
    btns.push(lab);
  }
  $('level-strip').replaceChildren(...btns);
}

const cur = () => play.frames[play.frames.length - 1];

function move(a) {
  if (isSolved(play.lv, cur().state)) return;
  const r = step(play.lv, cur().state, a);
  if (!r.moved) {
    // walking into something: turn to face it and do a little bump, but it isn't a move
    cur().state = { ...cur().state, facing: a };
    play.bump = { a, start: performance.now() };
  } else {
    play.frames.push({
      state: { ...r.state, moves: cur().state.moves + 1 },
      ev: { a, moved: true, pushed: r.pushed, boxFrom: r.boxFrom, boxTo: r.boxTo, playerFrom: cur().state.player },
    });
    play.animStart = performance.now();
    play.bump = null;
  }
  updatePlayStats();
  play.dirty = true;
  if (isSolved(play.lv, cur().state)) onSolved();
}

function onSolved() {
  const s = cur().state;
  const watching = !!play.demo;
  const set = play.sets[play.set];
  const key = doneKey(set.name, set.levels[play.idx].name);
  const prev = JSON.parse(localStorage.getItem(key) || 'null');
  if (!watching && (!prev || s.moves < prev.moves)) localStorage.setItem(key, JSON.stringify({ moves: s.moves, pushes: s.pushes }));
  renderStrip();
  setTimeout(() => {
    if (!isSolved(play.lv, cur().state)) return; // undone meanwhile
    const best = JSON.parse(localStorage.getItem(key)) ?? { moves: Infinity };
    const opt = play.best ? (s.moves === play.best.moves ? ', the fewest possible' : `, fewest possible is ${play.best.moves}`) : '';
    $('solved-text').textContent = watching ? `Shortest solution: ${s.moves} moves, ${s.pushes} pushes` : `${s.moves} moves${opt}` + (best.moves < s.moves ? ` (your best is ${best.moves})` : '');
    $('next-level').hidden = play.idx >= set.levels.length - 1;
    $('solved-banner').hidden = false;
  }, MOVE_MS + 60);
}

function undo() {
  if (play.frames.length > 1) play.frames.pop();
  play.animStart = 0;
  $('solved-banner').hidden = true;
  updatePlayStats();
  play.dirty = true;
}

function restart() {
  if (play.demo && play.demo.i > 0) stopDemo();
  play.frames.length = 1;
  play.frames[0].state = initialState(play.lv);
  $('solved-banner').hidden = true;
  updatePlayStats();
  play.dirty = true;
}

function updatePlayStats() {
  const s = cur().state;
  $('stat-moves').textContent = s.moves;
  $('stat-pushes').textContent = s.pushes;
  $('stat-boxes').textContent = `${boxesOnGoals(play.lv, s)}/${play.lv.nBoxes}`;
  updateFromHere();
}

// Ask the solver about the current position: how many moves are left at best, or is it stuck?
function updateFromHere() {
  const here = $('solver-here');
  const s = cur().state;
  if (isSolved(play.lv, s)) { here.textContent = ''; here.classList.remove('stuck'); return; }
  const want = cur();
  solve(stateToRows(play.lv, s)).then((r) => {
    if (cur() !== want || cur().state.player !== s.player) return; // moved on meanwhile
    here.classList.toggle('stuck', r.status === 'unsolvable');
    here.textContent = r.status === 'solved'
      ? (play.frames.length > 1 ? `From here: ${r.moves} more moves at best.` : '')
      : r.status === 'unsolvable' ? 'Stuck: no solution from here. Undo to get out.' : '';
  });
}

async function hint() {
  stopDemo();
  const s = cur().state;
  if (isSolved(play.lv, s)) return;
  const r = await solve(stateToRows(play.lv, s));
  if (cur().state !== s) return;
  if (r.status === 'solved' && r.actions.length) move(ACTION_OF[r.actions[0]]);
  else if (r.status === 'unsolvable') { $('solver-here').textContent = 'Stuck: no solution from here. Undo to get out.'; }
}

function stopDemo() {
  play.demo = null;
  $('show-solution').textContent = 'Show solution';
}

function showSolution() {
  if (play.demo) { stopDemo(); return; }
  if (!play.best) return;
  restart();
  play.demo = { actions: [...play.best.actions].map((c) => ACTION_OF[c]), i: 0, next: performance.now() + 250 };
  $('show-solution').textContent = 'Stop';
}

function renderPlay(now) {
  const f = cur();
  const t = (now - play.animStart) / MOVE_MS;
  let view = { state: f.state, ev: null };
  if (f.ev && t < 1) view = { state: f.state, ev: f.ev, t };
  else if (play.bump) {
    const bt = (now - play.bump.start) / (MOVE_MS * 1.4);
    if (bt < 1) view = { state: f.state, ev: { moved: false, a: play.bump.a }, t: bt };
    else play.bump = null;
  }
  play.board.render(view);
  return !!view.ev; // still animating
}

$('undo').addEventListener('click', () => { stopDemo(); undo(); });
$('restart').addEventListener('click', () => { stopDemo(); restart(); });
$('hint').addEventListener('click', hint);
$('show-solution').addEventListener('click', showSolution);
$('prev-level').addEventListener('click', () => openLevel(play.set, play.idx - 1));
$('next-level-btn').addEventListener('click', () => openLevel(play.set, play.idx + 1));
$('next-level').addEventListener('click', () => openLevel(play.set, play.idx + 1));

// swipe to move on touch screens
{
  let start = null;
  const cv = $('play-canvas');
  cv.addEventListener('pointerdown', (e) => { start = [e.clientX, e.clientY]; });
  cv.addEventListener('pointerup', (e) => {
    if (!start) return;
    const dx = e.clientX - start[0], dy = e.clientY - start[1];
    start = null;
    if (Math.max(Math.abs(dx), Math.abs(dy)) < 24) return;
    move(Math.abs(dx) > Math.abs(dy) ? (dx < 0 ? 2 : 3) : (dy < 0 ? 0 : 1));
  });
}

function download(name, text) {
  const a = el('a');
  a.href = URL.createObjectURL(new Blob([text], { type: 'application/json' }));
  a.download = name;
  a.click();
  URL.revokeObjectURL(a.href);
}

$('save-run').addEventListener('click', () => {
  const set = play.sets[play.set];
  const ep = {
    run: 'human',
    level_id: set.levels[play.idx].name,
    level: play.lv.rows,
    actions: play.frames.slice(1).map((f) => f.ev.a),
    solved: isSolved(play.lv, cur().state),
  };
  download(`sokoban-${set.name}-${play.idx + 1}.jsonl`, JSON.stringify(ep) + '\n');
});

function addSet(name, levels) {
  const bad = [];
  levels = levels.filter((l) => {
    try { parseLevel(l.rows); return true; } catch (e) { bad.push(`${l.name}: ${e.message}`); return false; }
  });
  if (!levels.length) return bad.join('\n') || 'No levels found in that text.';
  play.sets.push({ name, levels });
  renderSetSelect();
  openLevel(play.sets.length - 1, 0);
  return null;
}

$('open-levels').addEventListener('click', () => $('levels-file').click());
$('levels-file').addEventListener('change', async (e) => {
  const file = e.target.files[0];
  if (!file) return;
  const err = addSet(file.name.replace(/\.\w+$/, ''), parseLevelFile(await file.text()));
  if (err) alert(`Couldn't load ${file.name}:\n${err}`);
  e.target.value = '';
});

$('paste-level').addEventListener('click', () => {
  $('paste-error').hidden = true;
  $('paste-dialog').showModal();
  $('paste-text').focus();
});
$('paste-ok').addEventListener('click', (e) => {
  e.preventDefault();
  const text = $('paste-text').value;
  let levels = parseLevelFile(text);
  if (!levels.length && text.trim()) levels = [{ name: '1', rows: text.split('\n') }];
  const err = addSet(`pasted ${play.sets.filter((s) => s.name.startsWith('pasted')).length + 1}`, levels);
  if (err) {
    $('paste-error').textContent = err;
    $('paste-error').hidden = false;
  } else {
    $('paste-dialog').close();
  }
});

// ======================================================== watch

const watch = {
  groups: new Map(), // key -> { key, step, group, levelId, size, members: [] }
  order: [], // group keys, oldest first
  current: null,
  focus: -1, // member index shown big, or -1 for the whole group
  frame: 0,
  playing: false,
  speed: 5,
  follow: true,
  overlay: '',
  alpha: 0.75,
  cards: [],
  focusBoard: new Board($('focus-canvas')),
  levelCache: new Map(),
  es: null,
  runsLoaded: false,
  dirty: true,
  listDirty: false,
  loose: 0,
};

function setLive(state, text) {
  $('live').dataset.state = state;
  $('live-text').textContent = text;
}

async function loadRuns() {
  watch.runsLoaded = true;
  const sel = $('run-select');
  let runs = [];
  try {
    const r = await fetch('/api/runs');
    if (!r.ok) throw new Error();
    runs = await r.json();
  } catch {
    sel.replaceChildren(el('option', null, 'Server not running (start serve.py)'));
    sel.disabled = true;
    return;
  }
  const prev = sel.value;
  const opts = runs.map((r) => {
    const o = el('option', null, r.name);
    o.value = r.name;
    return o;
  });
  if (!opts.length) opts.push(el('option', null, 'No runs in runs/ yet'));
  sel.replaceChildren(el('option', null, 'Choose a run'), ...opts);
  sel.firstChild.value = '';
  sel.firstChild.disabled = true;
  sel.disabled = false;
  if (prev && runs.some((r) => r.name === prev)) sel.value = prev;
  else if (runs.length && !watch.es) {
    sel.value = runs[0].name;
    connectRun(runs[0].name);
  } else sel.value = '';
}
$('run-select').addEventListener('pointerdown', () => loadRuns());
$('run-select').addEventListener('change', (e) => e.target.value && connectRun(e.target.value));

function resetWatch() {
  watch.es?.close();
  watch.es = null;
  watch.groups.clear();
  watch.order = [];
  watch.current = null;
  watch.focus = -1;
  watch.loose = 0;
  renderGroupList();
  showGroup();
}

async function connectRun(name) {
  resetWatch();
  setLive('off', `Loading ${name}`);
  let data;
  try {
    const r = await fetch(`/api/runs/${encodeURIComponent(name)}/episodes`);
    data = await r.json();
    if (!r.ok) throw new Error(data.error);
  } catch (err) {
    setLive('off', `Couldn't load ${name}`);
    return;
  }
  for (const ep of data.episodes) ingest(ep, false);
  if (watch.order.length) selectGroup(watch.order[watch.order.length - 1], false);
  renderGroupList();
  const es = new EventSource(`/api/runs/${encodeURIComponent(name)}/stream?from=${data.offset}`);
  watch.es = es;
  es.onopen = () => setLive('on', `Live: ${name}`);
  es.onerror = () => setLive('off', `Reconnecting to ${name}`);
  es.onmessage = (e) => {
    try { ingest(JSON.parse(e.data), true); } catch (err) { console.warn('bad episode line', err); }
  };
}

$('open-episodes').addEventListener('click', () => $('episodes-file').click());
$('episodes-file').addEventListener('change', async (e) => {
  const file = e.target.files[0];
  if (!file) return;
  resetWatch();
  $('run-select').value = '';
  const text = (await file.text()).trim();
  let eps = [];
  try {
    eps = text.startsWith('[') ? JSON.parse(text) : text.split('\n').filter(Boolean).map((l) => JSON.parse(l));
  } catch (err) {
    alert(`${file.name} isn't valid JSON lines: ${err.message}`);
    return;
  }
  for (const ep of eps) ingest(ep, false);
  setLive('file', file.name);
  if (watch.order.length) selectGroup(watch.order[watch.order.length - 1], false);
  renderGroupList();
  e.target.value = '';
});

function prepare(ep) {
  const key = ep.level.join('\n');
  if (!watch.levelCache.has(key)) watch.levelCache.set(key, parseLevel(ep.level));
  ep._lv = watch.levelCache.get(key);
  ep._frames = simulate(ep._lv, ep.actions || []);
  ep._ov = {};
  for (const [name, frames] of Object.entries(ep.overlays || {})) {
    const arr = frames.map((fr) => Float32Array.from(Array.isArray(fr[0]) ? fr.flat() : fr));
    let max = 0, min = 0;
    for (const a of arr) for (const v of a) { if (v > max) max = v; if (v < min) min = v; }
    ep._ov[name] = { frames: arr, scale: Math.max(max, -min) || 1, diverging: min < -1e-6 };
  }
  ep._solved = ep.solved ?? isSolved(ep._lv, ep._frames[ep._frames.length - 1].state);
}

function ingest(ep, live) {
  if (!Array.isArray(ep.level)) return;
  try { prepare(ep); } catch (err) { console.warn('skipping episode:', err.message); return; }
  const key = ep.group != null ? `${ep.run ?? ''}|${ep.step ?? ''}|${ep.group}` : `loose${watch.loose++}`;
  let g = watch.groups.get(key);
  if (!g) {
    g = { key, step: ep.step, group: ep.group, levelId: ep.level_id, size: ep.group_size ?? 1, members: [] };
    watch.groups.set(key, g);
    watch.order.push(key);
  }
  g.members.push(ep);
  g.members.sort((a, b) => (a.member ?? 0) - (b.member ?? 0));
  watch.listDirty = true;
  if (!live) return;
  const complete = g.members.length >= g.size;
  const newest = watch.order[watch.order.length - 1] === key;
  if (watch.follow && complete && newest) {
    // don't cut off a replay that's still running; jump once it ends
    // don't yank the view away while a replay runs or the user is inspecting one (scrubbing, stepping, paused)
    if (watch.hold || (watch.playing && watch.current !== key)) watch.pending = key;
    else selectGroup(key, true);
  } else if (watch.current === key) showGroup();
}

function selectGroup(key, autoplay) {
  watch.pending = null;
  watch.hold = false;
  watch.current = key;
  watch.focus = -1;
  watch.frame = 0;
  watch.playing = !!autoplay;
  showGroup();
  watch.listDirty = true;
}

const group = () => watch.groups.get(watch.current);

function showGroup() {
  const g = group();
  $('watch-empty').hidden = !!g;
  $('group-grid').hidden = !g || watch.focus >= 0;
  $('focus').hidden = !g || watch.focus < 0;
  $('detail').hidden = !g || watch.focus < 0;
  if (!g) {
    $('overlay-block').hidden = true;
    watch.cards = [];
    $('group-grid').replaceChildren();
    return;
  }
  // overlay choices: union over the group
  const names = [...new Set(g.members.flatMap((m) => Object.keys(m._ov)))];
  $('overlay-block').hidden = !names.length;
  const sel = $('overlay-select');
  sel.replaceChildren(el('option', null, 'None'), ...names.map((n) => el('option', null, n)));
  sel.firstChild.value = '';
  if (!names.includes(watch.overlay)) watch.overlay = '';
  sel.value = watch.overlay;
  renderLegend();

  if (watch.focus >= 0) {
    watch.cards = [];
    const ep = g.members[watch.focus];
    watch.focusBoard.setLevel(ep._lv);
    $('detail-title').textContent = `Rollout ${ep.member ?? watch.focus}`;
  } else {
    watch.cards = g.members.map((ep, i) => {
      const card = el('button', 'card');
      card.type = 'button';
      card.setAttribute('aria-label', `Rollout ${ep.member ?? i}, ${ep._solved ? 'solved' : 'not solved'}. Open it.`);
      const cv = el('canvas');
      const head = el('div', 'card-head');
      head.append(el('span', 'who', `#${ep.member ?? i}`), el('span', null, `reward ${fmt(ep.reward)}`));
      const adv = el('span', 'adv ' + (ep.advantage > 0 ? 'pos' : ep.advantage < 0 ? 'neg' : ''), ep.advantage != null ? `adv ${signed(ep.advantage)}` : '');
      head.append(adv);
      const stamp = el('span', 'stamp-small ' + (ep._solved ? 'solved' : 'failed'), ep._solved ? 'Solved' : 'Failed');
      stamp.hidden = true;
      card.append(cv, head, stamp);
      card.addEventListener('click', () => setFocus(i));
      return { card, cv, stamp, ep, board: new Board(cv) };
    });
    $('group-grid').replaceChildren(...watch.cards.map((c) => c.card));
    requestAnimationFrame(() => {
      for (const c of watch.cards) { c.board.setLevel(c.ep._lv); cardObserver.observe(c.cv); }
      watch.dirty = true;
    });
  }
  const max = maxFrame();
  $('scrub').max = max;
  if (watch.frame > max) watch.frame = max;
  watch.dirty = true;
}

function setFocus(i) {
  watch.focus = i;
  showGroup();
  requestAnimationFrame(() => { watch.focusBoard.resize(); watch.dirty = true; });
}
$('back-to-group').addEventListener('click', () => setFocus(-1));

function maxFrame() {
  const g = group();
  if (!g) return 0;
  if (watch.focus >= 0) return g.members[watch.focus]._frames.length - 1;
  return Math.max(...g.members.map((m) => m._frames.length - 1));
}

function viewAt(ep, f) {
  const frames = ep._frames;
  const L = frames.length;
  const k = Math.floor(f), t = f - k;
  const view = t > 0 && k + 1 < L
    ? { state: frames[k + 1].state, ev: frames[k + 1].ev, t }
    : { state: frames[Math.min(k, L - 1)].state, ev: null };
  view.finished = k >= L - 1;
  view.k = Math.min(k, L - 1);
  const ov = watch.overlay && ep._ov[watch.overlay];
  if (ov && ov.frames.length) {
    view.overlay = { data: ov.frames[Math.min(view.k, ov.frames.length - 1)], scale: ov.scale, diverging: ov.diverging };
    view.overlayAlpha = watch.alpha;
  }
  return view;
}

function renderWatch() {
  const g = group();
  if (!g) return;
  if (watch.focus >= 0) {
    const ep = g.members[watch.focus];
    const v = viewAt(ep, watch.frame);
    watch.focusBoard.render(v);
    renderDetail(ep, v);
  } else {
    for (const c of watch.cards) {
      const v = viewAt(c.ep, watch.frame);
      v.dim = v.finished && !c.ep._solved;
      c.board.render(v);
      c.stamp.hidden = !v.finished;
    }
  }
  const max = maxFrame();
  $('scrub').value = Math.floor(watch.frame);
  $('step-label').textContent = `${Math.floor(watch.frame)} / ${max}`;
  $('play-pause').textContent = watch.playing ? 'Pause' : 'Play';
  $('play-pause').setAttribute('aria-label', watch.playing ? 'Pause' : 'Play');
}

let lastDetail = '';
function renderDetail(ep, v) {
  const steps = ep._frames.length - 1;
  const stats = [
    [fmt(ep.reward), 'reward'],
    [signed(ep.advantage), 'advantage'],
    [ep.max_steps ? `${steps}/${ep.max_steps}` : String(steps), ep._solved ? 'steps, solved' : 'steps, not solved'],
  ];
  if (ep._best === undefined) {
    ep._best = null;
    solve(ep.level).then((r) => { ep._best = r; watch.dirty = true; });
  }
  if (ep._best?.status === 'solved') stats.push([String(ep._best.moves), 'fewest possible']);
  const sig = JSON.stringify(stats);
  if (sig !== lastDetail) {
    lastDetail = sig;
    $('detail-stats').replaceChildren(...stats.map(([big, cap]) => {
      const d = el('div');
      d.append(el('span', 'big', big), el('span', 'cap', cap));
      return d;
    }));
  }
  const k = v.k;
  // solver from the frame shown: when did this rollout become unwinnable?
  const here = $('detail-here');
  const key = `${watch.current}|${ep.member}|${k}`;
  if (here.dataset.key !== key) {
    here.dataset.key = key;
    const st = ep._frames[k].state;
    if (isSolved(ep._lv, st)) { here.textContent = ''; here.classList.remove('stuck'); }
    else solve(stateToRows(ep._lv, st)).then((r) => {
      if (here.dataset.key !== key) return;
      here.classList.toggle('stuck', r.status === 'unsolvable');
      here.textContent = r.status === 'solved' ? `From this step: ${r.moves} more moves at best.`
        : r.status === 'unsolvable' ? 'Stuck: no solution from this step on.' : '';
    });
  }
  const probs = ep.probs && k < ep.probs.length ? ep.probs[k] : null;
  const taken = ep.actions && k < ep._frames.length - 1 ? ep.actions[k] : null;
  for (const pad of document.querySelectorAll('.pad')) {
    const a = Number(pad.dataset.a);
    const p = probs ? probs[a] : 0;
    pad.querySelector('.fill').style.height = `${Math.round(p * 100)}%`;
    pad.querySelector('.pct').textContent = probs ? `${Math.round(p * 100)}%` : '';
    pad.classList.toggle('taken', taken === a);
  }
  $('dpad-hint').textContent = !ep.probs
    ? 'This episode has no policy probabilities. The outlined arrow is the move it took.'
    : v.finished ? 'Episode over.' : 'Policy probabilities at this step. The outlined arrow is the move it took.';
}

function renderLegend() {
  const lg = $('legend');
  const g = group();
  const ep = g && (watch.focus >= 0 ? g.members[watch.focus] : g.members[0]);
  const ov = ep && watch.overlay && ep._ov[watch.overlay];
  if (!ov) { lg.replaceChildren(); return; }
  const bar = el('span', 'bar');
  const scale = watch.focus >= 0 ? fmt(ov.scale) : 'max';
  if (ov.diverging) {
    bar.style.background = 'linear-gradient(90deg, rgb(78,168,222), rgba(78,168,222,0) 45%, rgba(242,165,65,0) 55%, rgb(242,165,65))';
    lg.replaceChildren(el('span', null, watch.focus >= 0 ? `−${scale}` : '−max'), bar, el('span', null, watch.focus >= 0 ? `+${scale}` : '+max'));
  } else {
    bar.style.background = 'linear-gradient(90deg, rgba(40,11,84,0.15), rgb(140,41,129), rgb(222,73,104), rgb(254,196,120))';
    lg.replaceChildren(el('span', null, '0'), bar, el('span', null, scale));
  }
  lg.title = watch.focus >= 0 ? '' : 'Each rollout is scaled to its own maximum';
}

$('overlay-select').addEventListener('change', (e) => { watch.overlay = e.target.value; renderLegend(); watch.dirty = true; });
$('overlay-alpha').addEventListener('input', (e) => { watch.alpha = Number(e.target.value); watch.dirty = true; });
$('follow').addEventListener('change', (e) => { watch.follow = e.target.checked; });
$('speed').addEventListener('change', (e) => { watch.speed = Number(e.target.value); });
$('scrub').addEventListener('input', (e) => { watch.frame = Number(e.target.value); watch.playing = false; watch.hold = true; watch.dirty = true; });

function togglePlay() {
  if (!group()) return;
  if (!watch.playing && watch.frame >= maxFrame()) watch.frame = 0;
  watch.playing = !watch.playing;
  watch.hold = !watch.playing; // paused by hand: stay here; playing again: follow resumes when it ends
  watch.dirty = true;
}
$('play-pause').addEventListener('click', togglePlay);

function stepFrame(d) {
  watch.playing = false;
  watch.hold = true;
  watch.frame = Math.max(0, Math.min(maxFrame(), Math.round(watch.frame) + d));
  watch.dirty = true;
}

function stepGroup(d) {
  const i = watch.order.indexOf(watch.current) + d;
  if (i >= 0 && i < watch.order.length) selectGroup(watch.order[i], true);
}

const MAX_LIST = 400;
function renderGroupList() {
  watch.listDirty = false;
  const keys = watch.order.slice(-MAX_LIST).reverse();
  $('group-count').textContent = watch.order.length ? `(${watch.order.length})` : '';
  $('groups').replaceChildren(...keys.map((key) => {
    const g = watch.groups.get(key);
    const solved = g.members.filter((m) => m._solved).length;
    const b = el('button');
    b.type = 'button';
    if (key === watch.current) b.setAttribute('aria-current', 'true');
    b.append(
      el('span', 'g-step', g.step != null ? `Step ${g.step}` : `Episode ${watch.order.indexOf(key) + 1}`),
      el('span', 'g-rate', `${solved} of ${g.members.length} solved`),
      el('span', 'g-level', g.levelId != null ? `Level ${g.levelId}` : ''),
    );
    const sq = el('span', 'g-squares');
    sq.append(...g.members.map((m) => el('i', m._solved ? 's' : '')));
    b.append(sq);
    b.addEventListener('click', () => selectGroup(key, true));
    const li = el('li');
    li.append(b);
    return li;
  }));
}

// ======================================================== keyboard

document.addEventListener('keydown', (e) => {
  if (e.metaKey || e.ctrlKey || e.altKey) return;
  if ($('paste-dialog').open) return;
  const tag = e.target.tagName;
  if (tag === 'INPUT' && e.target.type !== 'range' && e.target.type !== 'checkbox') return;
  if (e.target.type === 'range' && e.key.startsWith('Arrow')) return; // the slider moves itself
  if (tag === 'TEXTAREA' || tag === 'SELECT') return;
  const k = e.key;
  if (mode === 'play') {
    if (play.demo && k !== 'Shift') stopDemo();
    if (k === 'h' || k === 'H') { hint(); return; }
    const dir = { ArrowUp: 0, w: 0, W: 0, ArrowDown: 1, s: 1, S: 1, ArrowLeft: 2, a: 2, A: 2, ArrowRight: 3, d: 3, D: 3 }[k];
    if (dir != null) { e.preventDefault(); move(dir); }
    else if (k === 'z' || k === 'Z' || k === 'Backspace') { e.preventDefault(); undo(); }
    else if (k === 'r' || k === 'R') restart();
    else if (k === '[') openLevel(play.set, play.idx - 1);
    else if (k === ']') openLevel(play.set, play.idx + 1);
    else if (k === 'Enter' && !$('solved-banner').hidden && !$('next-level').hidden) { e.preventDefault(); openLevel(play.set, play.idx + 1); }
  } else {
    if (k === ' ') { e.preventDefault(); togglePlay(); }
    else if (k === 'ArrowLeft') { e.preventDefault(); stepFrame(-1); }
    else if (k === 'ArrowRight') { e.preventDefault(); stepFrame(1); }
    else if (k === 'Escape' && watch.focus >= 0) setFocus(-1);
    else if (k === '[') stepGroup(-1);
    else if (k === ']') stepGroup(1);
    else if (/^[1-9]$/.test(k) && group() && Number(k) - 1 < group().members.length) setFocus(Number(k) - 1);
  }
});

// ======================================================== sizing + main loop

const cardObserver = new ResizeObserver((entries) => {
  for (const en of entries) {
    const c = watch.cards.find((x) => x.cv === en.target);
    if (c) c.board.resize();
  }
  watch.dirty = true;
});
new ResizeObserver(() => { play.board.resize(); play.dirty = true; }).observe($('play-canvas'));
new ResizeObserver(() => { watch.focusBoard.resize(); watch.dirty = true; }).observe($('focus-canvas'));

let last = performance.now();
function tick(now) {
  const dt = Math.min(0.1, (now - last) / 1000);
  last = now;
  if (mode === 'play') {
    const d = play.demo;
    if (d && now >= d.next) {
      if (d.i < d.actions.length) { move(d.actions[d.i++]); d.next = now + MOVE_MS + 60; }
      else stopDemo();
    }
    if (play.lv && (play.dirty || play.animating)) {
      play.dirty = false;
      play.animating = play.lv && renderPlay(now);
    }
  } else {
    if (watch.listDirty) renderGroupList();
    if (watch.playing) {
      const max = maxFrame();
      watch.frame = Math.min(max, watch.frame + dt * watch.speed);
      if (watch.frame >= max) { watch.playing = false; watch.endedAt = now; }
      watch.dirty = true;
    }
    // follow mode: after a replay ends, hold the final frame for a moment, then show the newest group
    if (watch.pending && watch.follow && !watch.hold && !watch.playing && now - (watch.endedAt ?? 0) > 1200) selectGroup(watch.pending, true);
    if (watch.dirty) {
      watch.dirty = false;
      renderWatch();
    }
  }
  requestAnimationFrame(tick);
}

setMode(localStorage.getItem('sokoban:mode') === 'watch' ? 'watch' : 'play');
await loadLevelSets();
requestAnimationFrame(tick);
