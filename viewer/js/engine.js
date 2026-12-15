// Sokoban rules. Must match soko/rules.py and docs/SPEC.md exactly.
// Cells are indexed i = r * w + c. Actions: 0 up, 1 down, 2 left, 3 right.

export const DIRS = [[-1, 0], [1, 0], [0, -1], [0, 1]];
export const ACTION_NAMES = ['Up', 'Down', 'Left', 'Right'];

export function parseLevel(rows) {
  rows = rows.filter((r) => r.trim().length);
  const h = rows.length;
  const w = Math.max(...rows.map((r) => r.length));
  const walls = new Uint8Array(h * w);
  const goals = new Uint8Array(h * w);
  const boxes = new Uint8Array(h * w);
  const players = [];
  let nBoxes = 0, nGoals = 0;
  for (let r = 0; r < h; r++) {
    for (let c = 0; c < w; c++) {
      const ch = rows[r][c] ?? ' ';
      const i = r * w + c;
      if (ch === '#') walls[i] = 1;
      else if (ch === '.') goals[i] = 1;
      else if (ch === '$') boxes[i] = 1;
      else if (ch === '*') { boxes[i] = 1; goals[i] = 1; }
      else if (ch === '@') players.push(i);
      else if (ch === '+') { players.push(i); goals[i] = 1; }
      else if (!' -_'.includes(ch)) throw new Error(`Unknown character "${ch}" at row ${r + 1}, column ${c + 1}`);
    }
  }
  for (let i = 0; i < h * w; i++) { nBoxes += boxes[i]; nGoals += goals[i]; }
  if (players.length !== 1) throw new Error(`A level needs exactly one player (@ or +); this one has ${players.length}.`);
  if (nBoxes !== nGoals || !nBoxes) throw new Error(`A level needs as many goals as boxes; this one has ${nBoxes} boxes and ${nGoals} goals.`);

  // Cells the player can ever stand on, found by flood fill through everything but walls.
  const inside = new Uint8Array(h * w);
  const stack = [players[0]];
  inside[players[0]] = 1;
  while (stack.length) {
    const x = stack.pop();
    for (let a = 0; a < 4; a++) {
      const y = neighbor({ h, w }, x, a);
      if (y < 0 || walls[y] || inside[y]) continue;
      inside[y] = 1;
      stack.push(y);
    }
  }
  // Walls worth drawing: any wall touching (incl. diagonally) an inside cell.
  const shownWall = new Uint8Array(h * w);
  for (let i = 0; i < h * w; i++) {
    if (!walls[i]) continue;
    const r = Math.floor(i / w), c = i % w;
    for (let dr = -1; dr <= 1; dr++) for (let dc = -1; dc <= 1; dc++) {
      const rr = r + dr, cc = c + dc;
      if (rr >= 0 && rr < h && cc >= 0 && cc < w && inside[rr * w + cc]) shownWall[i] = 1;
    }
  }
  return { h, w, rows, walls, goals, inside, shownWall, nBoxes, start: { player: players[0], boxes } };
}

export function neighbor(lv, i, a) {
  const r = Math.floor(i / lv.w) + DIRS[a][0];
  const c = (i % lv.w) + DIRS[a][1];
  return r >= 0 && r < lv.h && c >= 0 && c < lv.w ? r * lv.w + c : -1;
}

export function initialState(lv) {
  return { player: lv.start.player, boxes: lv.start.boxes.slice(), facing: 1, moves: 0, pushes: 0 };
}

// Returns { state, moved, pushed, boxFrom, boxTo }. Walking into a wall or an
// unpushable box is a no-op that still counts as a step for agents.
export function step(lv, s, a) {
  const t = neighbor(lv, s.player, a);
  const out = { state: { ...s, facing: a, moves: s.moves + 1 }, moved: false, pushed: false, boxFrom: -1, boxTo: -1 };
  if (t < 0 || lv.walls[t]) return out;
  if (s.boxes[t]) {
    const b = neighbor(lv, t, a);
    if (b < 0 || lv.walls[b] || s.boxes[b]) return out;
    const boxes = s.boxes.slice();
    boxes[t] = 0;
    boxes[b] = 1;
    out.state.boxes = boxes;
    out.state.pushes = s.pushes + 1;
    out.pushed = true;
    out.boxFrom = t;
    out.boxTo = b;
  }
  out.state.player = t;
  out.moved = true;
  return out;
}

export function boxesOnGoals(lv, s) {
  let n = 0;
  for (let i = 0; i < s.boxes.length; i++) n += s.boxes[i] & lv.goals[i];
  return n;
}

export const isSolved = (lv, s) => boxesOnGoals(lv, s) === lv.nBoxes;

// Replay a list of actions into frames: frames[0] is the start, frames[t+1]
// the state after action t. Like the env, play stops once the level is solved.
export function simulate(lv, actions) {
  const frames = [{ state: initialState(lv), ev: null }];
  for (const a of actions) {
    const prev = frames[frames.length - 1].state;
    if (isSolved(lv, prev)) break;
    const r = step(lv, prev, a);
    frames.push({ state: r.state, ev: { a, moved: r.moved, pushed: r.pushed, boxFrom: r.boxFrom, boxTo: r.boxTo, playerFrom: prev.player } });
  }
  return frames;
}

// Level files: Boxoban / XSB style. "; name" lines and blank lines separate levels.
export function parseLevelFile(text) {
  const out = [];
  let name = null, cur = [];
  const flush = () => {
    if (cur.length) out.push({ name: name ?? String(out.length + 1), rows: cur });
    cur = [];
    name = null;
  };
  for (const raw of text.split(/\r?\n/)) {
    const line = raw.replace(/\s+$/, '');
    if (line.startsWith(';')) { flush(); name = line.slice(1).trim(); }
    else if (!line.trim()) flush();
    else if (/^[\s#@+$*.\-_]+$/.test(line)) cur.push(line);
    else { flush(); name = line.trim(); } // a title line in some XSB files
  }
  flush();
  return out;
}

// A state written back out as level rows (for the solver).
export function stateToRows(lv, s) {
  const rows = [];
  for (let r = 0; r < lv.h; r++) {
    let row = '';
    for (let c = 0; c < lv.w; c++) {
      const i = r * lv.w + c, g = lv.goals[i];
      row += lv.walls[i] ? '#' : i === s.player ? (g ? '+' : '@') : s.boxes[i] ? (g ? '*' : '$') : g ? '.' : ' ';
    }
    rows.push(row.replace(/\s+$/, ''));
  }
  return rows;
}
