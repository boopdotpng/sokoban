// node tests/check_viewer_engine.mjs: replays tests/vectors.jsonl through viewer/js/engine.js
import { readFileSync } from 'node:fs';
import { parseLevel, initialState, step, isSolved } from '../viewer/js/engine.js';

const lines = readFileSync(new URL('./vectors.jsonl', import.meta.url), 'utf8').trim().split('\n');
let bad = 0;
for (const [n, line] of lines.entries()) {
  const v = JSON.parse(line);
  const lv = parseLevel(v.level);
  let s = initialState(lv), solvedAt = null;
  v.actions.forEach((a, t) => {
    const r = step(lv, s, a);
    s = r.state;
    if (s.player !== v.players[t] || Number(r.pushed) !== v.pushed[t]) { if (!bad++) console.log(`case ${n} step ${t} differs`); }
    if (solvedAt === null && isSolved(lv, s)) solvedAt = t + 1;
  });
  if (solvedAt !== v.solved_at) { bad++; console.log(`case ${n}: solved_at ${solvedAt} vs ${v.solved_at}`); }
}
console.log(bad ? `${bad} mismatches` : `all ${lines.length} cases match`);
process.exit(bad ? 1 : 0);
