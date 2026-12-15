// Client for the server's /api/solve (C++ fewest-moves solver), cached per level text.
const cache = new Map();

// Resolves to { status: 'solved', moves, pushes, actions: 'udlr...', ms }
// or { status: 'unsolvable' | 'limit' | 'unavailable' | 'invalid' }.
export function solve(rows) {
  const key = rows.join('\n');
  if (!cache.has(key)) {
    const p = fetch('/api/solve', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ level: rows }),
    })
      .then((r) => (r.ok ? r.json() : { status: 'unavailable' }))
      .catch(() => ({ status: 'unavailable' }));
    cache.set(key, p);
    if (cache.size > 5000) cache.delete(cache.keys().next().value);
  }
  return cache.get(key);
}

export const ACTION_OF = { u: 0, d: 1, l: 2, r: 3 };
