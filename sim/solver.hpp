// Move-optimal Sokoban solver: A* over push states.
//
// A state is (box set, player cell right after the last push). An edge is one
// push, and it costs the shortest walk to the pushing position plus 1, so the
// path cost is exactly the number of moves. Ties are broken by fewest pushes
// (cost = moves * 1024 + pushes). The heuristic is the sum over boxes of the
// fewest pushes to the nearest goal, ignoring other boxes. It is admissible and
// consistent, so the first solved state popped is optimal.
//
// Pruning: boxes are never pushed onto "dead" cells (cells from which no goal
// is reachable by pushing, e.g. non-goal corners). That never removes a solution.
#pragma once

#include <algorithm>
#include <chrono>
#include <cstring>
#include <queue>
#include <unordered_map>
#include <vector>

#include "sokoban.hpp"

namespace soko {

constexpr int MAX_CELLS = 256;

struct Bits {
  uint64_t w[4] = {0, 0, 0, 0};
  bool test(int i) const { return (w[i >> 6] >> (i & 63)) & 1; }
  void set(int i) { w[i >> 6] |= 1ull << (i & 63); }
  void clear(int i) { w[i >> 6] &= ~(1ull << (i & 63)); }
  bool operator==(const Bits& o) const { return !std::memcmp(w, o.w, sizeof w); }
};

struct SolveResult {
  enum Status { SOLVED = 0, UNSOLVABLE = 1, LIMIT = 2, TOO_BIG = 3 } status = UNSOLVABLE;
  std::vector<uint8_t> actions;  // 0 up, 1 down, 2 left, 3 right
  int moves = -1, pushes = -1;
  long long states = 0;  // states stored
  double ms = 0;
};

namespace detail {

struct Key {
  Bits boxes;
  int player;
  bool operator==(const Key& o) const { return player == o.player && boxes == o.boxes; }
};
struct KeyHash {
  size_t operator()(const Key& k) const {
    uint64_t h = 0x9E3779B97F4A7C15ull ^ (uint64_t)k.player;
    for (uint64_t x : k.boxes.w) {
      h ^= x + 0x9E3779B97F4A7C15ull + (h << 6) + (h >> 2);
      h *= 0xff51afd7ed558ccdull;
    }
    return h ^ (h >> 33);
  }
};
struct Node {
  Bits boxes;
  int16_t player;
  int32_t parent;  // index into nodes, -1 for the start
  int16_t stand;   // where the player stood to make the push into this node
  int8_t dir;      // direction of that push
  int64_t g;       // moves * 1024 + pushes
};

inline int nb(int i, int a, int h, int w) {
  const int r = i / w + DR[a], c = i % w + DC[a];
  return (r < 0 || r >= h || c < 0 || c >= w) ? -1 : r * w + c;
}

// BFS for the player; dist[-1 = unreachable]. Optionally records the move into each cell.
inline void walk(const std::vector<uint8_t>& wall, const Bits& boxes, int start, int h, int w, std::vector<int16_t>& dist,
                 std::vector<int8_t>* via = nullptr) {
  dist.assign(h * w, -1);
  if (via) via->assign(h * w, -1);
  static thread_local std::vector<int16_t> q;
  q.resize(h * w);
  int qh = 0, qt = 0;
  dist[start] = 0;
  q[qt++] = start;
  while (qh < qt) {
    const int x = q[qh++];
    for (int a = 0; a < 4; a++) {
      const int y = nb(x, a, h, w);
      if (y < 0 || wall[y] || boxes.test(y) || dist[y] >= 0) continue;
      dist[y] = dist[x] + 1;
      if (via) (*via)[y] = (int8_t)a;
      q[qt++] = y;
    }
  }
}

}  // namespace detail

inline SolveResult solve(const Level& lv, long long max_states = 2'000'000) {
  using namespace detail;
  const auto t0 = std::chrono::steady_clock::now();
  SolveResult res;
  const int h = lv.h, w = lv.w, n = h * w;
  auto finish = [&](SolveResult::Status s) {
    res.status = s;
    res.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return res;
  };
  if (n > MAX_CELLS) return finish(SolveResult::TOO_BIG);

  std::vector<uint8_t> wall(n), goal(n);
  Bits boxes0, goals;
  for (int i = 0; i < n; i++) {
    wall[i] = lv.cells[i] & WALL;
    goal[i] = (lv.cells[i] & GOAL) != 0;
    if (lv.cells[i] & BOX) boxes0.set(i);
    if (goal[i]) goals.set(i);
  }

  // push distance from every cell to the nearest goal, by reverse BFS from all goals
  constexpr int INF = 1 << 20;
  std::vector<int> pushdist(n, INF);
  {
    std::vector<int> q;
    for (int i = 0; i < n; i++)
      if (goal[i]) pushdist[i] = 0, q.push_back(i);
    for (size_t qi = 0; qi < q.size(); qi++) {
      const int x = q[qi];
      for (int a = 0; a < 4; a++) {
        // a box reaches x by a push in direction a from y = x - d; the player stands at y - d
        const int y = nb(x, a ^ 1, h, w);
        if (y < 0 || wall[y] || pushdist[y] != INF) continue;
        const int z = nb(y, a ^ 1, h, w);
        if (z < 0 || wall[z]) continue;
        pushdist[y] = pushdist[x] + 1;
        q.push_back(y);
      }
    }
  }
  auto heuristic = [&](const Bits& b) -> int64_t {
    int64_t s = 0;
    for (int k = 0; k < 4; k++)
      for (uint64_t x = b.w[k]; x; x &= x - 1) {
        const int i = k * 64 + __builtin_ctzll(x);
        if (pushdist[i] >= INF) return -1;
        s += pushdist[i];
      }
    return s * 1025;  // each push is >= 1 move and exactly 1 push
  };

  std::vector<Node> nodes;
  std::unordered_map<Key, int, KeyHash> seen;
  using QE = std::pair<int64_t, int>;  // (f, node); ties by insertion order is fine
  std::priority_queue<QE, std::vector<QE>, std::greater<QE>> open;

  const int64_t h0 = heuristic(boxes0);
  if (boxes0 == goals) {
    res.moves = res.pushes = 0;
    return finish(SolveResult::SOLVED);
  }
  if (h0 < 0) return finish(SolveResult::UNSOLVABLE);
  nodes.push_back({boxes0, (int16_t)lv.player, -1, -1, -1, 0});
  seen[{boxes0, lv.player}] = 0;
  open.push({h0, 0});

  std::vector<int16_t> dist;
  int found = -1;
  while (!open.empty()) {
    const auto [f, id] = open.top();
    open.pop();
    const Node cur = nodes[id];
    if (f - heuristic(cur.boxes) > cur.g) continue;  // stale queue entry
    if (cur.boxes == goals) {
      found = id;
      break;
    }
    walk(wall, cur.boxes, cur.player, h, w, dist);
    for (int k = 0; k < 4; k++)
      for (uint64_t x = cur.boxes.w[k]; x; x &= x - 1) {
        const int b = k * 64 + __builtin_ctzll(x);
        for (int a = 0; a < 4; a++) {
          const int stand = nb(b, a ^ 1, h, w), dest = nb(b, a, h, w);
          if (stand < 0 || dist[stand] < 0 || dest < 0 || wall[dest] || cur.boxes.test(dest) || pushdist[dest] >= INF)
            continue;
          Bits nbx = cur.boxes;
          nbx.clear(b);
          nbx.set(dest);
          const int64_t g = cur.g + (int64_t)(dist[stand] + 1) * 1024 + 1;
          const Key key{nbx, b};
          auto it = seen.find(key);
          if (it != seen.end()) {
            Node& old = nodes[it->second];
            if (old.g <= g) continue;
            old = {nbx, (int16_t)b, id, (int16_t)stand, (int8_t)a, g};
            open.push({g + heuristic(nbx), it->second});
            continue;
          }
          if ((long long)nodes.size() >= max_states) {
            res.states = (long long)nodes.size();
            return finish(SolveResult::LIMIT);
          }
          const int nid = (int)nodes.size();
          nodes.push_back({nbx, (int16_t)b, id, (int16_t)stand, (int8_t)a, g});
          seen.emplace(key, nid);
          open.push({g + heuristic(nbx), nid});
        }
      }
  }
  res.states = (long long)nodes.size();
  if (found < 0) return finish(SolveResult::UNSOLVABLE);

  // rebuild the move list: for each push, walk to the stand cell, then push
  std::vector<int> chain;
  for (int id = found; id > 0; id = nodes[id].parent) chain.push_back(id);
  std::reverse(chain.begin(), chain.end());
  std::vector<int8_t> via;
  for (int id : chain) {
    const Node& nd = nodes[id];
    const Node& par = nodes[nd.parent];
    walk(wall, par.boxes, par.player, h, w, dist, &via);
    std::vector<uint8_t> seg;
    for (int c = nd.stand; c != par.player; c = nb(c, via[c] ^ 1, h, w)) seg.push_back((uint8_t)via[c]);
    res.actions.insert(res.actions.end(), seg.rbegin(), seg.rend());
    res.actions.push_back((uint8_t)nd.dir);
  }
  res.moves = (int)res.actions.size();
  res.pushes = (int)chain.size();
  return finish(SolveResult::SOLVED);
}

}  // namespace soko
