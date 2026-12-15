// Sokoban core: rules on a flat grid of cell flags. Header-only.
// Must match SPEC.md exactly; checked by test_vectors.cpp.
#pragma once

#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace soko {

// A cell is a set of flags. This is also the observation format.
enum : uint8_t { WALL = 1, GOAL = 2, BOX = 4, PLAYER = 8 };

// 0 up, 1 down, 2 left, 3 right
constexpr int DR[4] = {-1, 1, 0, 0};
constexpr int DC[4] = {0, 0, -1, 1};

struct Level {
  std::string name;
  int h = 0, w = 0;            // grid size (after padding)
  int src_h = 0, src_w = 0;    // size as written in the level file
  std::vector<uint8_t> cells;  // h * w flags
  int player = -1;
  int n_boxes = 0;
  int n_on_goal = 0;
};

// Cell one step from i in direction a, or -1 off the grid.
inline int nb_cell(int i, int a, int h, int w) {
  const int r = i / w + DR[a], c = i % w + DC[a];
  return (r < 0 || r >= h || c < 0 || c >= w) ? -1 : r * w + c;
}

struct StepResult {
  bool moved;
  bool pushed;
};

// One move on grid g (h x w). Updates player and on_goal in place.
// Off-grid counts as wall. A blocked move changes nothing.
inline StepResult step(uint8_t* g, int h, int w, int& player, int& on_goal, int a) {
  const int r = player / w + DR[a], c = player % w + DC[a];
  if (r < 0 || r >= h || c < 0 || c >= w) return {false, false};
  const int t = r * w + c;
  const uint8_t ct = g[t];
  if (ct & WALL) return {false, false};
  bool pushed = false;
  if (ct & BOX) {
    const int r2 = r + DR[a], c2 = c + DC[a];
    if (r2 < 0 || r2 >= h || c2 < 0 || c2 >= w) return {false, false};
    const int b = r2 * w + c2;
    if (g[b] & (WALL | BOX)) return {false, false};
    g[t] = ct & ~BOX;
    g[b] |= BOX;
    on_goal += ((g[b] & GOAL) != 0) - ((ct & GOAL) != 0);
    pushed = true;
  }
  g[player] &= ~PLAYER;
  g[t] |= PLAYER;
  player = t;
  return {true, pushed};
}

// Cells where a box can never reach any goal again, even with no other boxes
// around (e.g. a non-goal corner, or a wall stretch with no goal). A box on
// one of these means the level can't be solved anymore.
inline std::vector<uint8_t> dead_cells(const uint8_t* g, int h, int w) {
  const int n = h * w;
  std::vector<uint8_t> live(n, 0);
  std::vector<int> q;
  auto nb = [&](int i, int a) {
    const int r = i / w + DR[a], c = i % w + DC[a];
    return (r < 0 || r >= h || c < 0 || c >= w) ? -1 : r * w + c;
  };
  for (int i = 0; i < n; i++)
    if (g[i] & GOAL) live[i] = 1, q.push_back(i);
  for (size_t k = 0; k < q.size(); k++) {
    for (int a = 0; a < 4; a++) {
      // a box gets to q[k] by a push in direction a from y; the player stood at z
      const int y = nb(q[k], a ^ 1);
      if (y < 0 || (g[y] & WALL) || live[y]) continue;
      const int z = nb(y, a ^ 1);
      if (z < 0 || (g[z] & WALL)) continue;
      live[y] = 1;
      q.push_back(y);
    }
  }
  std::vector<uint8_t> dead(n);
  for (int i = 0; i < n; i++) dead[i] = !(g[i] & WALL) && !live[i];
  return dead;
}

// After a box lands on b: is it in a 2x2 block of walls and boxes that holds a
// box off its goal? Nothing in such a block can ever move again.
inline bool frozen_square(const uint8_t* g, int h, int w, int b) {
  const int r0 = b / w, c0 = b % w;
  for (int dr = -1; dr <= 0; dr++)
    for (int dc = -1; dc <= 0; dc++) {
      const int r = r0 + dr, c = c0 + dc;
      if (r < 0 || c < 0 || r + 1 >= h || c + 1 >= w) continue;
      bool full = true, off_goal = false;
      for (int k = 0; k < 4 && full; k++) {
        const uint8_t f = g[(r + k / 2) * w + c + k % 2];
        if (!(f & (WALL | BOX))) full = false;
        if ((f & BOX) && !(f & GOAL)) off_goal = true;
      }
      if (full && off_goal) return true;
    }
  return false;
}

// Parse level rows. With H, W > 0 the level is padded with walls to H x W
// (bottom and right); it throws if it doesn't fit.
inline Level parse(const std::vector<std::string>& rows, int H = 0, int W = 0, std::string name = "") {
  Level lv;
  lv.name = std::move(name);
  int h = 0, w = 0;
  for (auto& r : rows) {
    if (r.find_first_not_of(" \t\r") == std::string::npos) continue;
    h++;
    w = std::max<int>(w, (int)r.size());
  }
  if (!h) throw std::runtime_error("empty level");
  if (H > 0 && (h > H || w > W))
    throw std::runtime_error("level is " + std::to_string(h) + "x" + std::to_string(w) + ", bigger than " +
                             std::to_string(H) + "x" + std::to_string(W));
  lv.src_h = h;
  lv.src_w = w;
  lv.h = H > 0 ? H : h;
  lv.w = W > 0 ? W : w;
  lv.cells.assign(lv.h * lv.w, WALL);  // padding is wall
  int players = 0, goals = 0, rr = 0;
  for (auto& row : rows) {
    if (row.find_first_not_of(" \t\r") == std::string::npos) continue;
    for (int c = 0; c < w; c++) {
      const char ch = c < (int)row.size() ? row[c] : ' ';
      uint8_t f;
      switch (ch) {
        case '#': f = WALL; break;
        case ' ': case '-': case '_': case '\r': f = 0; break;
        case '.': f = GOAL; break;
        case '$': f = BOX; break;
        case '*': f = BOX | GOAL; break;
        case '@': f = PLAYER; break;
        case '+': f = PLAYER | GOAL; break;
        default: throw std::runtime_error(std::string("unknown level character '") + ch + "'");
      }
      const int i = rr * lv.w + c;
      lv.cells[i] = f;
      if (f & PLAYER) { players++; lv.player = i; }
      if (f & BOX) lv.n_boxes++;
      if (f & GOAL) goals++;
      if ((f & BOX) && (f & GOAL)) lv.n_on_goal++;
    }
    rr++;
  }
  if (players != 1) throw std::runtime_error("level needs exactly one player, found " + std::to_string(players));
  if (lv.n_boxes != goals || lv.n_boxes == 0)
    throw std::runtime_error("level has " + std::to_string(lv.n_boxes) + " boxes and " + std::to_string(goals) +
                             " goals; they must match and be > 0");
  return lv;
}

// Grid back to level rows (trailing spaces trimmed, like soko/rules.py).
inline std::vector<std::string> to_rows(const uint8_t* g, int h, int w) {
  std::vector<std::string> out;
  for (int r = 0; r < h; r++) {
    std::string s;
    for (int c = 0; c < w; c++) {
      const uint8_t f = g[r * w + c];
      const bool goal = f & GOAL;
      char ch = ' ';
      if (f & WALL) ch = '#';
      else if (f & PLAYER) ch = goal ? '+' : '@';
      else if (f & BOX) ch = goal ? '*' : '$';
      else if (goal) ch = '.';
      s += ch;
    }
    while (!s.empty() && s.back() == ' ') s.pop_back();
    out.push_back(s);
  }
  return out;
}

// Read a Boxoban / XSB level file: "; name" lines and blank lines separate levels.
// Returns (name, rows) pairs; parse each with parse().
inline std::vector<std::pair<std::string, std::vector<std::string>>> read_level_file(const std::string& path) {
  std::ifstream f(path);
  if (!f) throw std::runtime_error("can't open " + path);
  std::vector<std::pair<std::string, std::vector<std::string>>> out;
  std::string name, line;
  std::vector<std::string> cur;
  bool have_name = false;
  auto flush = [&] {
    if (!cur.empty()) out.emplace_back(have_name ? name : std::to_string(out.size()), cur);
    cur.clear();
    have_name = false;
  };
  while (std::getline(f, line)) {
    while (!line.empty() && (line.back() == '\r' || line.back() == ' ')) line.pop_back();
    if (!line.empty() && line[0] == ';') {
      flush();
      name = line.substr(line.find_first_not_of("; ") == std::string::npos ? line.size() : line.find_first_not_of("; "));
      have_name = true;
    } else if (line.empty()) {
      flush();
    } else if (line.find_first_not_of(" #@+$*.-_") != std::string::npos) {
      flush();  // a title line in some XSB files
      name = line;
      have_name = true;
    } else {
      cur.push_back(line);
    }
  }
  flush();
  return out;
}

}  // namespace soko
