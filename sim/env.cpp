// Batched Sokoban env with a plain C ABI (load it with ctypes; see soko/env.py).
//
// N envs share one H x W grid size and a bank of levels. Every buffer below is
// owned by the env and exposed by pointer, so Python can wrap them as numpy
// arrays without copying:
//
//   obs     uint8 [N, H, W]  cell flags: 1 wall, 2 goal, 4 box, 8 player
//   done    uint8 [N]        solved or out of steps; finished envs ignore actions until reset
//   solved  uint8 [N]
//   pushed  uint8 [N]        the last step pushed a box
//   moved   uint8 [N]        the last step moved the player (0 = bumped into something)
//   on_goal int32 [N]        boxes on goals
//   steps   int32 [N]        steps taken this episode
//   level   int32 [N]        level id each env was last reset to
//   deadlocked uint8 [N]     a box got stuck where it can never reach a goal (cheap
//                            checks: dead cells and frozen 2x2 blocks; misses some).
//                            With soko_set_end_on_deadlock(e, 1) this also ends the episode.
//
// Rewards are left to the trainer: compute them from these arrays.

#include <cstring>
#include <string>
#include <vector>

#include "sokoban.hpp"
#include "solver.hpp"

#if defined(_WIN32)
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C" __attribute__((visibility("default")))
#endif

struct SokoEnv {
  int n, h, w, max_steps;
  std::vector<soko::Level> levels;
  std::vector<std::vector<uint8_t>> dead;  // per level: dead cells
  bool end_on_deadlock = false;
  std::vector<uint8_t> obs, done, solved, pushed, moved, deadlocked;
  std::vector<int32_t> player, on_goal, n_boxes, steps, level;
  std::string error;
};

API SokoEnv* soko_create(int n_envs, int h, int w, int max_steps) {
  if (n_envs <= 0 || h <= 0 || w <= 0 || max_steps <= 0) return nullptr;
  auto* e = new SokoEnv();
  e->n = n_envs;
  e->h = h;
  e->w = w;
  e->max_steps = max_steps;
  e->deadlocked.assign(n_envs, 0);
  e->obs.assign((size_t)n_envs * h * w, soko::WALL);
  e->done.assign(n_envs, 1);  // nothing loaded yet: every env starts finished
  e->solved.assign(n_envs, 0);
  e->pushed.assign(n_envs, 0);
  e->moved.assign(n_envs, 0);
  e->player.assign(n_envs, 0);
  e->on_goal.assign(n_envs, 0);
  e->n_boxes.assign(n_envs, 0);
  e->steps.assign(n_envs, 0);
  e->level.assign(n_envs, -1);
  return e;
}

API void soko_destroy(SokoEnv* e) { delete e; }

static void add_level(SokoEnv* e, soko::Level lv) {
  e->dead.push_back(soko::dead_cells(lv.cells.data(), lv.h, lv.w));
  e->levels.push_back(std::move(lv));
}

API void soko_set_max_steps(SokoEnv* e, int max_steps) {
  if (max_steps > 0) e->max_steps = max_steps;
}

API void soko_set_end_on_deadlock(SokoEnv* e, int on) { e->end_on_deadlock = on != 0; }

API const char* soko_last_error(SokoEnv* e) { return e->error.c_str(); }

// Append every level in a file. Levels bigger than H x W are skipped.
// Returns how many were added, or -1 (see soko_last_error).
API int soko_load_levels(SokoEnv* e, const char* path, const char* name_prefix) {
  try {
    int added = 0;
    for (auto& [name, rows] : soko::read_level_file(path)) {
      try {
        add_level(e, soko::parse(rows, e->h, e->w, std::string(name_prefix ? name_prefix : "") + name));
        added++;
      } catch (const std::exception&) {
        // too big or malformed: skip
      }
    }
    return added;
  } catch (const std::exception& ex) {
    e->error = ex.what();
    return -1;
  }
}

// Append one level given as text (rows separated by '\n'). Returns its id, or -1.
API int soko_add_level(SokoEnv* e, const char* text, const char* name) {
  std::vector<std::string> rows;
  std::string cur;
  for (const char* p = text; *p; p++) {
    if (*p == '\n') { rows.push_back(cur); cur.clear(); }
    else cur += *p;
  }
  rows.push_back(cur);
  try {
    add_level(e, soko::parse(rows, e->h, e->w, name ? name : ""));
    return (int)e->levels.size() - 1;
  } catch (const std::exception& ex) {
    e->error = ex.what();
    return -1;
  }
}

API int soko_num_levels(SokoEnv* e) { return (int)e->levels.size(); }

// Reset env_ids[k] to level_ids[k]. For a GRPO group, give K envs the same level.
// Returns 0, or -1 if a level id is out of range (nothing is reset then).
API int soko_reset(SokoEnv* e, const int32_t* env_ids, const int32_t* level_ids, int count) {
  const int nl = (int)e->levels.size();
  for (int k = 0; k < count; k++) {
    if (level_ids[k] < 0 || level_ids[k] >= nl || env_ids[k] < 0 || env_ids[k] >= e->n) {
      e->error = "reset: env " + std::to_string(env_ids[k]) + " / level " + std::to_string(level_ids[k]) + " out of range";
      return -1;
    }
  }
  const size_t hw = (size_t)e->h * e->w;
  for (int k = 0; k < count; k++) {
    const int i = env_ids[k];
    const soko::Level& lv = e->levels[level_ids[k]];
    std::memcpy(&e->obs[i * hw], lv.cells.data(), hw);
    e->player[i] = lv.player;
    e->on_goal[i] = lv.n_on_goal;
    e->n_boxes[i] = lv.n_boxes;
    e->steps[i] = 0;
    e->level[i] = level_ids[k];
    e->solved[i] = lv.n_on_goal == lv.n_boxes;
    e->done[i] = e->solved[i];
    e->pushed[i] = e->moved[i] = 0;
    e->deadlocked[i] = 0;
  }
  return 0;
}

// Step every env with actions[i] in 0..3. Finished envs don't move.
API void soko_step(SokoEnv* e, const uint8_t* actions) {
  const size_t hw = (size_t)e->h * e->w;
  for (int i = 0; i < e->n; i++) {
    if (e->done[i]) {
      e->pushed[i] = e->moved[i] = 0;
      continue;
    }
    int p = e->player[i], og = e->on_goal[i];
    const soko::StepResult r = soko::step(&e->obs[i * hw], e->h, e->w, p, og, actions[i] & 3);
    e->player[i] = p;
    e->on_goal[i] = og;
    e->pushed[i] = r.pushed;
    e->moved[i] = r.moved;
    e->steps[i]++;
    e->solved[i] = og == e->n_boxes[i];
    if (r.pushed && !e->solved[i]) {
      uint8_t* g = &e->obs[i * hw];
      const int b = soko::nb_cell(p, actions[i] & 3, e->h, e->w);  // where the box went
      if (e->dead[e->level[i]][b] || soko::frozen_square(g, e->h, e->w, b)) e->deadlocked[i] = 1;
    }
    e->done[i] = e->solved[i] || e->steps[i] >= e->max_steps || (e->end_on_deadlock && e->deadlocked[i]);
  }
}

API uint8_t* soko_obs(SokoEnv* e) { return e->obs.data(); }
API uint8_t* soko_done(SokoEnv* e) { return e->done.data(); }
API uint8_t* soko_solved(SokoEnv* e) { return e->solved.data(); }
API uint8_t* soko_pushed(SokoEnv* e) { return e->pushed.data(); }
API uint8_t* soko_moved(SokoEnv* e) { return e->moved.data(); }
API uint8_t* soko_deadlocked(SokoEnv* e) { return e->deadlocked.data(); }
API int32_t* soko_on_goal(SokoEnv* e) { return e->on_goal.data(); }
API int32_t* soko_steps(SokoEnv* e) { return e->steps.data(); }
API int32_t* soko_level(SokoEnv* e) { return e->level.data(); }
API int32_t* soko_player(SokoEnv* e) { return e->player.data(); }
API int32_t* soko_n_boxes(SokoEnv* e) { return e->n_boxes.data(); }

static int write_rows(const std::vector<std::string>& rows, char* buf, int len) {
  std::string s;
  for (auto& r : rows) s += r + "\n";
  if ((int)s.size() + 1 > len) return -(int)s.size() - 1;  // need this much
  std::memcpy(buf, s.c_str(), s.size() + 1);
  return (int)s.size();
}

// Level text for the viewer / logging, at its original size (no padding).
// Returns bytes written, or -(bytes needed) if buf is too small.
API int soko_level_text(SokoEnv* e, int level_id, char* buf, int len) {
  if (level_id < 0 || level_id >= (int)e->levels.size()) return 0;
  const soko::Level& lv = e->levels[level_id];
  auto rows = soko::to_rows(lv.cells.data(), lv.h, lv.w);
  rows.resize(lv.src_h);
  for (auto& r : rows) if ((int)r.size() > lv.src_w) r.resize(lv.src_w);
  return write_rows(rows, buf, len);
}

API int soko_level_name(SokoEnv* e, int level_id, char* buf, int len) {
  if (level_id < 0 || level_id >= (int)e->levels.size()) return 0;
  const std::string& s = e->levels[level_id].name;
  if ((int)s.size() + 1 > len) return -(int)s.size() - 1;
  std::memcpy(buf, s.c_str(), s.size() + 1);
  return (int)s.size();
}

// Current state of one env as level text (for debugging).
API int soko_render(SokoEnv* e, int env_id, char* buf, int len) {
  if (env_id < 0 || env_id >= e->n) return 0;
  return write_rows(soko::to_rows(&e->obs[(size_t)env_id * e->h * e->w], e->h, e->w), buf, len);
}

// ---------------------------------------------------------------- solver
// Move-optimal solve (see solver.hpp). Writes the solution as "udlr" chars.
// Returns the number of moves, -1 unsolvable, -2 hit max_states, -3 bad level
// or too big, -4 actions buffer too small. stats (may be null): [pushes, states, ms].

static int solve_out(const soko::Level& lv, long long max_states, char* actions, int len, double* stats) {
  const soko::SolveResult r = soko::solve(lv, max_states);
  if (stats) stats[0] = r.pushes, stats[1] = (double)r.states, stats[2] = r.ms;
  if (r.status == soko::SolveResult::UNSOLVABLE) return -1;
  if (r.status == soko::SolveResult::LIMIT) return -2;
  if (r.status == soko::SolveResult::TOO_BIG) return -3;
  if (actions) {
    if ((int)r.actions.size() + 1 > len) return -4;
    for (size_t i = 0; i < r.actions.size(); i++) actions[i] = "udlr"[r.actions[i]];
    actions[r.actions.size()] = 0;
  }
  return r.moves;
}

API int soko_solve_text(const char* text, long long max_states, char* actions, int len, double* stats) {
  std::vector<std::string> rows;
  std::string cur;
  for (const char* p = text; *p; p++) {
    if (*p == '\n') { rows.push_back(cur); cur.clear(); }
    else cur += *p;
  }
  rows.push_back(cur);
  try {
    return solve_out(soko::parse(rows), max_states, actions, len, stats);
  } catch (const std::exception&) {
    return -3;
  }
}

API int soko_solve_level(SokoEnv* e, int level_id, long long max_states, char* actions, int len, double* stats) {
  if (level_id < 0 || level_id >= (int)e->levels.size()) return -3;
  return solve_out(e->levels[level_id], max_states, actions, len, stats);
}
