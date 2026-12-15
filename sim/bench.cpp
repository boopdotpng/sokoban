// Throughput: N envs, random actions, reset to a random level when done.
//   ./build/bench [level file] [n_envs] [seconds]

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "sokoban.hpp"

extern "C" {
struct SokoEnv;
SokoEnv* soko_create(int, int, int, int);
int soko_load_levels(SokoEnv*, const char*, const char*);
const char* soko_last_error(SokoEnv*);
int soko_reset(SokoEnv*, const int32_t*, const int32_t*, int);
void soko_step(SokoEnv*, const uint8_t*);
uint8_t* soko_done(SokoEnv*);
uint8_t* soko_solved(SokoEnv*);
void soko_destroy(SokoEnv*);
}

int main(int argc, char** argv) {
  const char* path = argc > 1 ? argv[1] : "../data/boxoban-levels/hard/000.txt";
  const int n = argc > 2 ? std::atoi(argv[2]) : 4096;
  const double secs = argc > 3 ? std::atof(argv[3]) : 2.0;
  SokoEnv* e = soko_create(n, 10, 10, 120);
  const int nl = soko_load_levels(e, path, "");
  if (nl <= 0) {
    std::fprintf(stderr, "no levels loaded from %s: %s\n", path, soko_last_error(e));
    return 1;
  }
  uint64_t rng = 0x9E3779B97F4A7C15ull;
  auto next = [&] {
    rng ^= rng << 13;
    rng ^= rng >> 7;
    rng ^= rng << 17;
    return rng;
  };
  std::vector<int32_t> ids(n), lvls(n);
  for (int i = 0; i < n; i++) ids[i] = i, lvls[i] = (int32_t)(next() % nl);
  soko_reset(e, ids.data(), lvls.data(), n);
  std::vector<uint8_t> acts(n);
  const uint8_t* done = soko_done(e);
  const uint8_t* solved = soko_solved(e);
  long long steps = 0, episodes = 0, solves = 0;
  auto t0 = std::chrono::steady_clock::now();
  double el = 0;
  while (el < secs) {
    for (int it = 0; it < 100; it++) {
      for (int i = 0; i < n; i++) acts[i] = next() & 3;
      soko_step(e, acts.data());
      steps += n;
      int k = 0;
      for (int i = 0; i < n; i++)
        if (done[i]) {
          episodes++;
          solves += solved[i];
          ids[k] = i;
          lvls[k++] = (int32_t)(next() % nl);
        }
      if (k) soko_reset(e, ids.data(), lvls.data(), k);
    }
    el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  }
  std::printf("%d levels, %d envs: %.1fM steps/s single-threaded (incl. random actions and resets), "
              "%lld episodes, %lld solved by random play\n",
              nl, n, steps / el / 1e6, episodes, solves);
  soko_destroy(e);
}
