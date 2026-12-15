// Solve every level in a file optimally (fewest moves, then fewest pushes).
//   ./build/solve <level file> [max levels] [max states] [--actions]
// Prints: name, moves, pushes, states searched, ms (and the solution with --actions).

#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "solver.hpp"

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: %s <level file> [max levels] [max states] [--actions]\n", argv[0]);
    return 2;
  }
  const int limit = argc > 2 ? std::atoi(argv[2]) : 0;
  const long long max_states = argc > 3 ? std::atoll(argv[3]) : 2'000'000;
  const bool show = argc > 4 && !std::strcmp(argv[4], "--actions");
  int n = 0, solved = 0;
  double total_ms = 0, worst_ms = 0;
  std::printf("name\tmoves\tpushes\tstates\tms\n");
  for (auto& [name, rows] : soko::read_level_file(argv[1])) {
    if (limit && n >= limit) break;
    n++;
    const auto r = soko::solve(soko::parse(rows), max_states);
    total_ms += r.ms;
    worst_ms = std::max(worst_ms, r.ms);
    const char* st[] = {"", "unsolvable", "state limit", "too big"};
    if (r.status == soko::SolveResult::SOLVED) {
      solved++;
      std::printf("%s\t%d\t%d\t%lld\t%.1f", name.c_str(), r.moves, r.pushes, r.states, r.ms);
      if (show) {
        std::printf("\t");
        for (auto a : r.actions) std::putchar("udlr"[a]);
      }
      std::printf("\n");
    } else {
      std::printf("%s\t%s\t\t%lld\t%.1f\n", name.c_str(), st[r.status], r.states, r.ms);
    }
  }
  std::fprintf(stderr, "solved %d of %d, %.1f ms average, %.1f ms worst\n", solved, n, n ? total_ms / n : 0, worst_ms);
}
