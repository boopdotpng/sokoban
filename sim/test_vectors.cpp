// Checks the C++ rules against tests/vectors.jsonl (written by scripts/make_vectors.py).
//   ./build/test_vectors ../tests/vectors.jsonl

#include <cstdio>
#include <fstream>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "sokoban.hpp"

// ---- just enough JSON for the vector file: objects, arrays, strings, ints, null
struct J {
  enum T { NUL, NUM, STR, ARR, OBJ } t = NUL;
  long long n = 0;
  std::string s;
  std::vector<J> a;
  std::map<std::string, J> o;
  const J& operator[](const std::string& k) const { return o.at(k); }
};

struct Parser {
  const std::string& s;
  size_t i = 0;
  void ws() { while (i < s.size() && isspace((unsigned char)s[i])) i++; }
  J value() {
    ws();
    J v;
    char c = s[i];
    if (c == '{') {
      v.t = J::OBJ;
      i++;
      ws();
      if (s[i] == '}') { i++; return v; }
      while (true) {
        ws();
        std::string k = str();
        ws();
        i++;  // :
        v.o[k] = value();
        ws();
        if (s[i++] == '}') break;
      }
    } else if (c == '[') {
      v.t = J::ARR;
      i++;
      ws();
      if (s[i] == ']') { i++; return v; }
      while (true) {
        v.a.push_back(value());
        ws();
        if (s[i++] == ']') break;
      }
    } else if (c == '"') {
      v.t = J::STR;
      v.s = str();
    } else if (c == 'n') {
      i += 4;
    } else {
      v.t = J::NUM;
      size_t used;
      v.n = std::stoll(s.substr(i, 32), &used);
      i += used;
    }
    return v;
  }
  std::string str() {
    std::string out;
    i++;  // opening quote
    while (s[i] != '"') {
      if (s[i] == '\\') {
        i++;
        char e = s[i];
        out += e == 'n' ? '\n' : e == 't' ? '\t' : e;
      } else {
        out += s[i];
      }
      i++;
    }
    i++;
    return out;
  }
};

static std::vector<std::string> strings(const J& arr) {
  std::vector<std::string> out;
  for (auto& x : arr.a) out.push_back(x.s);
  return out;
}

int main(int argc, char** argv) {
  const char* path = argc > 1 ? argv[1] : "../tests/vectors.jsonl";
  std::ifstream f(path);
  if (!f) {
    std::fprintf(stderr, "can't open %s\n", path);
    return 2;
  }
  std::string line;
  int n = 0, bad = 0;
  while (std::getline(f, line)) {
    if (line.empty()) continue;
    Parser p{line};
    J v = p.value();
    soko::Level lv = soko::parse(strings(v["level"]));
    std::vector<uint8_t> g = lv.cells;
    int player = lv.player, on_goal = lv.n_on_goal;
    long long solved_at = -1;
    const auto& acts = v["actions"].a;
    for (size_t t = 0; t < acts.size(); t++) {
      auto r = soko::step(g.data(), lv.h, lv.w, player, on_goal, (int)acts[t].n);
      if (player != v["players"].a[t].n || (int)r.pushed != v["pushed"].a[t].n) {
        if (bad++ < 5) std::printf("case %d step %zu: player %d pushed %d, expected %lld %lld\n", n, t, player, r.pushed,
                                   v["players"].a[t].n, v["pushed"].a[t].n);
        break;
      }
      if (solved_at < 0 && on_goal == lv.n_boxes) solved_at = (long long)t + 1;
    }
    const J& sa = v["solved_at"];
    if ((sa.t == J::NUL ? -1 : sa.n) != solved_at) {
      if (bad++ < 5) std::printf("case %d: solved_at %lld, expected %lld\n", n, solved_at, sa.t == J::NUL ? -1 : sa.n);
    }
    if (soko::to_rows(g.data(), lv.h, lv.w) != strings(v["final"])) {
      if (bad++ < 5) std::printf("case %d: final grid differs\n", n);
    }
    n++;
  }
  if (bad) {
    std::printf("%d of %d cases failed\n", bad, n);
    return 1;
  }
  std::printf("all %d cases match\n", n);
  return 0;
}
