CXX ?= c++
CXXFLAGS ?= -O3 -std=c++17 -Wall -Wextra -fPIC

ifeq ($(shell uname),Darwin)
  LIB := build/libsokoban.dylib
  SHARED := -dynamiclib
else
  LIB := build/libsokoban.so
  SHARED := -shared
endif

all: $(LIB) build/test_vectors build/bench build/solve

build:
	mkdir -p build

$(LIB): env.cpp sokoban.hpp solver.hpp | build
	$(CXX) $(CXXFLAGS) $(SHARED) -o $@ env.cpp

build/test_vectors: test_vectors.cpp sokoban.hpp | build
	$(CXX) $(CXXFLAGS) -o $@ test_vectors.cpp

build/bench: bench.cpp env.cpp sokoban.hpp solver.hpp | build
	$(CXX) $(CXXFLAGS) -o $@ bench.cpp env.cpp

build/solve: solve.cpp sokoban.hpp solver.hpp | build
	$(CXX) $(CXXFLAGS) -o $@ solve.cpp

test: build/test_vectors $(LIB)
	./build/test_vectors ../tests/vectors.jsonl

bench: build/bench
	./build/bench ../data/boxoban-levels/hard/000.txt 4096 2

clean:
	rm -rf build

.PHONY: all test bench clean
