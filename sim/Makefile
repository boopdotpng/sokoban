CXX ?= c++
CXXFLAGS ?= -O3 -std=c++17 -Wall -Wextra -fPIC

ifeq ($(shell uname),Darwin)
  LIB := build/libsokoban.dylib
  SHARED := -dynamiclib
else
  LIB := build/libsokoban.so
  SHARED := -shared
endif

all: $(LIB) build/solve

build:
	mkdir -p build

$(LIB): env.cpp sokoban.hpp solver.hpp | build
	$(CXX) $(CXXFLAGS) $(SHARED) -o $@ env.cpp

build/solve: solve.cpp sokoban.hpp solver.hpp | build
	$(CXX) $(CXXFLAGS) -o $@ solve.cpp

clean:
	rm -rf build

.PHONY: all clean
