# make          build the C++ sim (sim/build/)
# make test     every check: C++ rules, batched env, viewer engine, solver optimality, deadlocks
# make serve    the viewer at http://127.0.0.1:8000

PY ?= python3

build:
	$(MAKE) -C sim

test: build
	$(MAKE) -C sim test
	$(PY) -m tests.check_sim_env
	node tests/check_viewer_engine.mjs
	$(PY) -m tests.check_solver_optimal
	$(PY) -m tests.check_deadlock

bench: build
	$(MAKE) -C sim bench

serve:
	$(PY) serve.py

clean:
	$(MAKE) -C sim clean

.PHONY: build test bench serve clean
