PY ?= python3

build:
	$(MAKE) -C sim

data: build
	PY=$(PY) scripts/get_data.sh

serve:
	$(PY) serve.py

clean:
	$(MAKE) -C sim clean

.PHONY: build data serve clean
