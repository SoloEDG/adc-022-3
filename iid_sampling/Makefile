PYTHON ?= python3
ROOT := $(abspath $(CURDIR)/..)

.PHONY: build check bench accept clean

build:
	sh _native/build.sh

check: build
	PYTHONPATH=$(ROOT) $(PYTHON) -m unittest discover -s tests -t $(ROOT) -v

bench: build
	PYTHONPATH=$(ROOT) $(PYTHON) -m iid_sampling.benchmarks.bench_plan

accept: build
	PYTHONPATH=$(ROOT) $(PYTHON) -m iid_sampling.acceptance

clean:
	rm -rf __pycache__ */__pycache__ */*/__pycache__ _native/libiidplan.so
