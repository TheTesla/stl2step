# SPDX-FileCopyrightText: 2025 Stefan Helmert <stefan@entroserv.de>
#
# SPDX-License-Identifier: AGPL-3.0-or-later

.DEFAULT_GOAL := build
.PHONY: build develop lint test benchmark examples prepair-publish clean reformat

build:
	maturin build --release

develop:
	maturin develop --release

lint:
	ruff check .
	ruff format --check .
	cargo clippy --release --workspace -- -D warnings
	reuse lint

test: develop
	cargo test --release
	python -m pytest

benchmark: develop
	python benchmarks/run.py

examples:
	python examples/generate.py

# make the picture visible on PyPI
prepair-publish:
	sed -i "s#(example_step.png)#(https://raw.githubusercontent.com/TheTesla/stl2step/refs/tags/$$(git describe --tags --abbrev=0)/example_step.png)#g" README.md

clean:
	cargo clean
	rm -rf .pytest_cache .ruff_cache dist build *.egg-info benchmarks/results/step
	rm -f stl2step/_core*.so

reformat:
	ruff check --fix .
	ruff format .
