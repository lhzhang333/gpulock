PREFIX ?= $(HOME)/.local

.PHONY: check lint format test install

check: lint test

lint:
	black --check gpulock tests
	flake8 gpulock tests

format:
	black gpulock tests

test:
	python3 -m pytest

install:
	mkdir -p $(PREFIX)/bin
	ln -sf $(CURDIR)/gpulock $(PREFIX)/bin/gpulock
