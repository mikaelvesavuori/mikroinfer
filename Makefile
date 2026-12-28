CC ?= cc
CFLAGS ?= -std=c11 -D_GNU_SOURCE -O2 -Wall -Wextra -Werror -pedantic -Iinclude
DEBUGFLAGS = -std=c11 -D_GNU_SOURCE -O1 -g -Wall -Wextra -Werror -fsanitize=address,undefined -fno-omit-frame-pointer -Iinclude
BUILD_DIR := build

# Static builds are the whole point (no runtime dependencies, like mikro).
# On Linux, prefer -static; on macOS, libSystem makes fully static binaries
# impossible by design, so we produce a regular binary instead and note it.
UNAME_S := $(shell uname -s)
ifeq ($(UNAME_S),Linux)
STATIC_FLAG := -static
else
STATIC_FLAG :=
endif

SRC = src/main.c src/json.c src/sft.c src/artifact.c src/forward.c src/bpe.c src/cache.c

$(BUILD_DIR)/mikroinfer: $(SRC) src/json.h src/sft.h src/artifact.h src/model.h src/bpe.h src/utf8.h src/cache.h src/unicode_ranges.inc | $(BUILD_DIR)
	$(CC) $(CFLAGS) $(STATIC_FLAG) -o $@ $(SRC) -lm

$(BUILD_DIR)/mikroinfer-asan: $(SRC) src/json.h src/sft.h src/artifact.h src/model.h src/bpe.h src/utf8.h src/cache.h src/unicode_ranges.inc | $(BUILD_DIR)
	$(CC) $(DEBUGFLAGS) -o $@ $(SRC) -lm

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/json_dump: tests/json_dump.c src/json.c | $(BUILD_DIR)
	$(CC) -std=c11 -O1 -g -Wall -Wextra -Werror -fsanitize=address,undefined -I. -o $@ tests/json_dump.c src/json.c -lm

# Cross-check the C JSON parser against Python's json module (the reference
# used by the Eye artifact tooling). MOLNOS_EYE_DIR points at the sibling
# molnos-eye checkout; artifact files are read from there, never modified.
MOLNOS_EYE_DIR ?= $(HOME)/Code/private/molnos-eye
verify-json: SHELL := /bin/bash
verify-json: $(BUILD_DIR)/json_dump
	@set -e; \
	for m in eye-deft deft-v1.1 ladder-25M ladder-36M; do \
		f="$(BUILD_DIR)/header-$$m.json"; \
		python3 -c "import struct; f=open('$(MOLNOS_EYE_DIR)/models/$$m/eye-deft.safetensors','rb'); n=struct.unpack('<Q',f.read(8))[0]; open('$$f','wb').write(f.read(n))"; \
	done; \
	for f in $(BUILD_DIR)/header-*.json $(MOLNOS_EYE_DIR)/models/tokenizer.json \
	         $(MOLNOS_EYE_DIR)/models/*/config.json $(MOLNOS_EYE_DIR)/models/*/metrics.json \
	         $(MOLNOS_EYE_DIR)/PROVENANCE.json; do \
		cmp -s <(./$(BUILD_DIR)/json_dump "$$f") <(python3 tests/json_dump.py "$$f") \
			&& echo "MATCH   $$f" || { echo "DIFFER  $$f"; exit 1; }; \
	done

$(BUILD_DIR)/sft_check: tests/sft_check.c src/sft.c src/json.c | $(BUILD_DIR)
	$(CC) -std=c11 -O1 -g -Wall -Wextra -Werror -fsanitize=address,undefined -I. -o $@ tests/sft_check.c src/sft.c src/json.c -lm

verify-sft: SHELL := /bin/bash
verify-sft: $(BUILD_DIR)/sft_check
	@set -e; \
	for m in eye-deft deft-v1.1 ladder-25M ladder-36M; do \
		f="$(MOLNOS_EYE_DIR)/models/$$m/eye-deft.safetensors"; \
		cmp -s <(./$(BUILD_DIR)/sft_check "$$f") <(python3 tests/sft_check.py "$$f") \
			&& echo "MATCH   $$m" || { echo "DIFFER  $$m"; exit 1; }; \
	done

# Full verification suite (needs the molnos-eye sibling checkout and its venv)
MODEL ?= deft-v1.1
MOLNOS_EYE_VENV ?= $(MOLNOS_EYE_DIR)/.venv/bin/python
artifact: scripts/export_artifact.py
	python3 scripts/export_artifact.py --model $(MODEL) --out build/artifact-$(MODEL) --version $(MODEL)
fixtures: artifact
	$(MOLNOS_EYE_VENV) scripts/gen_fixtures.py --model $(MODEL) --out build/fixtures.json
verify-bpe: $(BUILD_DIR)/mikroinfer artifact
	$(MOLNOS_EYE_VENV) scripts/check_bpe.py --model build/artifact-$(MODEL)
verify-int8: $(BUILD_DIR)/mikroinfer
	$(MOLNOS_EYE_VENV) scripts/export_artifact.py --int8 --model $(MODEL) --out build/artifact-$(MODEL)-int8 --version $(MODEL)-int8
	python3 scripts/check_fixtures.py --model build/artifact-$(MODEL)-int8 --tol 5e-3
verify-bench-f1: $(BUILD_DIR)/mikroinfer artifact verify-int8
	$(MOLNOS_EYE_VENV) scripts/check_bench_f1.py --engine $(BUILD_DIR)/mikroinfer --f32 build/artifact-$(MODEL) --int8 build/artifact-$(MODEL)-int8
verify-fixtures: $(BUILD_DIR)/mikroinfer fixtures
	python3 scripts/check_fixtures.py --model build/artifact-$(MODEL)
	$(MOLNOS_EYE_VENV) scripts/check_fixtures_text.py --model build/artifact-$(MODEL)
verify: verify-json verify-sft verify-fixtures

.PHONY: clean test check verify-json verify-sft verify verify-bpe verify-fixtures verify-int8 verify-bench-f1 artifact fixtures release release-bundle release-macos

test: $(BUILD_DIR)/mikroinfer-asan
	printf '{"op":"version"}\n' | ./$(BUILD_DIR)/mikroinfer-asan
check: $(BUILD_DIR)/mikroinfer-asan
	printf '{"op":"version"}\n' | ./$(BUILD_DIR)/mikroinfer-asan | grep -q '"version"'

clean:
	rm -rf $(BUILD_DIR)

# Manual release lane (see release.sh): bundle locally, cut the tag, or ship
# the darwin arm64 lane from this machine when hosted macOS slots starve.
release release-bundle release-macos:
	@[ -n "$(VER)" ] || { echo "usage: make $@ VER=vX.Y.Z" >&2; exit 1; }
	./release.sh $(VER) --$(if $(filter release,$@),cut,$(if $(filter release-bundle,$@),bundle,macos))
