CC ?= cc
CFLAGS ?= -std=c11 -O2 -Wall -Wextra -Werror -pedantic -Iinclude
DEBUGFLAGS = -std=c11 -O1 -g -Wall -Wextra -Werror -fsanitize=address,undefined -fno-omit-frame-pointer -Iinclude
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

$(BUILD_DIR)/mikroinfer: src/main.c | $(BUILD_DIR)
	$(CC) $(CFLAGS) $(STATIC_FLAG) -o $@ src/main.c

$(BUILD_DIR)/mikroinfer-asan: src/main.c | $(BUILD_DIR)
	$(CC) $(DEBUGFLAGS) -o $@ src/main.c

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

.PHONY: clean test check
test: $(BUILD_DIR)/mikroinfer-asan
	printf '{"op":"version"}\n' | ./$(BUILD_DIR)/mikroinfer-asan
check: $(BUILD_DIR)/mikroinfer-asan
	printf '{"op":"version"}\n' | ./$(BUILD_DIR)/mikroinfer-asan | grep -q '"version"'

clean:
	rm -rf $(BUILD_DIR)
