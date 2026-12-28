/* Dev tool: open a safetensors file with src/sft.c and print every tensor as
 * "name ndim shape... numel fnvh H fnvt H" in header order. Verify against
 * Python's independent implementation with tests/sft_check.py. fnvh/fnvt are
 * FNV-1a over the head/tail 4096 bytes (or fewer for small tensors) — enough
 * to catch offset/layout disagreement; end-to-end parity is the real gate. */

#include "../src/sft.h"
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>

static uint64_t fnv1a(const void *data, size_t n) {
    const unsigned char *p = data;
    uint64_t h = 1469598103934665603ULL;
    for (size_t i = 0; i < n; i++) {
        h ^= p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

int main(int argc, char **argv) {
    if (argc != 2) {
        fprintf(stderr, "usage: sft_check <model.safetensors>\n");
        return 2;
    }
    char err[256];
    SftFile *f = sft_open(argv[1], err, sizeof(err));
    if (!f) {
        fprintf(stderr, "sft_open failed: %s\n", err);
        return 1;
    }
    printf("count %zu\n", sft_count(f));
    for (size_t i = 0; i < sft_count(f); i++) {
        const SftTensor *t = sft_tensor(f, i);
        size_t bytes = (size_t)t->numel * sizeof(float);
        size_t head = bytes < 4096 ? bytes : 4096;
        const unsigned char *base = (const unsigned char *)t->data;
        printf("tensor %s ndim %d shape", t->name, t->ndim);
        for (int d = 0; d < t->ndim; d++) printf(" %lld", (long long)t->shape[d]);
        printf(" numel %lld fnvh %llu fnvt %llu\n", (long long)t->numel,
               (unsigned long long)fnv1a(base, head),
               (unsigned long long)fnv1a(base + bytes - head, head));
    }
    sft_close(f);
    return 0;
}
