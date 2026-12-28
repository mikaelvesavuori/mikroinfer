#include "cache.h"
#include <stdlib.h>
#include <string.h>

#define FNV_OFFSET 1469598103934665603ULL
#define FNV_PRIME 1099511628211ULL

void cache_init(Cache *c, int d_model) {
    memset(c, 0, sizeof(*c));
    c->d_model = d_model;
    for (int i = 0; i < MIKROINFER_CACHE_CAP; i++) {
        c->entries[i].vec = malloc((size_t)d_model * sizeof(float));
    }
}

void cache_destroy(Cache *c) {
    if (!c) return;
    for (int i = 0; i < MIKROINFER_CACHE_CAP; i++) {
        free(c->entries[i].vec);
        c->entries[i].vec = NULL;
    }
}

uint64_t cache_key_text(const char *text, size_t len) {
    uint64_t h = FNV_OFFSET;
    h ^= 0x01; h *= FNV_PRIME; /* namespace: text */
    h ^= (uint64_t)len; h *= FNV_PRIME; /* length prefix */
    for (size_t i = 0; i < len; i++) {
        h ^= (unsigned char)text[i];
        h *= FNV_PRIME;
    }
    return h == 0 ? 1 : h; /* 0 is the empty-slot sentinel */
}

uint64_t cache_key_ids(const int32_t *ids, size_t n) {
    uint64_t h = FNV_OFFSET;
    h ^= 0x02; h *= FNV_PRIME; /* namespace: ids */
    h ^= (uint64_t)(n * sizeof(int32_t)); h *= FNV_PRIME;
    const unsigned char *p = (const unsigned char *)ids;
    size_t len = n * sizeof(int32_t);
    for (size_t i = 0; i < len; i++) {
        h ^= p[i];
        h *= FNV_PRIME;
    }
    return h == 0 ? 1 : h;
}

const float *cache_lookup(Cache *c, uint64_t key) {
    if (!c || !key) return NULL;
    for (int i = 0; i < MIKROINFER_CACHE_CAP; i++) {
        if (c->entries[i].key == key) {
            c->entries[i].last = ++c->tick;
            c->hits++;
            return c->entries[i].vec;
        }
    }
    c->misses++;
    return NULL;
}

void cache_store(Cache *c, uint64_t key, const float *vec) {
    if (!c || !key) return;
    /* find empty or least-recently-used slot */
    int slot = -1;
    uint64_t oldest = UINT64_MAX;
    for (int i = 0; i < MIKROINFER_CACHE_CAP; i++) {
        if (c->entries[i].key == 0) { slot = i; break; }
        if (c->entries[i].last < oldest) { oldest = c->entries[i].last; slot = i; }
    }
    if (slot < 0) return; /* no free vec (malloc failed at init) — skip caching */
    c->entries[slot].key = key;
    c->entries[slot].last = ++c->tick;
    if (!c->entries[slot].vec) return; /* vec alloc failed at init */
    memcpy(c->entries[slot].vec, vec, (size_t)c->d_model * sizeof(float));
}
