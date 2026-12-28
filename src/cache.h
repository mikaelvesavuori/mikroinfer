#ifndef MIKROINFER_CACHE_H
#define MIKROINFER_CACHE_H

/* In-process dedup cache for embeddings, keyed by FNV-1a-64 of the raw
 * length-prefixed text bytes (== key of the normalized text, since the
 * byte-level normalizer is injective). Entries hold a full d_model vector.
 * LRU eviction, 1024 entries (~2 MB at d_model=512). Skipping the model
 * entirely on hit is the whole point. */

#include <stdint.h>
#include <stddef.h>

#define MIKROINFER_CACHE_CAP 1024

typedef struct {
    uint64_t key;      /* 0 = empty */
    uint64_t last;     /* LRU tick */
    float *vec;        /* d_model floats, owned */
} CacheEntry;

typedef struct {
    int d_model;
    uint64_t tick;
    uint64_t hits, misses;
    CacheEntry entries[MIKROINFER_CACHE_CAP];
} Cache;

void cache_init(Cache *c, int d_model);
void cache_destroy(Cache *c);

uint64_t cache_key_text(const char *text, size_t len);  /* namespace 0x01 */
uint64_t cache_key_ids(const int32_t *ids, size_t n);    /* namespace 0x02 */

/* Returns d_model pointer valid until next cache mutation, or NULL. */
const float *cache_lookup(Cache *c, uint64_t key);
void cache_store(Cache *c, uint64_t key, const float *vec);

#endif
