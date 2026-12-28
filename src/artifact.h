#ifndef MIKROINFER_ARTIFACT_H
#define MIKROINFER_ARTIFACT_H

/* The mikroinfer artifact directory: model.safetensors + model.json +
 * vocab.json + merges.json (see molnos-eye/docs/ARTIFACT-FORMAT.md).
 * Load once at startup; zero heap in the encode hot path beyond the caller's
 * scratch. Not thread-safe; one Artifact per process, like the rest of the
 * engine. */

#include <stdint.h>
#include <stddef.h>
#include "sft.h"

#define ARTIFACT_MAX_CLASSIFY_LABELS 16

typedef struct {
    SftFile *weights;

    int d_model;
    int n_layers;
    int n_heads;
    int max_len;
    int vocab_size;
    char family[32];
    char version[64];
    int quantization_int8;  /* 1 when model.json declares int8-per-row; engine
                             * still uses F32 when no int8 kernel exists here */

    char **id_to_token;    /* [vocab_size], owned */
    int32_t *vocab_slots;  /* open addressing, value = id+1 or 0 = empty */
    size_t vocab_cap;      /* power of two */

    uint64_t *merge_keys;  /* open addressing, key = ((uint64_t)left << 32) | right */
    uint32_t *merge_vals;  /* rank + 1 (0 = empty slot) */
    size_t merge_cap;      /* power of two */

    /* Optional classification head (from model.json "classify"). Absent in
     * pre-classify artifacts; op_classify refuses them. */
    char classify_labels[ARTIFACT_MAX_CLASSIFY_LABELS][48];
    int classify_n;        /* 0 = no classify head */
} Artifact;

/* Returns 0 on success; on failure returns -1 and fills err. */
int artifact_open(Artifact *a, const char *dir, char *err, size_t err_len);
void artifact_close(Artifact *a);

/* 1 and *id_out set when found, else 0. */
int artifact_token_id(const Artifact *a, const char *token, int32_t *id_out);
/* 1 and *rank_out set when the pair has a merge rule, else 0. Ranks are 0-based
 * in file order. */
int artifact_merge_rank(const Artifact *a, uint32_t left, uint32_t right, uint32_t *rank_out);

#endif
