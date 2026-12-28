#ifndef MIKROINFER_MODEL_H
#define MIKROINFER_MODEL_H

/* The inference engine: artifact + preallocated scratch. LayerNorm(eps 1e-5)
 * → pre-norm residual transformer → mean-pool → L2-normalize, matching the
 * Eye Deft architecture in molnos-eye/src/eye/model.py (and its torch port).
 * Single-threaded, float32, no heap in the encode path. */

#include <stddef.h>
#include <stdint.h>
#include "artifact.h"

typedef struct Engine Engine;

/* Frees on failure. Artifact must outlive the Engine; Engine does not own it. */
Engine *engine_open(Artifact *a, char *err, size_t err_len);
void engine_close(Engine *e);

/* n ids → d_model floats into `out`. n must be in [1, max_len]. */
int engine_encode_ids(Engine *e, const int32_t *ids, size_t n, float *out, char *err, size_t err_len);

/* n_seq concatenated id sequences (lengths[i] each, sum <= 8192 rows) →
 * out[s*d_model ..]. Batched rows share one weight sweep; output is
 * bit-identical to per-sequence singles. */
int engine_encode_ids_batch(Engine *e, const int32_t *ids, const int32_t *lengths,
                            size_t n_seq, float *out, char *err, size_t err_len);

/* 1 when this platform has an int8 dot-product kernel (SDOT on armv8.2+). */
int engine_int8_kernel_available(void);

#endif
