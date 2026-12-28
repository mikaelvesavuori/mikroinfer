#include "model.h"
#include "sft.h"

#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <math.h>

#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#endif

#define LN_EPS 1e-5f
#define GELU_SQRT1_2 0.70710678118654752440f

/* Scratch buffers, sized in rows. The engine keeps one permanent scratch
 * (max_len rows) for single encodes; batch encodes build a temporary one sized
 * to the concatenated batch. Both run the identical kernel sequence — same
 * op order per row — so batched output is bit-identical to singles. */
typedef struct {
    float *x;       /* rows*d */
    float *h;       /* rows*d */
    float *q;       /* rows*d */
    float *k;       /* rows*d */
    float *v;       /* rows*d */
    float *ctx;     /* rows*d */
    float *ff;      /* rows*ffn_dim */
    float *scores;  /* max_len*max_len (reused across heads/segments) */
} Fwd;

struct Engine {
    Artifact *a;
    int max_len, d_model, n_layers, n_heads, head_dim, ffn_dim;
    Fwd base;       /* permanent scratch: max_len rows */
};

static void fwd_free(Fwd *f);
static int fwd_alloc(Fwd *f, int rows, int d_model, int ffn_dim, int max_len) {
    memset(f, 0, sizeof(*f));
    size_t td = (size_t)rows * (size_t)d_model;
    size_t tff = (size_t)rows * (size_t)ffn_dim;
    size_t sc = (size_t)max_len * (size_t)max_len;
    f->x = malloc(td * sizeof(float));
    f->h = malloc(td * sizeof(float));
    f->q = malloc(td * sizeof(float));
    f->k = malloc(td * sizeof(float));
    f->v = malloc(td * sizeof(float));
    f->ctx = malloc(td * sizeof(float));
    f->ff = malloc(tff * sizeof(float));
    f->scores = malloc(sc * sizeof(float));
    if (!f->x || !f->h || !f->q || !f->k || !f->v || !f->ctx || !f->ff || !f->scores) {
        fwd_free(f);
        return -1;
    }
    return 0;
}

static void fwd_free(Fwd *f) {
    if (!f) return;
    free(f->x); free(f->h); free(f->q); free(f->k); free(f->v);
    free(f->ctx); free(f->ff); free(f->scores);
    memset(f, 0, sizeof(*f));
}

static Engine *new_engine(Artifact *a) {
    Engine *e = calloc(1, sizeof(*e));
    if (!e) return NULL;
    int d = a->d_model, ml = a->max_len;
    e->a = a;
    e->max_len = ml;
    e->d_model = d;
    e->n_layers = a->n_layers;
    e->n_heads = a->n_heads;
    e->head_dim = d / a->n_heads;
    e->ffn_dim = 4 * d;
    if (fwd_alloc(&e->base, ml, d, e->ffn_dim, ml) != 0) {
        free(e);
        return NULL;
    }
    return e;
}

Engine *engine_open(Artifact *a, char *err, size_t err_len) {
    if (!a || !a->weights) {
        if (err && err_len) snprintf(err, err_len, "artifact not loaded");
        return NULL;
    }
    Engine *e = new_engine(a);
    if (!e) {
        if (err && err_len) snprintf(err, err_len, "out of memory");
        return NULL;
    }
    /* verify all required tensors are present and correctly shaped */
    char name[128];
    #define WANT(fmt, nd, ...) do { \
        snprintf(name, sizeof(name), fmt, __VA_ARGS__); \
        const SftTensor *t = sft_find(a->weights, name); \
        if (!t) { if (err && err_len) snprintf(err, err_len, "missing tensor %s", name); engine_close(e); return NULL; } \
        if (t->ndim != (nd)) { if (err && err_len) snprintf(err, err_len, "rank mismatch on %s", name); engine_close(e); return NULL; } \
    } while (0)
    WANT("%s", 2, "token_embed.weight");
    WANT("%s", 2, "pos_embed.weight");
    WANT("%s", 1, "norm.weight");
    WANT("%s", 1, "norm.bias");
    for (int i = 0; i < a->n_layers; i++) {
        WANT("layers.%d.attn.query_proj.weight", 2, i);
        WANT("layers.%d.attn.key_proj.weight", 2, i);
        WANT("layers.%d.attn.value_proj.weight", 2, i);
        WANT("layers.%d.attn.out_proj.weight", 2, i);
        WANT("layers.%d.ff.layers.0.weight", 2, i);
        WANT("layers.%d.ff.layers.0.bias", 1, i);
        WANT("layers.%d.ff.layers.3.weight", 2, i);
        WANT("layers.%d.ff.layers.3.bias", 1, i);
        WANT("layers.%d.norm1.weight", 1, i);
        WANT("layers.%d.norm1.bias", 1, i);
        WANT("layers.%d.norm2.weight", 1, i);
        WANT("layers.%d.norm2.bias", 1, i);
    }
    #undef WANT
    return e;
}

void engine_close(Engine *e) {
    if (!e) return;
    fwd_free(&e->base);
    free(e);
}

/* ---- int8 kernels ------------------------------------------------------ */
/* Returns 1 when this platform has a real int8 dot-product instruction
 * (SDOT on armv8.2+). Scalar fallback exists for correctness checks only and
 * is NOT used in production paths on x86 without VNNI — there, F32 runs. */
static int int8_kernel_available(void) {
#if defined(__aarch64__) && defined(__ARM_NEON) && defined(__ARM_FEATURE_DOTPROD)
    return 1;
#else
    return 0;
#endif
}

static inline int32_t dot_i8(const int8_t *a, const int8_t *b, int n) {
#if defined(__aarch64__) && defined(__ARM_NEON) && defined(__ARM_FEATURE_DOTPROD)
    int32x4_t acc0 = vdupq_n_s32(0), acc1 = vdupq_n_s32(0),
              acc2 = vdupq_n_s32(0), acc3 = vdupq_n_s32(0);
    for (int k = 0; k + 64 <= n; k += 64) {
        int8x16_t va0 = vld1q_s8(a + k),      vb0 = vld1q_s8(b + k);
        int8x16_t va1 = vld1q_s8(a + k + 16), vb1 = vld1q_s8(b + k + 16);
        int8x16_t va2 = vld1q_s8(a + k + 32), vb2 = vld1q_s8(b + k + 32);
        int8x16_t va3 = vld1q_s8(a + k + 48), vb3 = vld1q_s8(b + k + 48);
        acc0 = vdotq_s32(acc0, va0, vb0);
        acc1 = vdotq_s32(acc1, va1, vb1);
        acc2 = vdotq_s32(acc2, va2, vb2);
        acc3 = vdotq_s32(acc3, va3, vb3);
    }
    for (int k = (n & ~63); k + 16 <= n; k += 16) {
        acc0 = vdotq_s32(acc0, vld1q_s8(a + k), vld1q_s8(b + k));
    }
    int32x4_t acc = vaddq_s32(vaddq_s32(acc0, acc1), vaddq_s32(acc2, acc3));
    int32_t s = vaddvq_s32(acc);
    for (int k = (n & ~15); k < n; k++) s += (int32_t)a[k] * (int32_t)b[k];
    return s;
#else
    int32_t s = 0;
    for (int k = 0; k < n; k++) s += (int32_t)a[k] * (int32_t)b[k];
    return s;
#endif
}

/* y[r][o] = dot(Wq[o][:], xq[r][:]) * (wscale[o] * xscale[r]) (+ bias[o])
 * Per-row dynamic activation quantization (absmax/127), f32 accumulation. */
static void matmul_int8(float * restrict y, const float * restrict x,
                        const int8_t * restrict Wq, const float * restrict wscale,
                        const float * restrict bias, int rows, int in_dim, int out_dim) {
    int8_t xq[2048];
    if ((size_t)in_dim > sizeof(xq)) return; /* defensive; dims are validated upstream */
    for (int r = 0; r < rows; r++) {
        const float * restrict xr = x + (size_t)r * (size_t)in_dim;
        float amax = 0.f;
        for (int k = 0; k < in_dim; k++) {
            float a = fabsf(xr[k]);
            if (a > amax) amax = a;
        }
        float xs = amax > 0.f ? amax / 127.f : 1.f;
        float inv = 1.f / xs;
        for (int k = 0; k < in_dim; k++) xq[k] = (int8_t)lrintf(xr[k] * inv);
        float * restrict yr = y + (size_t)r * (size_t)out_dim;
        for (int o = 0; o < out_dim; o++) {
            const int8_t * restrict wr = Wq + (size_t)o * (size_t)in_dim;
            int32_t acc = dot_i8(wr, xq, in_dim);
            yr[o] = (float)acc * (wscale[o] * xs) + (bias ? bias[o] : 0.f);
        }
    }
}

/* ---- kernels ---------------------------------------------------------- */

/* y[r][o] = sum_k W[o][k] * x[r][k] (+ bias[o]).
 * 16x16 register-blocked full tiles (constant indices); generic fallback. */
static void matmul(float * restrict y, const float * restrict x,
                   const float * restrict W, const float * restrict bias,
                   int rows, int in_dim, int out_dim) {
    for (int i0 = 0; i0 < rows; i0 += 16) {
        int imax = rows - i0 < 16 ? rows - i0 : 16;
        for (int o0 = 0; o0 < out_dim; o0 += 16) {
            int omax = out_dim - o0 < 16 ? out_dim - o0 : 16;
            float acc[16][16];
            memset(acc, 0, sizeof(acc));
            if (imax == 16 && omax == 16) {
                const float *restrict xr = x + (size_t)i0 * (size_t)in_dim;
                const float *restrict wr = W + (size_t)o0 * (size_t)in_dim;
                for (int k = 0; k < in_dim; k++) {
                    float xv[16], wv[16];
                    for (int j = 0; j < 16; j++) xv[j] = xr[(size_t)j * (size_t)in_dim + (size_t)k];
                    for (int t = 0; t < 16; t++) wv[t] = wr[(size_t)t * (size_t)in_dim + (size_t)k];
                    for (int j = 0; j < 16; j++)
                        for (int t = 0; t < 16; t++)
                            acc[j][t] += xv[j] * wv[t];
                }
                for (int j = 0; j < 16; j++) {
                    float *yr = y + (size_t)(i0 + j) * (size_t)out_dim + (size_t)o0;
                    for (int t = 0; t < 16; t++) yr[t] = acc[j][t] + (bias ? bias[o0 + t] : 0.f);
                }
            } else {
                for (int k = 0; k < in_dim; k++) {
                    float xv[16], wv[16];
                    for (int j = 0; j < 16; j++)
                        xv[j] = j < imax ? x[(size_t)(i0 + j) * (size_t)in_dim + (size_t)k] : 0.f;
                    for (int t = 0; t < 16; t++)
                        wv[t] = t < omax ? W[(size_t)(o0 + t) * (size_t)in_dim + (size_t)k] : 0.f;
                    for (int j = 0; j < imax; j++)
                        for (int t = 0; t < omax; t++)
                            acc[j][t] += xv[j] * wv[t];
                }
                for (int j = 0; j < imax; j++) {
                    float *yr = y + (size_t)(i0 + j) * (size_t)out_dim + (size_t)o0;
                    for (int t = 0; t < omax; t++)
                        yr[t] = acc[j][t] + (bias ? bias[o0 + t] : 0.f);
                }
            }
        }
    }
}

static void layernorm(float *x, const float *w, const float *b, int T, int d) {
    for (int r = 0; r < T; r++) {
        float *row = x + (size_t)r * (size_t)d;
        float mean = 0.f;
        for (int i = 0; i < d; i++) mean += row[i];
        mean /= (float)d;
        float var = 0.f;
        for (int i = 0; i < d; i++) {
            float c = row[i] - mean;
            var += c * c;
        }
        var /= (float)d;
        float rstd = 1.0f / sqrtf(var + LN_EPS);
        for (int i = 0; i < d; i++) {
            row[i] = (row[i] - mean) * rstd * w[i] + b[i];
        }
    }
}

static void gelu_erf_inplace(float *v, int n) {
    for (int i = 0; i < n; i++) {
        v[i] = 0.5f * v[i] * (1.0f + erff(v[i] * GELU_SQRT1_2));
    }
}

static void softmax_row(float *row, int n) {
    float m = row[0];
    for (int i = 1; i < n; i++) m = m > row[i] ? m : row[i];
    float sum = 0.f;
    for (int i = 0; i < n; i++) { row[i] = expf(row[i] - m); sum += row[i]; }
    float inv = 1.0f / sum;
    for (int i = 0; i < n; i++) row[i] *= inv;
}

static void tensor_ptr(const Engine *e, const char *name, const float **out, int64_t *numel) {
    const SftTensor *t = sft_find(e->a->weights, name);
    *out = t ? t->data : NULL;
    if (numel) *numel = t ? t->numel : 0;
}

int engine_int8_kernel_available(void) {
    return int8_kernel_available();
}

/* One linear layer, F32 or I8 (per-row symmetric weights, per-row dynamic
 * activation quantization, SDOT kernel when the platform has one).
 * Falls back to F32 matmul when no int8 kernel exists here — correctness
 * never depends on the kernel. */
static int engine_linear(Engine *e, float *y, const float *x, const char *w_name,
                         const float *bias, int rows, int in_dim, int out_dim,
                         char *err, size_t err_len) {
    const SftTensor *wt = sft_find(e->a->weights, w_name);
    if (!wt) { if (err && err_len) snprintf(err, err_len, "missing tensor %s", w_name); return -1; }
    if (wt->dtype == SFT_DTYPE_I8) {
        if (!int8_kernel_available()) {
            if (err && err_len) snprintf(err, err_len, "I8 weight %s but no int8 kernel on this platform", w_name);
            return -1;
        }
        char sname[160];
        snprintf(sname, sizeof(sname), "%s_scale", w_name);
        const SftTensor *st = sft_find(e->a->weights, sname);
        if (!st || st->dtype != SFT_DTYPE_F32) {
            if (err && err_len) snprintf(err, err_len, "missing F32 scale for %s", w_name);
            return -1;
        }
        matmul_int8(y, x, sft_tensor_i8(wt), st->data, bias, rows, in_dim, out_dim);
        return 0;
    }
    if (wt->dtype != SFT_DTYPE_F32) {
        if (err && err_len) snprintf(err, err_len, "tensor %s: unsupported dtype", w_name);
        return -1;
    }
    matmul(y, x, wt->data, bias, rows, in_dim, out_dim);
    return 0;
}

/* LN → MHA → residual → LN → GELU MLP → residual, one layer.
 * Operates on R rows in f->x; attention is per segment (offs/lengths),
 * since Q/K/V are segment-local. */
static int layer_forward(Engine *e, Fwd *f, int layer,
                         const int *offs, const int *lengths, int n_seq, int R,
                         char *err, size_t err_len) {
    int d = e->d_model;
    char name[128];
    const float *w;

    /* h = LN1(x) */
    memcpy(f->h, f->x, (size_t)R * (size_t)d * sizeof(float));
    snprintf(name, sizeof(name), "layers.%d.norm1.weight", layer);
    tensor_ptr(e, name, &w, NULL);
    const float *w1 = w;
    snprintf(name, sizeof(name), "layers.%d.norm1.bias", layer);
    tensor_ptr(e, name, &w, NULL);
    const float *b1 = w;
    layernorm(f->h, w1, b1, R, d);

    snprintf(name, sizeof(name), "layers.%d.attn.query_proj.weight", layer);
    if (engine_linear(e, f->q, f->h, name, NULL, R, d, d, err, err_len) != 0) return -1;
    snprintf(name, sizeof(name), "layers.%d.attn.key_proj.weight", layer);
    if (engine_linear(e, f->k, f->h, name, NULL, R, d, d, err, err_len) != 0) return -1;
    snprintf(name, sizeof(name), "layers.%d.attn.value_proj.weight", layer);
    if (engine_linear(e, f->v, f->h, name, NULL, R, d, d, err, err_len) != 0) return -1;

    /* attention, no padding mask in v0 (no pad rows are materialized), no biases */
    int hd = e->head_dim, H = e->n_heads;
    float scale = (float)(1.0 / sqrt((double)hd));
    memset(f->ctx, 0, (size_t)R * (size_t)d * sizeof(float));
    for (int s = 0; s < n_seq; s++) {
        int T = lengths[s], off = offs[s];
        for (int head = 0; head < H; head++) {
            int off_dim = head * hd;
            for (int i = 0; i < T; i++) {
                const float *qr = f->q + (size_t)(off + i) * (size_t)d + (size_t)off_dim;
                float *sr = f->scores + (size_t)i * (size_t)e->max_len;
                for (int j = 0; j < T; j++) {
                    const float *kr = f->k + (size_t)(off + j) * (size_t)d + (size_t)off_dim;
                    float acc = 0.f;
                    for (int u = 0; u < hd; u++) acc += qr[u] * kr[u];
                    sr[j] = acc * scale;
                }
                softmax_row(sr, T);
            }
            for (int i = 0; i < T; i++) {
                const float *sr = f->scores + (size_t)i * (size_t)e->max_len;
                float *cr = f->ctx + (size_t)(off + i) * (size_t)d + (size_t)off_dim;
                for (int u = 0; u < hd; u++) cr[u] = 0.f;
                for (int j = 0; j < T; j++) {
                    float p = sr[j];
                    if (p == 0.f) continue;
                    const float *vr = f->v + (size_t)(off + j) * (size_t)d + (size_t)off_dim;
                    for (int u = 0; u < hd; u++) cr[u] += p * vr[u];
                }
            }
        }
    }

    snprintf(name, sizeof(name), "layers.%d.attn.out_proj.weight", layer);
    if (engine_linear(e, f->h, f->ctx, name, NULL, R, d, d, err, err_len) != 0) return -1;
    for (size_t i = 0; i < (size_t)R * (size_t)d; i++) f->x[i] += f->h[i];

    /* h = LN2(x); ff = GELU(h @ W1 + b1) @ W2 + b2; x += ff */
    memcpy(f->h, f->x, (size_t)R * (size_t)d * sizeof(float));
    snprintf(name, sizeof(name), "layers.%d.norm2.weight", layer);
    tensor_ptr(e, name, &w, NULL); const float *w2 = w;
    snprintf(name, sizeof(name), "layers.%d.norm2.bias", layer);
    tensor_ptr(e, name, &w, NULL); const float *b2 = w;
    layernorm(f->h, w2, b2, R, d);

    snprintf(name, sizeof(name), "layers.%d.ff.layers.0.bias", layer);
    tensor_ptr(e, name, &w, NULL); const float *b3 = w;
    snprintf(name, sizeof(name), "layers.%d.ff.layers.0.weight", layer);
    if (engine_linear(e, f->ff, f->h, name, b3, R, d, e->ffn_dim, err, err_len) != 0) return -1;
    gelu_erf_inplace(f->ff, R * e->ffn_dim);
    snprintf(name, sizeof(name), "layers.%d.ff.layers.3.bias", layer);
    tensor_ptr(e, name, &w, NULL); const float *b4 = w;
    snprintf(name, sizeof(name), "layers.%d.ff.layers.3.weight", layer);
    if (engine_linear(e, f->h, f->ff, name, b4, R, e->ffn_dim, d, err, err_len) != 0) return -1;
    for (size_t i = 0; i < (size_t)R * (size_t)d; i++) f->x[i] += f->h[i];
    return 0;
}

/* Shared epilogue: final LN, mean-pool per segment, L2-normalize, write rows
 * of `out` (n_seq × d_model). */
static void finalize(Engine *e, Fwd *f, const int *offs, const int *lengths, int n_seq,
                     float *out) {
    int d = e->d_model;

    const float *nw, *nb;
    tensor_ptr(e, "norm.weight", &nw, NULL);
    tensor_ptr(e, "norm.bias", &nb, NULL);
    layernorm(f->x, nw, nb, offs[n_seq - 1] + lengths[n_seq - 1], d);

    for (int s = 0; s < n_seq; s++) {
        int T = lengths[s], off = offs[s];
        float *dst = out + (size_t)s * (size_t)d;
        for (int j = 0; j < d; j++) dst[j] = 0.f;
        for (int i = 0; i < T; i++) {
            const float *xr = f->x + (size_t)(off + i) * (size_t)d;
            for (int j = 0; j < d; j++) dst[j] += xr[j];
        }
        float inv = 1.0f / (float)T;
        float norm = 0.f;
        for (int j = 0; j < d; j++) { dst[j] *= inv; norm += dst[j] * dst[j]; }
        norm = sqrtf(norm);
        float denom = norm > 1e-6f ? norm : 1e-6f;
        for (int j = 0; j < d; j++) dst[j] /= denom;
    }
}

/* Embed raw ids of each segment into f->x (concatenated rows). */
static void embed_ids(Engine *e, Fwd *f, const int32_t *ids, const int *offs, int n_seq,
                      const int *lengths) {
    int d = e->d_model;
    const float *tok_w, *pos_w;
    tensor_ptr(e, "token_embed.weight", &tok_w, NULL);
    tensor_ptr(e, "pos_embed.weight", &pos_w, NULL);
    for (int s = 0; s < n_seq; s++) {
        int T = lengths[s], off = offs[s];
        for (int i = 0; i < T; i++) {
            int32_t id = ids[i];
            const float *te = tok_w + (size_t)id * (size_t)d;
            const float *pe = pos_w + (size_t)i * (size_t)d;
            float *xr = f->x + (size_t)(off + i) * (size_t)d;
            for (int j = 0; j < d; j++) xr[j] = te[j] + pe[j];
        }
        ids += T;
    }
}

int engine_encode_ids(Engine *e, const int32_t *ids, size_t n, float *out, char *err, size_t err_len) {
    if (!e || !ids || !out) { if (err && err_len) snprintf(err, err_len, "bad arguments"); return -1; }
    if (n < 1 || n > (size_t)e->max_len) { if (err && err_len) snprintf(err, err_len, "sequence length out of range"); return -1; }
    const Artifact *a = e->a;
    (void)a;
    for (size_t i = 0; i < n; i++) {
        if (ids[i] < 0 || ids[i] >= a->vocab_size) { if (err && err_len) snprintf(err, err_len, "token id out of range"); return -1; }
    }

    Fwd *f = &e->base;
    int lengths[1] = { (int)n };
    int offs[1] = { 0 };
    embed_ids(e, f, ids, offs, 1, lengths);
    int R = (int)n;
    for (int l = 0; l < e->n_layers; l++) {
        if (layer_forward(e, f, l, offs, lengths, 1, R, err, err_len) != 0) return -1;
    }
    finalize(e, f, offs, lengths, 1, out);
    return 0;
}

#define BATCH_MAX_ROWS 8192

int engine_encode_ids_batch(Engine *e, const int32_t *ids, const int32_t *lengths,
                            size_t n_seq, float *out, char *err, size_t err_len) {
    if (!e || !ids || !lengths || !out) { if (err && err_len) snprintf(err, err_len, "bad arguments"); return -1; }
    if (n_seq < 1) { if (err && err_len) snprintf(err, err_len, "empty batch"); return -1; }

    const Artifact *a = e->a;
    (void)a;
    int R = 0;
    int offs[1024];
    if (n_seq > 1024) { if (err && err_len) snprintf(err, err_len, "batch too large (max 1024)"); return -1; }
    for (size_t s = 0; s < n_seq; s++) {
        if (lengths[s] < 1 || lengths[s] > e->max_len) { if (err && err_len) snprintf(err, err_len, "sequence length out of range"); return -1; }
        offs[s] = R;
        R += lengths[s];
    }
    if (R > BATCH_MAX_ROWS) { if (err && err_len) snprintf(err, err_len, "batch exceeds %d total rows", BATCH_MAX_ROWS); return -1; }

    for (size_t i = 0; i < (size_t)R; i++) {
        if (ids[i] < 0 || ids[i] >= a->vocab_size) { if (err && err_len) snprintf(err, err_len, "token id out of range"); return -1; }
    }

    Fwd temp;
    if (fwd_alloc(&temp, R, e->d_model, e->ffn_dim, e->max_len) != 0) {
        if (err && err_len) snprintf(err, err_len, "out of memory");
        return -1;
    }
    embed_ids(e, &temp, ids, offs, (int)n_seq, lengths);
    for (int l = 0; l < e->n_layers; l++) {
        if (layer_forward(e, &temp, l, offs, lengths, (int)n_seq, R, err, err_len) != 0) {
            fwd_free(&temp);
            return -1;
        }
    }
    finalize(e, &temp, offs, lengths, (int)n_seq, out);
    fwd_free(&temp);
    return 0;
}
