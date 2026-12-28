#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

#include "artifact.h"
#include "model.h"
#include "bpe.h"
#include "json.h"
#include "utf8.h"
#include "cache.h"
#include <time.h>
#include <sys/utsname.h>
#include <math.h>
#if defined(__APPLE__)
#include <sys/sysctl.h>
#endif

#define MIKROINFER_VERSION "0.1.0"

/*
 * mikroinfer — stdio JSONL protocol.
 *
 *   mikroinfer [--model DIR]     engine answers embed/peek; version always works
 *   {"op":"version"}             -> {"op":"version","version":"…"}
 *   {"op":"peek"}                -> model metadata + tensor count
 *   {"op":"tokenize","text":"…"} -> {"op":"tokenize","ids":[2,…,3]}
 *   {"op":"embed","ids":[2,…]}   -> {"op":"embed","vector":[…],"model":"…"}
 *   {"op":"embed","text":"…"}    -> same, with byte-level BPE encoding
 *   {"op":"embed","texts":[…]}   -> {"op":"embed","vectors":[[…],…],"model":"…"}
 *   {"op":"classify","text":"…"} -> {"op":"classify","archetype":"…","confidence":0.98,…}
 *                                   (only when the artifact ships a classify head)
 *
 * Model dir may also come from MIKROINFER_MODEL. Without a model dir, embed
 * and peek answer with an error object; version always works.
 */

typedef struct {
    char model_dir[4096];
    Artifact artifact;
    Engine *engine;
    int artifact_loaded;
    Cache cache;
    int cache_ready;
    int no_cache;
    /* classify head, cached lazily on first classify request */
    int classify_state;      /* 0 = unloaded, 1 = ready, -1 = unavailable */
    const float *classify_w; /* [C, d] F32, mmap'd */
    const float *classify_b; /* [C] F32 */
    int classify_classes;
    char classify_err[256];
} App;

static void emit(const char *s) { fputs(s, stdout); fputc('\n', stdout); }

static void emit_json_escaped(const char *s) {
    for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
        switch (*p) {
            case '"': fputs("\\\"", stdout); break;
            case '\\': fputs("\\\\", stdout); break;
            case '\n': fputs("\\n", stdout); break;
            case '\r': fputs("\\r", stdout); break;
            case '\t': fputs("\\t", stdout); break;
            default:
                if (*p < 0x20) printf("\\u%04x", *p);
                else putchar(*p);
        }
    }
}

static void emit_error(const char *msg) {
    fputs("{\"op\":\"error\",\"message\":\"", stdout);
    emit_json_escaped(msg);
    fputs("\"}\n", stdout);
}

static int app_load_engine(App *app, char *err, size_t err_len) {
    if (app->artifact_loaded) return app->engine ? 0 : -1;
    if (app->model_dir[0] == '\0') {
        snprintf(err, err_len, "no model configured (use --model DIR or MIKROINFER_MODEL)");
        return -1;
    }
    if (artifact_open(&app->artifact, app->model_dir, err, err_len) != 0) {
        app->artifact_loaded = 1; /* poisoned — don't retry every line */
        return -1;
    }
    app->artifact_loaded = 1;
    app->engine = engine_open(&app->artifact, err, err_len);
    if (app->engine && !app->no_cache) {
        cache_init(&app->cache, app->artifact.d_model);
        app->cache_ready = 1;
    }
    return app->engine ? 0 : -1;
}

static void op_version(void) {
    emit("{\"op\":\"version\",\"version\":\"" MIKROINFER_VERSION "\"}");
}

static void op_peek(App *app) {
    char err[256];
    if (app_load_engine(app, err, sizeof(err)) != 0) { emit_error(err); return; }
    fputs("{\"op\":\"peek\",\"model\":\"", stdout);
    emit_json_escaped(app->artifact.version);
    fputs("\",\"format\":\"mikroinfer\",\"formatVersion\":0,\"arch\":{\"family\":\"", stdout);
    emit_json_escaped(app->artifact.family);
    printf("\",\"d_model\":%d,\"n_layers\":%d,\"n_heads\":%d,\"max_len\":%d,\"vocab\":%d},"
           "\"tensors\":%zu",
           app->artifact.d_model, app->artifact.n_layers, app->artifact.n_heads,
           app->artifact.max_len, app->artifact.vocab_size,
           sft_count(app->artifact.weights));
    if (app->cache_ready) {
        size_t used = 0;
        for (int i = 0; i < MIKROINFER_CACHE_CAP; i++) {
            if (app->cache.entries[i].key != 0) used++;
        }
        printf(",\"cache\":{\"hits\":%llu,\"misses\":%llu,\"entries\":%zu,\"capacity\":%d}",
               (unsigned long long)app->cache.hits, (unsigned long long)app->cache.misses,
               used, MIKROINFER_CACHE_CAP);
    } else if (app->no_cache) {
        fputs(",\"cache\":\"disabled\"", stdout);
    }
    if (app->artifact.classify_n > 0) {
        fputs(",\"classify\":{\"labels\":[", stdout);
        for (int i = 0; i < app->artifact.classify_n; i++) {
            if (i) putchar(',');
            fputs("\"", stdout);
            emit_json_escaped(app->artifact.classify_labels[i]);
            fputs("\"", stdout);
        }
        fputs("]}", stdout);
    }
    fputs("}\n", stdout);
}

static void print_vector(const float *v, int n) {
    putchar('[');
    for (int i = 0; i < n; i++) {
        if (i) putchar(',');
        printf("%.9g", (double)v[i]);
    }
    putchar(']');
}

/* encode text → full <cls>..<sep> id sequence; returns count, -1 on error.
 * *out_ids is malloc'd with the artifact's max_len; caller frees. */
static int encode_text(App *app, const char *text, int32_t **out_ids, char *err, size_t err_len) {
    int32_t *ids = malloc((size_t)app->artifact.max_len * sizeof(int32_t));
    if (!ids) { snprintf(err, err_len, "out of memory"); return -1; }
    int n = bpe_encode(&app->artifact, text, ids, app->artifact.max_len);
    if (n < 0) { free(ids); snprintf(err, err_len, "tokenization failed"); return -1; }
    *out_ids = ids;
    return n;
}

/* parse an ids JSON array; *out_seq is malloc'd (*out_n entries), caller frees */
/* encode → optional cache lookup/store → fill `out` (d_model floats) */
static int embed_cached(App *app, const int32_t *seq, size_t n, uint64_t key,
                        float *out, char *err, size_t err_len) {
    if (key && app->cache_ready) {
        const float *hit = cache_lookup(&app->cache, key);
        if (hit) {
            memcpy(out, hit, (size_t)app->artifact.d_model * sizeof(float));
            return 0;
        }
    }
    if (engine_encode_ids(app->engine, seq, n, out, err, err_len) != 0) return -1;
    if (key && app->cache_ready) cache_store(&app->cache, key, out);
    return 0;
}

static int parse_ids_array(App *app, const Json *ids, int32_t **out_seq, size_t *out_n, char *err, size_t err_len) {
    size_t n = ids->n_kids;
    if (n < 1 || n > (size_t)app->artifact.max_len) { snprintf(err, err_len, "ids length out of range"); return -1; }
    int32_t *seq = malloc(n * sizeof(int32_t));
    if (!seq) { snprintf(err, err_len, "out of memory"); return -1; }
    for (size_t i = 0; i < n; i++) {
        const Json *e = json_at(ids, i);
        double dv = json_num(e, -1);
        if (!e || e->kind != JSON_NUM || dv < 0 || dv != (double)(int32_t)dv || (int32_t)dv >= app->artifact.vocab_size) {
            free(seq);
            snprintf(err, err_len, "token id out of range");
            return -1;
        }
        seq[i] = (int32_t)dv;
    }
    *out_seq = seq;
    *out_n = n;
    return 0;
}

static void emit_embed_response(App *app, const float *out) {
    fputs("{\"op\":\"embed\",\"vector\":", stdout);
    print_vector(out, app->artifact.d_model);
    fputs(",\"model\":\"", stdout);
    emit_json_escaped(app->artifact.version);
    fputs("\"}\n", stdout);
}

static void op_tokenize(App *app, const Json *req) {
    char err[256];
    if (app_load_engine(app, err, sizeof(err)) != 0) { emit_error(err); return; }
    const Json *text = json_get(req, "text");
    if (!json_is(text, JSON_STR)) { emit_error("tokenize requires \"text\""); return; }
    int32_t *ids = NULL;
    int n = encode_text(app, text->str, &ids, err, sizeof(err));
    if (n < 0) { emit_error(err); return; }
    fputs("{\"op\":\"tokenize\",\"ids\":[", stdout);
    for (int i = 0; i < n; i++) {
        if (i) putchar(',');
        printf("%d", ids[i]);
    }
    fputs("]}\n", stdout);
    free(ids);
}

static void embed_one(App *app, const int32_t *seq, size_t n, uint64_t key) {
    char err[256];
    float *out = malloc((size_t)app->artifact.d_model * sizeof(float));
    if (!out) { emit_error("out of memory"); return; }
    if (embed_cached(app, seq, n, key, out, err, sizeof(err)) != 0) {
        free(out);
        emit_error(err);
        return;
    }
    emit_embed_response(app, out);
    free(out);
}

static void op_embed(App *app, const Json *req) {
    char err[256];
    if (app_load_engine(app, err, sizeof(err)) != 0) { emit_error(err); return; }
    const Json *ids = json_get(req, "ids");
    const Json *text = json_get(req, "text");
    const Json *texts = json_get(req, "texts");

    if (ids && ids->kind == JSON_ARR) {
        int32_t *seq = NULL;
        size_t n;
        if (parse_ids_array(app, ids, &seq, &n, err, sizeof(err)) != 0) { emit_error(err); return; }
        uint64_t key = app->no_cache ? 0 : cache_key_ids(seq, n);
        embed_one(app, seq, n, key);
        free(seq);
        return;
    }
    if (json_is(text, JSON_STR)) {
        int32_t *seq = NULL;
        int n = encode_text(app, text->str, &seq, err, sizeof(err));
        if (n < 0) { emit_error(err); return; }
        uint64_t key = app->no_cache ? 0 : cache_key_text(text->str, strlen(text->str));
        embed_one(app, seq, (size_t)n, key);
        free(seq);
        return;
    }
    if (texts && texts->kind == JSON_ARR) {
        size_t nb = texts->n_kids;
        if (nb < 1 || nb > 1024) { emit_error("texts length out of range (1..1024)"); return; }
        size_t d = (size_t)app->artifact.d_model;
        float *vecs = malloc(nb * d * sizeof(float));
        char *have = calloc(nb, 1);
        if (!vecs || !have) { free(vecs); free(have); emit_error("out of memory"); return; }

        /* pass 1: serve cache hits, collect misses */
        size_t n_miss = 0;
        for (size_t i = 0; i < nb; i++) {
            const Json *t = json_at(texts, i);
            if (!json_is(t, JSON_STR)) continue;
            uint64_t key = app->no_cache ? 0 : cache_key_text(t->str, strlen(t->str));
            const float *hv = (key && app->cache_ready) ? cache_lookup(&app->cache, key) : NULL;
            if (hv) { memcpy(vecs + i * d, hv, d * sizeof(float)); have[i] = 1; }
            else n_miss++;
        }

        /* pass 2: encode all misses in one batched forward pass */
        if (n_miss) {
            int32_t *all_ids = malloc(n_miss * (size_t)app->artifact.max_len * sizeof(int32_t));
            int32_t *lens = malloc(n_miss * sizeof(int32_t));
            size_t *which = malloc(n_miss * sizeof(size_t));
            uint64_t *mkey = malloc(n_miss * sizeof(uint64_t));
            float *big = all_ids ? malloc(n_miss * d * sizeof(float)) : NULL;
            if (!all_ids || !lens || !which || !mkey || !big) {
                free(all_ids); free(lens); free(which); free(mkey); free(big);
                free(vecs); free(have);
                emit_error("out of memory");
                return;
            }
            size_t mi = 0, total_ids = 0;
            for (size_t i = 0; i < nb && all_ids && lens && which && mkey && big; i++) {
                if (have[i]) continue;
                const Json *t = json_at(texts, i);
                if (!json_is(t, JSON_STR)) continue; /* stays have[i]=0 → null */
                char one_err[256];
                int32_t *seq = NULL;
                int n = encode_text(app, t->str, &seq, one_err, sizeof(one_err));
                if (n < 0) { free(seq); continue; }
                memcpy(all_ids + total_ids, seq, (size_t)n * sizeof(int32_t));
                total_ids += (size_t)n;
                lens[mi] = n;
                which[mi] = i;
                mkey[mi] = app->no_cache ? 0 : cache_key_text(t->str, strlen(t->str));
                free(seq);
                mi++;
            }
            if (mi > 0) {
                char batch_err[256];
                if (engine_encode_ids_batch(app->engine, all_ids, lens, mi, big, batch_err, sizeof(batch_err)) == 0) {
                    for (size_t j = 0; j < mi; j++) {
                        memcpy(vecs + which[j] * d, big + j * d, d * sizeof(float));
                        have[which[j]] = 1;
                        if (mkey[j] && app->cache_ready) cache_store(&app->cache, mkey[j], big + j * d);
                    }
                }
            }
            free(all_ids); free(lens); free(which); free(mkey); free(big);
        }

        /* emit in input order; misses/failures emit null */
        fputs("{\"op\":\"embed\",\"vectors\":[", stdout);
        for (size_t i = 0; i < nb; i++) {
            if (i) putchar(',');
            if (have[i]) print_vector(vecs + i * d, (int)d);
            else fputs("null", stdout);
        }
        fputs("],\"model\":\"", stdout);
        emit_json_escaped(app->artifact.version);
        fputs("\"}\n", stdout);
        free(vecs);
        free(have);
        return;
    }
    emit_error("embed requires \"ids\", \"text\" or \"texts\"");
}

static int classify_load(App *app, char *err, size_t err_len) {
    if (app->classify_state == 1) return 0;
    if (app->classify_state == -1) { snprintf(err, err_len, "%s", app->classify_err); return -1; }
    app->classify_state = -1; /* poisoned until fully ready */
    const Artifact *a = &app->artifact;
    #define CLS_FAIL(msg) do { snprintf(app->classify_err, sizeof(app->classify_err), "%s", msg); snprintf(err, err_len, "%s", app->classify_err); return -1; } while (0)
    if (a->classify_n == 0) CLS_FAIL("model has no classify head");
    const SftTensor *w = sft_find(a->weights, "classify.head.weight");
    const SftTensor *b = sft_find(a->weights, "classify.head.bias");
    if (!w || !b) CLS_FAIL("artifact is missing classify.head.weight or classify.head.bias");
    if (w->dtype != SFT_DTYPE_F32 || w->ndim != 2) CLS_FAIL("classify.head.weight must be F32 with shape [C, d_model]");
    if ((int)w->shape[1] != a->d_model) CLS_FAIL("classify.head.weight inner dim does not match d_model");
    if ((int)w->shape[0] != a->classify_n) CLS_FAIL("classify.head.weight rows do not match classify.labels");
    if (b->dtype != SFT_DTYPE_F32 || b->ndim != 1 || (int)b->shape[0] != a->classify_n)
        CLS_FAIL("classify.head.bias must be F32 with shape [C]");
    app->classify_w = w->data;
    app->classify_b = b->data;
    app->classify_classes = a->classify_n;
    app->classify_state = 1;
    #undef CLS_FAIL
    return 0;
}

static void op_classify(App *app, const Json *req) {
    char err[256];
    if (app_load_engine(app, err, sizeof(err)) != 0) { emit_error(err); return; }
    const Json *text = json_get(req, "text");
    if (!json_is(text, JSON_STR)) { emit_error("classify requires \"text\""); return; }
    if (classify_load(app, err, sizeof(err)) != 0) { emit_error(err); return; }
    int32_t *seq = NULL;
    int n = encode_text(app, text->str, &seq, err, sizeof(err));
    if (n < 0) { emit_error(err); return; }
    float *vec = malloc((size_t)app->artifact.d_model * sizeof(float));
    if (!vec) { free(seq); emit_error("out of memory"); return; }
    if (engine_encode_ids(app->engine, seq, (size_t)n, vec, err, sizeof(err)) != 0) {
        free(seq); free(vec); emit_error(err); return;
    }
    free(seq);
    int C = app->classify_classes, d = app->artifact.d_model;
    float logits[ARTIFACT_MAX_CLASSIFY_LABELS];
    for (int i = 0; i < C; i++) {
        const float *row = app->classify_w + (size_t)i * (size_t)d;
        float acc = app->classify_b[i];
        for (int j = 0; j < d; j++) acc += row[j] * vec[j];
        logits[i] = acc;
    }
    float mx = logits[0];
    for (int i = 1; i < C; i++) if (logits[i] > mx) mx = logits[i];
    float sum = 0.0f;
    float probs[ARTIFACT_MAX_CLASSIFY_LABELS];
    for (int i = 0; i < C; i++) { probs[i] = expf(logits[i] - mx); sum += probs[i]; }
    int best = 0;
    for (int i = 0; i < C; i++) { probs[i] /= sum; if (probs[i] > probs[best]) best = i; }
    fputs("{\"op\":\"classify\",\"archetype\":\"", stdout);
    emit_json_escaped(app->artifact.classify_labels[best]);
    printf("\",\"confidence\":%.6f,\"probs\":{", (double)probs[best]);
    for (int i = 0; i < C; i++) {
        if (i) putchar(',');
        fputs("\"", stdout);
        emit_json_escaped(app->artifact.classify_labels[i]);
        fputs("\":", stdout);
        printf("%.6f", (double)probs[i]);
    }
    fputs("},\"model\":\"", stdout);
    emit_json_escaped(app->artifact.version);
    fputs("\"}\n", stdout);
    free(vec);
}

static void handle_line(App *app, const char *line, size_t len) {
    if (len == 0) return;
    Json *req = json_parse(line, len);
    if (!req) { emit_error("invalid JSON request"); return; }
    const Json *op = json_get(req, "op");
    const char *op_s = json_is(op, JSON_STR) ? op->str : NULL;
    if (!op_s) { emit_error("missing op"); json_free(req); return; }
    if (strcmp(op_s, "version") == 0) op_version();
    else if (strcmp(op_s, "peek") == 0) op_peek(app);
    else if (strcmp(op_s, "tokenize") == 0) op_tokenize(app, req);
    else if (strcmp(op_s, "embed") == 0) op_embed(app, req);
    else if (strcmp(op_s, "classify") == 0) op_classify(app, req);
    else emit_error("unknown op");
    json_free(req);
}

static double monotonic_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
}

static int cmp_double(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y ? 1 : 0;
}

/* Synthetic, deterministic corpus for receipt-style benchmarks: 64 distinct
 * ops-incident-like lines covering the vocabulary region we care about. */
static void bench_line(char *buf, size_t n, int i) {
    static const char *kinds[] = { "WARN", "ERROR", "INFO", "DEBUG" };
    static const char *services[] = { "observability", "sites.web", "identity.auth",
                                      "releases", "tls", "ingress.edge", "storage.db" };
    snprintf(buf, n,
             "2026-12-27T07:%02d:12Z [%s] %s: aggregate count=%d window=%dms host=node-%d rc=%d",
             i % 60, kinds[i % 4], services[i % 7], 1000 + i * 37, 50 + (i * 13) % 900, i, i % 3);
}

static int run_bench(App *app, int runs, int as_json) {
    char err[256];
    if (app_load_engine(app, err, sizeof(err)) != 0) { emit_error(err); return 2; }
    int d = app->artifact.d_model;

    enum { POOL = 64 };
    char lines[POOL][256];
    for (int i = 0; i < POOL; i++) bench_line(lines[i], sizeof(lines[0]), i);

    /* phase 1: cache effectiveness on a repetitive synthetic digest */
    for (int round = 0; round < 3; round++) {
        for (int i = 0; i < POOL; i++) {
            int32_t *seq = NULL;
            char e2[256];
            int n = encode_text(app, lines[i], &seq, e2, sizeof(e2));
            float *out = malloc((size_t)d * sizeof(float));
            if (out) {
                embed_cached(app, seq, (size_t)n, cache_key_text(lines[i], strlen(lines[i])),
                             out, e2, sizeof(e2));
                free(out);
            }
            free(seq);
        }
    }
    uint64_t hits = app->cache.hits, misses = app->cache.misses;
    /* phase 2+3 are model-bound: bypass cache so latencies are not cache hits */
    app->no_cache = 1;

    /* phase 2: single-embed latency percentiles (cache bypassed) */
    double *times = malloc((size_t)runs * sizeof(double));
    if (!times) { emit_error("out of memory"); return 2; }
    for (int i = 0; i < runs; i++) {
        int32_t *seq = NULL;
        char e2[256];
        int n = encode_text(app, lines[i % POOL], &seq, e2, sizeof(e2));
        float *out = malloc((size_t)d * sizeof(float));
        double t0 = monotonic_ms();
        engine_encode_ids(app->engine, seq, (size_t)n, out, e2, sizeof(e2));
        times[i] = monotonic_ms() - t0;
        free(out);
        free(seq);
    }
    qsort(times, (size_t)runs, sizeof(double), cmp_double);
    double p50 = times[(size_t)((runs - 1) * 0.50)];
    double p95 = times[(size_t)((runs - 1) * 0.95)];
    double p99 = times[(size_t)((runs - 1) * 0.99)];
    double mx = times[runs - 1];
    free(times);

    /* phase 3: batch of 64, cache bypassed */
    int32_t *all_ids = malloc((size_t)POOL * (size_t)app->artifact.max_len * sizeof(int32_t));
    int32_t *lens = malloc(POOL * sizeof(int32_t));
    size_t total = 0;
    float *vecs = malloc((size_t)POOL * (size_t)d * sizeof(float));
    if (!all_ids || !lens || !vecs) { emit_error("out of memory"); free(all_ids); free(lens); free(vecs); return 2; }
    for (int i = 0; i < POOL; i++) {
        int32_t *seq = NULL;
        char e2[256];
        int n = encode_text(app, lines[i], &seq, e2, sizeof(e2));
        memcpy(all_ids + total, seq, (size_t)n * sizeof(int32_t));
        total += (size_t)n;
        lens[i] = n;
        free(seq);
    }
    double t0 = monotonic_ms();
    char e3[256];
    if (engine_encode_ids_batch(app->engine, all_ids, lens, POOL, vecs, e3, sizeof(e3)) != 0) {
        emit_error(e3);
        free(all_ids); free(lens); free(vecs);
        return 2;
    }
    double batch_ms = monotonic_ms() - t0;
    free(all_ids); free(lens); free(vecs);

    /* platform */
    struct utsname un;
    char platform[256] = "unknown";
    char chip[256] = "unknown";
    if (uname(&un) == 0) {
        snprintf(platform, sizeof(platform), "%s %s %s", un.sysname, un.release, un.machine);
    }
#if defined(__APPLE__)
    size_t n = sizeof(chip);
    if (sysctlbyname("machdep.cpu.brand_string", chip, &n, NULL, 0) != 0) {
        snprintf(chip, sizeof(chip), "%s", platform);
    }
#else
    snprintf(chip, sizeof(chip), "%s", platform);
#endif

    if (as_json) {
        printf("{\"op\":\"bench\",\"tool\":\"mikroinfer\",\"version\":\"%s\","
               "\"platform\":\"%s\",\"chip\":\"%s\",\"threads\":1,"
               "\"model\":\"%s\",\"formatVersion\":0,\"quantization\":\"%s\","
               "\"int8_kernel\":\"%s\",\"runs\":%d,"
               "\"single\":{\"p50_ms\":%.3f,\"p95_ms\":%.3f,\"p99_ms\":%.3f,\"max_ms\":%.3f},"
               "\"batch64\":{\"total_ms\":%.3f,\"per_encode_ms\":%.4f},"
               "\"cache\":{\"hits\":%llu,\"misses\":%llu,\"hit_rate\":%.4f,\"capacity\":%d}}\n",
               MIKROINFER_VERSION, platform, chip,
               app->artifact.version,
               app->artifact.quantization_int8 ? "int8-per-row" : "f32",
               engine_int8_kernel_available() ? "arm64-dotprod" : "none",
               runs, p50, p95, p99, mx, batch_ms, batch_ms / POOL,
               (unsigned long long)hits, (unsigned long long)misses,
               (hits + misses) ? (double)hits / (double)(hits + misses) : 0.0,
               MIKROINFER_CACHE_CAP);
    } else {
        printf("mikroinfer %s bench — %s (%s)\n", MIKROINFER_VERSION, chip, platform);
        printf("model: %s  quantization: %s  int8_kernel: %s  threads: 1\n",
               app->artifact.version,
               app->artifact.quantization_int8 ? "int8-per-row" : "f32",
               engine_int8_kernel_available() ? "arm64-dotprod" : "none");
        printf("single (n=%d): p50 %.3f ms  p95 %.3f  p99 %.3f  max %.3f\n", runs, p50, p95, p99, mx);
        printf("batch of 64:   %.3f ms total (%.4f ms/encode)\n", batch_ms, batch_ms / POOL);
        printf("cache: hits %llu misses %llu hit-rate %.1f%%\n",
               (unsigned long long)hits, (unsigned long long)misses,
               (hits + misses) ? 100.0 * (double)hits / (double)(hits + misses) : 0.0);
    }
    return 0;
}

int main(int argc, char **argv) {
    App app;
    memset(&app, 0, sizeof(app));
    int bench_requested = 0, bench_runs = 200, bench_json = 0;
    const char *env_model = getenv("MIKROINFER_MODEL");
    if (env_model && *env_model) snprintf(app.model_dir, sizeof(app.model_dir), "%s", env_model);

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--version") == 0) {
            printf("mikroinfer %s\n", MIKROINFER_VERSION);
            return 0;
        }
        if (strcmp(argv[i], "--help") == 0 || strcmp(argv[i], "-h") == 0) {
            printf("mikroinfer %s — zero-dependency inference engine\n", MIKROINFER_VERSION);
            printf("stdio JSONL protocol; one request per line, one response per line.\n");
            printf("usage: mikroinfer [--model DIR] [--no-cache] [--bench[=N]] [--json]   (or MIKROINFER_MODEL=DIR)\n");
            return 0;
        }
        if (strcmp(argv[i], "--model") == 0 && i + 1 < argc) {
            snprintf(app.model_dir, sizeof(app.model_dir), "%s", argv[++i]);
            continue;
        }
        if (strcmp(argv[i], "--no-cache") == 0) {
            app.no_cache = 1;
            continue;
        }
        if (strncmp(argv[i], "--bench", 7) == 0) {
            bench_requested = 1;
            if (argv[i][7] == '=') { int r = atoi(argv[i] + 8); if (r > 0) bench_runs = r; }
            continue;
        }
        if (strcmp(argv[i], "--json") == 0) {
            bench_json = 1;
            continue;
        }
        fprintf(stderr, "unknown argument: %s\n", argv[i]);
        return 2;
    }

    if (bench_requested) {
        int rc = run_bench(&app, bench_runs, bench_json);
        if (app.cache_ready) cache_destroy(&app.cache);
        if (app.engine) engine_close(app.engine);
        if (app.artifact_loaded) artifact_close(&app.artifact);
        return rc;
    }

    char line[16384];
    while (fgets(line, sizeof(line), stdin)) {
        size_t len = strlen(line);
        while (len > 0 && (line[len - 1] == '\n' || line[len - 1] == '\r')) line[--len] = '\0';
        handle_line(&app, line, len);
        fflush(stdout);
    }
    if (app.cache_ready) cache_destroy(&app.cache);
    if (app.engine) engine_close(app.engine);
    if (app.artifact_loaded) artifact_close(&app.artifact);
    return 0;
}
