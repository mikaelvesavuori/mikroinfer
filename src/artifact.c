#include "artifact.h"
#include "json.h"

#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/stat.h>
#include <errno.h>

#define ARTIFACT_MAX_JSON (32u * 1024u * 1024u) /* model.json ~14 KB, vocab/merges small */

static void fail(char *err, size_t err_len, const char *msg) {
    if (err && err_len) snprintf(err, err_len, "%s", msg);
}

/* read whole file; caller frees. NULL on error. */
static char *read_file(const char *path, size_t *out_len) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) return NULL;
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size <= 0 || (uint64_t)st.st_size > ARTIFACT_MAX_JSON) {
        close(fd);
        return NULL;
    }
    size_t size = (size_t)st.st_size;
    char *buf = malloc(size + 1);
    if (!buf) { close(fd); return NULL; }
    size_t off = 0;
    while (off < size) {
        ssize_t r = pread(fd, buf + off, size - off, (off_t)off);
        if (r <= 0) { free(buf); close(fd); return NULL; }
        off += (size_t)r;
    }
    close(fd);
    buf[size] = '\0';
    *out_len = size;
    return buf;
}

static size_t pow2_ceil(size_t n) {
    size_t p = 16;
    while (p < n) p <<= 1;
    return p;
}

static uint64_t fnv1a(const char *s, size_t n) {
    uint64_t h = 1469598103934665603ULL;
    for (size_t i = 0; i < n; i++) {
        h ^= (unsigned char)s[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static Json *parse_json_file(const char *path, char *err, size_t err_len, const char *what) {
    size_t len = 0;
    char *buf = read_file(path, &len);
    if (!buf) { fail(err, err_len, what); return NULL; }
    Json *v = json_parse(buf, len);
    free(buf);
    if (!v) { fail(err, err_len, what); return NULL; }
    return v;
}

static int load_model_json(Artifact *a, const char *path, char *err, size_t err_len) {
    Json *v = parse_json_file(path, err, err_len, "model.json unreadable or invalid JSON");
    if (!v) return -1;
    int rc = -1;
    const Json *format = json_get(v, "format");
    const Json *fv = json_get(v, "formatVersion");
    const Json *arch = json_get(v, "arch");
    if (!json_is(format, JSON_STR) || strcmp(format->str, "mikroinfer") != 0) {
        fail(err, err_len, "model.json: format != mikroinfer");
        goto out;
    }
    if (json_num(fv, -1) != 0) {
        fail(err, err_len, "model.json: unsupported formatVersion");
        goto out;
    }
    if (!arch || arch->kind != JSON_OBJ) {
        fail(err, err_len, "model.json: missing arch");
        goto out;
    }
    int d_model = (int)json_num(json_get(arch, "d_model"), 0);
    int n_layers = (int)json_num(json_get(arch, "n_layers"), 0);
    int n_heads = (int)json_num(json_get(arch, "n_heads"), 0);
    int max_len = (int)json_num(json_get(arch, "max_len"), 0);
    int vocab = (int)json_num(json_get(arch, "vocab"), 0);
    if (d_model <= 0 || n_layers <= 0 || n_heads <= 0 || max_len <= 0 || vocab <= 0) {
        fail(err, err_len, "model.json: arch fields must be positive integers");
        goto out;
    }
    if (d_model % n_heads != 0) {
        fail(err, err_len, "model.json: d_model not divisible by n_heads");
        goto out;
    }
    const Json *family = json_get(arch, "family");
    const Json *version = json_get(v, "version");
    a->d_model = d_model;
    a->n_layers = n_layers;
    a->n_heads = n_heads;
    a->max_len = max_len;
    a->vocab_size = vocab;
    snprintf(a->family, sizeof(a->family), "%s", json_is(family, JSON_STR) ? family->str : "unknown");
    snprintf(a->version, sizeof(a->version), "%s", json_is(version, JSON_STR) ? version->str : "unknown");
    const Json *cls = json_get(v, "classify");
    if (cls && cls->kind == JSON_OBJ) {
        const Json *labels = json_get(cls, "labels");
        if (!labels || labels->kind != JSON_ARR || labels->n_kids < 2 || labels->n_kids > ARTIFACT_MAX_CLASSIFY_LABELS) {
            fail(err, err_len, "classify.labels must be an array of 2..16 strings");
            goto out;
        }
        for (size_t i = 0; i < labels->n_kids; i++) {
            const Json *e = json_at(labels, i);
            if (!json_is(e, JSON_STR) || e->str[0] == '\0') {
                fail(err, err_len, "classify.labels entries must be non-empty strings");
                goto out;
            }
            snprintf(a->classify_labels[i], sizeof(a->classify_labels[0]), "%s", e->str);
        }
        a->classify_n = (int)labels->n_kids;
    }
    const Json *quant = json_get(v, "quantization");
    if (quant && quant->kind == JSON_OBJ) {
        const Json *qs = json_get(quant, "scheme");
        if (json_is(qs, JSON_STR) && strcmp(qs->str, "int8-per-row") == 0) {
            a->quantization_int8 = 1;
        } else {
            fail(err, err_len, "model.json: unsupported quantization scheme");
            goto out;
        }
    }
    rc = 0;
out:
    json_free(v);
    return rc;
}

static int load_vocab(Artifact *a, const char *path, char *err, size_t err_len) {
    Json *v = parse_json_file(path, err, err_len, "vocab.json unreadable or invalid JSON");
    if (!v) return -1;
    if (v->kind != JSON_OBJ) { fail(err, err_len, "vocab.json must be an object"); json_free(v); return -1; }
    a->id_to_token = calloc((size_t)a->vocab_size, sizeof(char *));
    a->vocab_cap = pow2_ceil((size_t)a->vocab_size * 2);
    a->vocab_slots = calloc(a->vocab_cap, sizeof(int32_t));
    if (!a->id_to_token || !a->vocab_slots) { fail(err, err_len, "out of memory"); json_free(v); return -1; }

    int rc = -1;
    for (size_t i = 0; i < v->n_kids; i++) {
        const char *tok = v->keys[i];
        const Json *idj = &v->kids[i];
        double dv = json_num(idj, -1);
        if (idj->kind != JSON_NUM || dv < 0 || dv != (double)(int64_t)dv || (int64_t)dv >= a->vocab_size) {
            fail(err, err_len, "vocab.json: id out of range");
            goto out;
        }
        int32_t id = (int32_t)dv;
        if (a->id_to_token[id]) { fail(err, err_len, "vocab.json: duplicate id"); goto out; }
        a->id_to_token[id] = malloc(strlen(tok) + 1);
        if (!a->id_to_token[id]) { fail(err, err_len, "out of memory"); goto out; }
        strcpy(a->id_to_token[id], tok);
        size_t h = fnv1a(tok, strlen(tok)) & (a->vocab_cap - 1);
        while (a->vocab_slots[h] != 0) h = (h + 1) & (a->vocab_cap - 1);
        a->vocab_slots[h] = id + 1;
    }
    for (int i = 0; i < a->vocab_size; i++) {
        if (!a->id_to_token[i]) { fail(err, err_len, "vocab.json: missing id (sparse vocab not supported)"); goto out; }
    }
    rc = 0;
out:
    json_free(v);
    return rc;
}

static int load_merges(Artifact *a, const char *path, char *err, size_t err_len) {
    Json *v = parse_json_file(path, err, err_len, "merges.json unreadable or invalid JSON");
    if (!v) return -1;
    if (v->kind != JSON_ARR) { fail(err, err_len, "merges.json must be an array"); json_free(v); return -1; }
    size_t n = v->n_kids;
    a->merge_cap = pow2_ceil(n * 2 + 16);
    a->merge_keys = calloc(a->merge_cap, sizeof(uint64_t));
    a->merge_vals = calloc(a->merge_cap, sizeof(uint32_t));
    if (!a->merge_keys || !a->merge_vals) { fail(err, err_len, "out of memory"); json_free(v); return -1; }

    int rc = -1;
    for (size_t i = 0; i < n; i++) {
        const Json *pair = json_at(v, i);
        const Json *ls, *rs;
        if (!pair || pair->kind != JSON_ARR || pair->n_kids != 2) { fail(err, err_len, "merges.json: entry is not a pair"); goto out; }
        ls = json_at(pair, 0);
        rs = json_at(pair, 1);
        int32_t lid = -1, rid = -1;
        if (!json_is(ls, JSON_STR) || !json_is(rs, JSON_STR)
            || !artifact_token_id(a, ls->str, &lid) || !artifact_token_id(a, rs->str, &rid)) {
            fail(err, err_len, "merges.json: token not in vocab");
            goto out;
        }
        uint64_t key = ((uint64_t)(uint32_t)lid << 32) | (uint32_t)rid;
        size_t h = (key * 1099511628211ULL + 1469598103934665603ULL) & (a->merge_cap - 1);
        while (a->merge_vals[h] != 0) {
            if (a->merge_keys[h] == key) { fail(err, err_len, "merges.json: duplicate pair"); goto out; }
            h = (h + 1) & (a->merge_cap - 1);
        }
        a->merge_keys[h] = key;
        a->merge_vals[h] = (uint32_t)i + 1;
    }
    rc = 0;
out:
    json_free(v);
    return rc;
}

/* When int8-per-row is declared, every I8 tensor must carry a matching F32
 * "<name>_scale" of shape [rows, 1] with rows == the tensor's first dim. */
static int validate_quantization(const Artifact *a, char *err, size_t err_len) {
    char sname[160];
    for (size_t i = 0; i < sft_count(a->weights); i++) {
        const SftTensor *t = sft_tensor(a->weights, i);
        if (!t || t->dtype != SFT_DTYPE_I8) continue;
        snprintf(sname, sizeof(sname), "%s_scale", t->name);
        const SftTensor *st = sft_find(a->weights, sname);
        if (!st || st->dtype != SFT_DTYPE_F32) {
            fail(err, err_len, "quantization: missing F32 scale tensor for an I8 weight");
            return -1;
        }
        if (st->ndim != 2 || st->shape[0] != t->shape[0] || st->shape[1] != 1) {
            fail(err, err_len, "quantization: scale tensor must be F32 [rows, 1] matching its I8 weight");
            return -1;
        }
    }
    return 0;
}

int artifact_open(Artifact *a, const char *dir, char *err, size_t err_len) {
    memset(a, 0, sizeof(*a));
    char path[4096];
    #define PATH_JOIN(out, name) do { \
        size_t n = snprintf(out, sizeof(out), "%s/%s", dir, name); \
        if (n >= sizeof(out)) { fail(err, err_len, "path too long"); goto fail_open; } \
    } while (0)

    PATH_JOIN(path, "model.json");
    if (load_model_json(a, path, err, err_len) != 0) goto fail_open;

    PATH_JOIN(path, "model.safetensors");
    a->weights = sft_open(path, err, err_len);
    if (!a->weights) goto fail_open;

    if (a->quantization_int8 && validate_quantization(a, err, err_len) != 0) goto fail_open;

    PATH_JOIN(path, "vocab.json");
    if (load_vocab(a, path, err, err_len) != 0) goto fail_open;

    PATH_JOIN(path, "merges.json");
    if (load_merges(a, path, err, err_len) != 0) goto fail_open;

    #undef PATH_JOIN
    return 0;

fail_open:
    artifact_close(a);
    return -1;
}

void artifact_close(Artifact *a) {
    if (!a) return;
    sft_close(a->weights);
    if (a->id_to_token) {
        for (int i = 0; i < a->vocab_size; i++) free(a->id_to_token[i]);
        free(a->id_to_token);
    }
    free(a->vocab_slots);
    free(a->merge_keys);
    free(a->merge_vals);
    memset(a, 0, sizeof(*a));
}

int artifact_token_id(const Artifact *a, const char *token, int32_t *id_out) {
    if (!a || !token || !a->vocab_slots) return 0;
    size_t h = fnv1a(token, strlen(token)) & (a->vocab_cap - 1);
    for (size_t probe = 0; probe < a->vocab_cap; probe++) {
        int32_t slot = a->vocab_slots[h];
        if (slot == 0) return 0;
        int32_t id = slot - 1;
        if (strcmp(a->id_to_token[id], token) == 0) { *id_out = id; return 1; }
        h = (h + 1) & (a->vocab_cap - 1);
    }
    return 0;
}

int artifact_merge_rank(const Artifact *a, uint32_t left, uint32_t right, uint32_t *rank_out) {
    if (!a || !a->merge_vals) return 0;
    uint64_t key = ((uint64_t)left << 32) | right;
    size_t h = (key * 1099511628211ULL + 1469598103934665603ULL) & (a->merge_cap - 1);
    for (size_t probe = 0; probe < a->merge_cap; probe++) {
        uint32_t v = a->merge_vals[h];
        if (v == 0) return 0;
        if (a->merge_keys[h] == key) { *rank_out = v - 1; return 1; }
        h = (h + 1) & (a->merge_cap - 1);
    }
    return 0;
}
