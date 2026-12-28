#include "sft.h"
#include "json.h"

#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/stat.h>

#define SFT_MAX_HEADER (64u * 1024u * 1024u) /* real headers are ~12 KB */
#define SFT_MAX_DIMS 8

struct SftFile {
    int fd;
    const unsigned char *map;  /* whole file, read-only */
    size_t map_len;
    int mapped;                /* 1 if mmap, 0 if heap copy fallback */
    Json *header;              /* owns tensor names */
    SftTensor *tensors;
    size_t n_tensors;
};

static void fail(char *err, size_t err_len, const char *msg) {
    if (err && err_len) {
        snprintf(err, err_len, "%s", msg);
    }
}

static uint64_t le64(const unsigned char *p) {
    uint64_t v = 0;
    for (int i = 7; i >= 0; i--) v = (v << 8) | p[i];
    return v;
}

/* Interval overlap check over tensor byte ranges. */
typedef struct { int64_t lo, hi; const char *name; } Span;
static int span_cmp(const void *a, const void *b) {
    const Span *x = a, *y = b;
    if (x->lo < y->lo) return -1;
    if (x->lo > y->lo) return 1;
    return 0;
}

SftFile *sft_open(const char *path, char *err, size_t err_len) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) { fail(err, err_len, "open failed"); return NULL; }
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < 16) {
        fail(err, err_len, "not a safetensors file (too small)");
        close(fd);
        return NULL;
    }
    size_t file_size = (size_t)st.st_size;

    SftFile *f = calloc(1, sizeof(*f));
    if (!f) { fail(err, err_len, "out of memory"); close(fd); return NULL; }
    f->fd = -1;

#if defined(__unix__) || defined(__APPLE__)
    void *m = mmap(NULL, file_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (m != MAP_FAILED) {
        f->map = m;
        f->mapped = 1;
#if defined(MADV_WILLNEED)
        madvise((void *)m, file_size, MADV_WILLNEED);
#endif
    }
#endif
    if (!f->map) {
        unsigned char *buf = malloc(file_size);
        if (!buf) { fail(err, err_len, "out of memory"); close(fd); free(f); return NULL; }
        size_t off = 0;
        while (off < file_size) {
            ssize_t r = pread(fd, buf + off, file_size - off, (off_t)off);
            if (r <= 0) { fail(err, err_len, "read failed"); free(buf); close(fd); free(f); return NULL; }
            off += (size_t)r;
        }
        f->map = buf;
        f->mapped = 0;
    }
    f->map_len = file_size;
    f->fd = fd; /* keep for symmetry; mmap survives close but we keep it simple */

    uint64_t header_len = le64(f->map);
    if (header_len > SFT_MAX_HEADER || 8 + header_len > file_size) {
        fail(err, err_len, "header length out of bounds");
        sft_close(f);
        return NULL;
    }
    size_t data_base = 8 + (size_t)header_len;
    size_t data_size = file_size - data_base;

    f->header = json_parse((const char *)f->map + 8, (size_t)header_len);
    if (!f->header || f->header->kind != JSON_OBJ) {
        fail(err, err_len, "header is not a JSON object");
        sft_close(f);
        return NULL;
    }

    /* First pass: count tensors; validate dtypes/shapes/offsets. */
    size_t n = 0;
    for (size_t i = 0; i < f->header->n_kids; i++) {
        if (strcmp(f->header->keys[i], "__metadata__") == 0) continue;
        n++;
    }
    if (n == 0) { fail(err, err_len, "no tensors"); sft_close(f); return NULL; }
    f->tensors = calloc(n, sizeof(SftTensor));
    if (!f->tensors) { fail(err, err_len, "out of memory"); sft_close(f); return NULL; }

    Span *spans = malloc(n * sizeof(Span));
    if (!spans) { fail(err, err_len, "out of memory"); sft_close(f); return NULL; }

    size_t ti = 0, max_end = 0;
    int ok = 1;
    for (size_t i = 0; i < f->header->n_kids && ok; i++) {
        const char *name = f->header->keys[i];
        if (strcmp(name, "__metadata__") == 0) continue;
        const Json *t = &f->header->kids[i];
        if (t->kind != JSON_OBJ) { fail(err, err_len, "tensor entry not an object"); ok = 0; break; }
        const Json *dtypej = json_get(t, "dtype");
        const Json *shape = json_get(t, "shape");
        const Json *offsets = json_get(t, "data_offsets");
        int dtype = 0;
        uint64_t elem = 0;
        if (json_is(dtypej, JSON_STR)) {
            if (strcmp(dtypej->str, "F32") == 0) { dtype = SFT_DTYPE_F32; elem = 4; }
            else if (strcmp(dtypej->str, "I8") == 0) { dtype = SFT_DTYPE_I8; elem = 1; }
        }
        if (!dtype) {
            fail(err, err_len, "unsupported dtype (F32 and I8 only)"); ok = 0; break;
        }
        size_t ndim = json_len(shape);
        if (ndim == 0 || ndim > SFT_MAX_DIMS) {
            fail(err, err_len, "tensor rank out of range"); ok = 0; break;
        }
        int64_t numel = 1;
        int64_t dims[SFT_MAX_DIMS];
        int derr = 0;
        for (size_t d = 0; d < ndim; d++) {
            const Json *dim = json_at(shape, d);
            double dv = json_num(dim, -1.0);
            if (!dim || dim->kind != JSON_NUM || dv < 0 || dv > 2147483647.0
                || dv != (double)(int64_t)dv) {
                fail(err, err_len, "tensor shape dims must be small non-negative integers"); derr = 1; break;
            }
            dims[d] = (int64_t)dv;
            /* bail before int64 overflow: numel can never exceed file capacity */
            if (dims[d] > 0 && numel > (int64_t)(data_size / elem) / dims[d]) {
                fail(err, err_len, "tensor numel exceeds file capacity"); derr = 1; break;
            }
            numel *= dims[d];
        }
        if (derr) { ok = 0; break; }
        if (json_len(offsets) != 2) { fail(err, err_len, "data_offsets must have 2 elements"); ok = 0; break; }
        const Json *ob = json_at(offsets, 0), *oe = json_at(offsets, 1);
        double bv = json_num(ob, -1.0), ev = json_num(oe, -1.0);
        if (!ob || !oe || ob->kind != JSON_NUM || oe->kind != JSON_NUM
            || bv < 0 || ev < bv || ev > (double)data_size
            || bv != (double)(uint64_t)bv || ev != (double)(uint64_t)ev) {
            fail(err, err_len, "data_offsets out of bounds"); ok = 0; break;
        }
        uint64_t begin = (uint64_t)bv, end = (uint64_t)ev;
        if (end - begin != (uint64_t)numel * elem) {
            fail(err, err_len, "data_offsets span != numel * element size"); ok = 0; break;
        }
        SftTensor *st = &f->tensors[ti];
        st->name = name;
        st->ndim = (int)ndim;
        memcpy(st->shape, dims, sizeof(dims));
        st->dtype = dtype;
        st->numel = numel;
        st->data = (const float *)(const void *)(f->map + data_base + begin);
        spans[ti].lo = (int64_t)begin;
        spans[ti].hi = (int64_t)end;
        spans[ti].name = name;
        if ((size_t)end > max_end) max_end = (size_t)end;
        ti++;
    }
    if (ok && max_end != data_size) {
        fail(err, err_len, "spec violation: max(data_offsets[1]) != file data size");
        ok = 0;
    }
    if (ok) {
        qsort(spans, ti, sizeof(Span), span_cmp);
        for (size_t i = 1; i < ti; i++) {
            if (spans[i].lo < spans[i - 1].hi) {
                fail(err, err_len, "tensor byte ranges overlap");
                ok = 0;
                break;
            }
        }
    }
    free(spans);
    if (!ok) { sft_close(f); return NULL; }
    f->n_tensors = ti;
    return f;
}

const SftTensor *sft_find(const SftFile *f, const char *name) {
    if (!f) return NULL;
    for (size_t i = 0; i < f->n_tensors; i++) {
        if (strcmp(f->tensors[i].name, name) == 0) return &f->tensors[i];
    }
    return NULL;
}

const SftTensor *sft_tensor(const SftFile *f, size_t i) {
    if (!f || i >= f->n_tensors) return NULL;
    return &f->tensors[i];
}

const int8_t *sft_tensor_i8(const SftTensor *t) {
    if (!t || t->dtype != SFT_DTYPE_I8) return NULL;
    return (const int8_t *)(const void *)t->data;
}

size_t sft_count(const SftFile *f) {
    return f ? f->n_tensors : 0;
}

void sft_close(SftFile *f) {
    if (!f) return;
    if (f->map) {
        if (f->mapped) munmap((void *)f->map, f->map_len);
        else free((void *)f->map);
    }
    if (f->fd >= 0) close(f->fd);
    json_free(f->header);
    free(f->tensors);
    free(f);
}
