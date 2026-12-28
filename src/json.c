#include "json.h"
#include "utf8.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <errno.h>

typedef struct {
    const char *cur, *end;
    int depth;
} P;

static void skip_ws(P *p) {
    while (p->cur < p->end) {
        char c = *p->cur;
        if (c == ' ' || c == '\t' || c == '\n' || c == '\r') p->cur++;
        else break;
    }
}

static Json *new_node(JsonKind k) {
    Json *v = malloc(sizeof(Json));
    if (v) {
        memset(v, 0, sizeof(*v));
        v->kind = k;
    }
    return v;
}

static int kids_push(Json *parent, Json *child, char *key) {
    if (parent->n_kids == parent->cap_kids) {
        size_t cap = parent->cap_kids ? parent->cap_kids * 2 : 8;
        Json *nk = realloc(parent->kids, cap * sizeof(Json));
        if (!nk) return -1;
        parent->kids = nk;
        if (parent->kind == JSON_OBJ) {
            char **nkeys = realloc(parent->keys, cap * sizeof(char *));
            if (!nkeys) return -1;
            parent->keys = nkeys;
        }
        parent->cap_kids = cap;
    }
    parent->kids[parent->n_kids] = *child;
    free(child);
    if (parent->kind == JSON_OBJ) parent->keys[parent->n_kids] = key;
    parent->n_kids++;
    return 0;
}

static int hex4(P *p, unsigned *out) {
    if (p->end - p->cur < 4) return -1;
    unsigned v = 0;
    for (int i = 0; i < 4; i++) {
        char c = *p->cur++;
        v <<= 4;
        if (c >= '0' && c <= '9') v |= (unsigned)(c - '0');
        else if (c >= 'a' && c <= 'f') v |= (unsigned)(c - 'a' + 10);
        else if (c >= 'A' && c <= 'F') v |= (unsigned)(c - 'A' + 10);
        else return -1;
    }
    *out = v;
    return 0;
}

static int utf8_next(P *p, unsigned char first, unsigned *cp, char enc[5], size_t *enc_len);
static char *parse_string_raw(P *p) {
    /* p->cur at opening quote */
    p->cur++;
    size_t cap = 16, n = 0;
    char *buf = malloc(cap);
    if (!buf) return NULL;
    while (p->cur < p->end) {
        unsigned char c = (unsigned char)*p->cur++;
        if (c == '"') { buf[n] = '\0'; return buf; }
        if (c < 0x20) goto fail; /* raw control char in string */
        char enc[5];
        size_t enc_len = 0;
        if (c == '\\') {
            if (p->cur >= p->end) goto fail;
            char esc = *p->cur++;
            switch (esc) {
                case '"': enc[0] = '"'; enc_len = 1; break;
                case '\\': enc[0] = '\\'; enc_len = 1; break;
                case '/': enc[0] = '/'; enc_len = 1; break;
                case 'b': enc[0] = '\b'; enc_len = 1; break;
                case 'f': enc[0] = '\f'; enc_len = 1; break;
                case 'n': enc[0] = '\n'; enc_len = 1; break;
                case 'r': enc[0] = '\r'; enc_len = 1; break;
                case 't': enc[0] = '\t'; enc_len = 1; break;
                case 'u': {
                    unsigned cp;
                    if (hex4(p, &cp) != 0) goto fail;
                    if (cp >= 0xD800 && cp <= 0xDBFF) {
                        if (p->end - p->cur >= 2 && p->cur[0] == '\\' && p->cur[1] == 'u') {
                            p->cur += 2;
                            unsigned lo;
                            if (hex4(p, &lo) != 0) goto fail;
                            if (lo < 0xDC00 || lo > 0xDFFF) goto fail;
                            cp = 0x10000 + (((cp - 0xD800) << 10) | (lo - 0xDC00));
                        } else goto fail;
                    } else if (cp >= 0xDC00 && cp <= 0xDFFF) goto fail;
                    enc_len = utf8_encode(cp, enc);
                    break;
                }
                default: goto fail;
            }
        } else if (c < 0x80) {
            enc[0] = (char)c; enc_len = 1;
        } else {
            unsigned cp;
            if (utf8_next(p, c, &cp, enc, &enc_len) != 0) goto fail;
        }
        if (n + enc_len + 1 > cap) {
            cap *= 2;
            char *nb = realloc(buf, cap);
            if (!nb) goto fail;
            buf = nb;
        }
        memcpy(buf + n, enc, enc_len);
        n += enc_len;
    }
fail:
    free(buf);
    return NULL;
}

/* Decode one UTF-8 sequence starting at p->cur (first byte already read).
 * Rejects overlong encodings, surrogates, > U+10FFFF, and truncated input. */
static int utf8_next(P *p, unsigned char first, unsigned *cp, char enc[5], size_t *enc_len) {
    unsigned need;
    unsigned long value;
    if ((first & 0xE0) == 0xC0) { need = 1; value = first & 0x1F; if (value == 0) return -1; }
    else if ((first & 0xF0) == 0xE0) { need = 2; value = first & 0x0F; }
    else if ((first & 0xF8) == 0xF0) { need = 3; value = first & 0x07; }
    else return -1;
    for (unsigned i = 0; i < need; i++) {
        if (p->cur >= p->end) return -1;
        unsigned char c = (unsigned char)*p->cur++;
        if ((c & 0xC0) != 0x80) return -1;
        value = (value << 6) | (c & 0x3F);
    }
    if (value > 0x10FFFF || (value >= 0xD800 && value <= 0xDFFF)) return -1;
    if (value < 0x80) return -1;               /* overlong */
    if ((need == 2 && value < 0x800) || (need == 3 && value < 0x10000)) return -1;
    *cp = (unsigned)value;
    *enc_len = utf8_encode(value, enc);
    return 0;
}

static Json *parse_value(P *p);

static Json *parse_array(P *p) {
    p->cur++; /* [ */
    Json *arr = new_node(JSON_ARR);
    if (!arr) return NULL;
    skip_ws(p);
    if (p->cur < p->end && *p->cur == ']') { p->cur++; return arr; }
    for (;;) {
        skip_ws(p);
        Json *v = parse_value(p);
        if (!v || kids_push(arr, v, NULL) != 0) { json_free(arr); if (v) json_free(v); return NULL; }
        skip_ws(p);
        if (p->cur < p->end && *p->cur == ',') { p->cur++; continue; }
        if (p->cur < p->end && *p->cur == ']') { p->cur++; return arr; }
        json_free(arr);
        return NULL;
    }
}

static Json *parse_object(P *p) {
    p->cur++; /* { */
    Json *obj = new_node(JSON_OBJ);
    if (!obj) return NULL;
    skip_ws(p);
    if (p->cur < p->end && *p->cur == '}') { p->cur++; return obj; }
    for (;;) {
        skip_ws(p);
        if (p->cur >= p->end || *p->cur != '"') goto fail;
        char *key = parse_string_raw(p);
        if (!key) goto fail;
        skip_ws(p);
        if (p->cur >= p->end || *p->cur != ':') { free(key); goto fail; }
        p->cur++;
        skip_ws(p);
        Json *v = parse_value(p);
        if (!v || kids_push(obj, v, key) != 0) { free(key); if (v) json_free(v); goto fail; }
        skip_ws(p);
        if (p->cur < p->end && *p->cur == ',') { p->cur++; continue; }
        if (p->cur < p->end && *p->cur == '}') { p->cur++; return obj; }
        goto fail;
    }
fail:
    json_free(obj);
    return NULL;
}

static Json *parse_number(P *p) {
    const char *start = p->cur;
    if (p->cur < p->end && *p->cur == '-') p->cur++;
    while (p->cur < p->end && *p->cur >= '0' && *p->cur <= '9') p->cur++;
    if (p->cur < p->end && *p->cur == '.') {
        p->cur++;
        while (p->cur < p->end && *p->cur >= '0' && *p->cur <= '9') p->cur++;
    }
    if (p->cur < p->end && (*p->cur == 'e' || *p->cur == 'E')) {
        p->cur++;
        if (p->cur < p->end && (*p->cur == '+' || *p->cur == '-')) p->cur++;
        while (p->cur < p->end && *p->cur >= '0' && *p->cur <= '9') p->cur++;
    }
    if (p->cur == start) return NULL;
    size_t n = (size_t)(p->cur - start);
    char buf[64];
    if (n >= sizeof(buf)) return NULL;
    memcpy(buf, start, n);
    buf[n] = '\0';
    errno = 0;
    char *endp = NULL;
    double d = strtod(buf, &endp);
    if (errno == ERANGE && !isfinite(d)) return NULL;
    if (endp != buf + n) return NULL;
    Json *v = new_node(JSON_NUM);
    if (v) v->num = d;
    return v;
}

static int lit(P *p, const char *word) {
    size_t n = strlen(word);
    if ((size_t)(p->end - p->cur) >= n && memcmp(p->cur, word, n) == 0) {
        p->cur += n;
        return 1;
    }
    return 0;
}

static Json *parse_value(P *p) {
    skip_ws(p);
    if (p->depth++ >= JSON_MAX_DEPTH) return NULL;
    if (p->cur >= p->end) return NULL;
    char c = *p->cur;
    Json *v = NULL;
    if (c == '{') v = parse_object(p);
    else if (c == '[') v = parse_array(p);
    else if (c == '"') {
        char *s = parse_string_raw(p);
        if (s) { v = new_node(JSON_STR); if (v) v->str = s; else free(s); }
    } else if (c == '-' || (c >= '0' && c <= '9')) v = parse_number(p);
    else if (lit(p, "true")) { v = new_node(JSON_BOOL); if (v) v->boolean = 1; }
    else if (lit(p, "false")) { v = new_node(JSON_BOOL); if (v) v->boolean = 0; }
    else if (lit(p, "null")) v = new_node(JSON_NULL);
    p->depth--;
    return v;
}

Json *json_parse(const char *text, size_t len) {
    P p = { text, text + len, 0 };
    Json *v = parse_value(&p);
    if (!v) return NULL;
    skip_ws(&p);
    if (p.cur != p.end) { json_free(v); return NULL; } /* trailing garbage */
    return v;
}

static void json_destroy(Json *v, int free_self) {
    if (!v) return;
    if (v->kind == JSON_STR) {
        free(v->str);
    } else if (v->kind == JSON_ARR || v->kind == JSON_OBJ) {
        for (size_t i = 0; i < v->n_kids; i++) {
            json_destroy(&v->kids[i], 0);
            if (v->kind == JSON_OBJ) free(v->keys[i]);
        }
        free(v->kids);
        free(v->keys);
    }
    if (free_self) free(v);
}

void json_free(Json *v) {
    json_destroy(v, 1);
}

const Json *json_get(const Json *obj, const char *key) {
    if (!obj || obj->kind != JSON_OBJ) return NULL;
    for (size_t i = 0; i < obj->n_kids; i++) {
        if (strcmp(obj->keys[i], key) == 0) return &obj->kids[i];
    }
    return NULL;
}

const Json *json_at(const Json *arr, size_t i) {
    if (!arr || arr->kind != JSON_ARR || i >= arr->n_kids) return NULL;
    return &arr->kids[i];
}

const char *json_str(const Json *v) {
    return (v && v->kind == JSON_STR) ? v->str : NULL;
}

double json_num(const Json *v, double fallback) {
    return (v && v->kind == JSON_NUM) ? v->num : fallback;
}

size_t json_len(const Json *v) {
    if (!v) return 0;
    if (v->kind == JSON_ARR || v->kind == JSON_OBJ) return v->n_kids;
    return 0;
}

int json_is(const Json *v, JsonKind kind) {
    return v && v->kind == kind;
}
