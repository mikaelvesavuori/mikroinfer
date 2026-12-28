/* Dev tool: parse a JSON file with src/json.c and print a canonical dump.
 * Used to verify json.c against Python's json module (tests/json_dump.py).
 * Canonical form: sorted object keys, no insignificant whitespace,
 * strings escaped minimally, numbers as exact hex doubles.
 * Exit 0 on parse success, 1 on any error. */

#include "../src/json.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

static void dump_string(const char *s) {
    putchar('"');
    for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
        switch (*p) {
            case '"': fputs("\\\"", stdout); break;
            case '\\': fputs("\\\\", stdout); break;
            case '\b': fputs("\\b", stdout); break;
            case '\f': fputs("\\f", stdout); break;
            case '\n': fputs("\\n", stdout); break;
            case '\r': fputs("\\r", stdout); break;
            case '\t': fputs("\\t", stdout); break;
            default:
                if (*p < 0x20) printf("\\u%04x", *p);
                else putchar(*p);
        }
    }
    putchar('"');
}

static void dump(const Json *v) {
    switch (v->kind) {
        case JSON_NULL: fputs("null", stdout); break;
        case JSON_BOOL: fputs(v->boolean ? "true" : "false", stdout); break;
        case JSON_NUM:
            if (v->num == 0) fputs(signbit(v->num) ? "-0x0.0p+0" : "0x0.0p+0", stdout);
            else printf("%.13a", v->num);
            break;
        case JSON_STR: dump_string(v->str); break;
        case JSON_ARR:
            putchar('[');
            for (size_t i = 0; i < v->n_kids; i++) {
                if (i) putchar(',');
                dump(&v->kids[i]);
            }
            putchar(']');
            break;
        case JSON_OBJ: {
            putchar('{');
            /* canonical: keys sorted by strcmp */
            size_t n = v->n_kids;
            size_t *idx = malloc(n * sizeof(size_t));
            for (size_t i = 0; i < n; i++) idx[i] = i;
            for (size_t i = 1; i < n; i++) {
                size_t ki = idx[i];
                size_t j = i;
                while (j > 0 && strcmp(v->keys[idx[j - 1]], v->keys[ki]) > 0) {
                    idx[j] = idx[j - 1];
                    j--;
                }
                idx[j] = ki;
            }
            for (size_t i = 0; i < n; i++) {
                if (i) putchar(',');
                dump_string(v->keys[idx[i]]);
                putchar(':');
                dump(&v->kids[idx[i]]);
            }
            free(idx);
            putchar('}');
            break;
        }
    }
}

int main(int argc, char **argv) {
    if (argc != 2) {
        fprintf(stderr, "usage: json_dump <file>\n");
        return 2;
    }
    FILE *f = fopen(argv[1], "rb");
    if (!f) { perror("fopen"); return 2; }
    fseek(f, 0, SEEK_END);
    long size = ftell(f);
    if (size < 0) { fclose(f); return 2; }
    rewind(f);
    char *buf = malloc((size_t)size ? (size_t)size : 1);
    if (!buf) { fclose(f); return 2; }
    size_t n = fread(buf, 1, (size_t)size, f);
    fclose(f);
    Json *v = json_parse(buf, n);
    if (!v) { fprintf(stderr, "parse error: %s\n", argv[1]); free(buf); return 1; }
    dump(v);
    putchar('\n');
    json_free(v);
    free(buf);
    return 0;
}
