#ifndef MIKROINFER_JSON_H
#define MIKROINFER_JSON_H

#include <stddef.h>

/* Minimal JSON DOM for artifact loading (safetensors header, model.json,
 * vocab.json, merges.json). No dynamic loading, no globals, caller-owned.
 * Not a general-purpose JSON library; it parses one document at a time and
 * frees it wholesale via json_free(). */

typedef enum {
    JSON_NULL = 0,
    JSON_BOOL,
    JSON_NUM,    /* raw token kept; strtod on demand */
    JSON_STR,    /* decoded UTF-8 */
    JSON_ARR,
    JSON_OBJ
} JsonKind;

typedef struct Json Json;
struct Json {
    JsonKind kind;
    char *str;          /* JSON_STR: decoded bytes (NUL-terminated) */
    double num;         /* JSON_NUM */
    int boolean;        /* JSON_BOOL */
    Json *kids;         /* JSON_ARR/JSON_OBJ: array of children */
    char **keys;        /* JSON_OBJ: parallel to kids */
    size_t n_kids;
    size_t cap_kids;
};

/* Parse `len` bytes (not required to be NUL-terminated). Returns NULL on
 * syntax error, on nesting deeper than JSON_MAX_DEPTH, or on allocation
 * failure. */
#define JSON_MAX_DEPTH 64
Json *json_parse(const char *text, size_t len);
void json_free(Json *v);

/* Accessors. Return NULL when absent or wrong type. */
const Json *json_get(const Json *obj, const char *key);
const Json *json_at(const Json *arr, size_t i);
const char *json_str(const Json *v);
double json_num(const Json *v, double fallback);
size_t json_len(const Json *v);
int json_is(const Json *v, JsonKind kind);

#endif
