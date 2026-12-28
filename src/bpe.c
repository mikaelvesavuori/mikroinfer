#include "bpe.h"
#include "utf8.h"

#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <limits.h>

#include "unicode_ranges.inc"

/* ---- byte-level alphabet ---------------------------------------------- */

/* GPT-2 bytes→unicode: printable bytes map to themselves (as codepoints),
 * the remaining 68 map to U+0100..U+0143 in byte order. Pure function. */
static uint32_t cp_of_byte(uint32_t b) {
    if (0x21 <= b && b <= 0x7E) return b;
    if (0xA1 <= b && b <= 0xAC) return b;
    if (0xAE <= b && b <= 0xFF) return b;
    if (b <= 0x20) return 256 + b;               /* U+0100..U+0120 */
    if (b == 0x7F) return 256 + 33;              /* U+0121 */
    if (b <= 0xA0) return 256 + 34 + (b - 0x80); /* U+0122..U+0142 */
    return 256 + 67;                             /* 0xAD -> U+0143 */
}

/* ---- unicode classes --------------------------------------------------- */

static int in_ranges(const URange *t, int n, uint32_t cp) {
    int lo = 0, hi = n - 1;
    while (lo <= hi) {
        int mid = lo + (hi - lo) / 2;
        if (cp < t[mid].lo) hi = mid - 1;
        else if (cp > t[mid].hi) lo = mid + 1;
        else return 1;
    }
    return 0;
}

typedef enum { CLS_LETTER, CLS_NUMBER, CLS_WS, CLS_OTHER } Cls;

static Cls classify(uint32_t cp) {
    if (in_ranges(UNICODE_WS, UNICODE_WS_LEN, cp)) return CLS_WS;
    if (in_ranges(UNICODE_L, UNICODE_L_LEN, cp)) return CLS_LETTER;
    if (in_ranges(UNICODE_N, UNICODE_N_LEN, cp)) return CLS_NUMBER;
    return CLS_OTHER;
}

/* ---- pre-tokenizer (GPT-2 pattern, case-sensitive) -------------------- */

/* 's 't 're 've 'm 'll 'd at position i. Returns end offset or 0. */
static size_t match_contraction(const char *s, size_t n, size_t i) {
    if (s[i] != '\'') return 0;
    static const char *sfx[] = { "s", "t", "re", "ve", "m", "ll", "d" };
    for (size_t k = 0; k < sizeof(sfx) / sizeof(sfx[0]); k++) {
        size_t m = strlen(sfx[k]);
        if (i + 1 + m <= n && memcmp(s + i + 1, sfx[k], m) == 0) return i + 1 + m;
    }
    return 0;
}

/* Optional single leading ASCII space, then 1+ codepoints of class `cls`.
 * Returns end or 0. */
static size_t match_class_run(const char *s, size_t n, size_t i, Cls cls) {
    size_t j = i;
    if (s[j] == ' ') j++;
    if (j >= n) return 0;
    uint32_t cp;
    size_t k = j + utf8_decode(s + j, n - j, &cp);
    if (classify(cp) != cls) return 0;
    while (k < n) {
        size_t w = utf8_decode(s + k, n - k, &cp);
        if (classify(cp) != cls) break;
        k += w;
    }
    return k;
}

/* [^\s\p{L}\p{N}]+ with optional single leading space. Returns end or 0. */
static size_t match_other_run(const char *s, size_t n, size_t i) {
    size_t j = i;
    if (s[j] == ' ') j++;
    if (j >= n) return 0;
    size_t k = j;
    for (;;) {
        if (k >= n) break;
        uint32_t cp;
        size_t w = utf8_decode(s + k, n - k, &cp);
        if (classify(cp) != CLS_OTHER) break;
        k += w;
    }
    return k == j ? 0 : k;
}

/* \s+(?!\S): whitespace run not followed by a non-whitespace. The regex
 * engine backtracks to the longest valid prefix — i.e. the run minus its
 * last whitespace char — unless the run is at end-of-string. Returns end or 0. */
static size_t match_ws_lookahead(const char *s, size_t n, size_t i) {
    size_t k = i;
    while (k < n) {
        uint32_t cp;
        size_t w = utf8_decode(s + k, n - k, &cp);
        if (classify(cp) != CLS_WS) break;
        k += w;
    }
    if (k == i) return 0;
    if (k == n) return k;
    /* run [i, k) is followed by a non-ws at k — drop the last ws char */
    size_t p = i, prev = i;
    while (p < k) {
        uint32_t cp;
        prev = p;
        p += utf8_decode(s + p, n - p, &cp);
    }
    return prev > i ? prev : 0;
}

/* \s+: plain whitespace run. Returns end or 0. */
static size_t match_ws(const char *s, size_t n, size_t i) {
    size_t k = i;
    while (k < n) {
        uint32_t cp;
        size_t w = utf8_decode(s + k, n - k, &cp);
        if (classify(cp) != CLS_WS) break;
        k += w;
    }
    return k > i ? k : 0;
}

/* Next pre-token [i, *out_end) at position i. Returns 1 on match. */
static int match_piece(const char *s, size_t n, size_t i, size_t *out_end) {
    size_t end;
    end = match_contraction(s, n, i); if (end) { *out_end = end; return 1; }
    end = match_class_run(s, n, i, CLS_LETTER); if (end) { *out_end = end; return 1; }
    end = match_class_run(s, n, i, CLS_NUMBER); if (end) { *out_end = end; return 1; }
    end = match_other_run(s, n, i); if (end) { *out_end = end; return 1; }
    end = match_ws_lookahead(s, n, i); if (end) { *out_end = end; return 1; }
    end = match_ws(s, n, i); if (end) { *out_end = end; return 1; }
    return 0;
}

/* ---- merges ------------------------------------------------------------ */

/* Encode one pre-token piece with the BPE merge loop.
 * Writes at most max_out ids into dst. Returns total ids produced (before
 * truncation); caller emits dst[0..min(ret,max_out)). */
static int encode_piece(const Artifact *a, const char *p, size_t plen,
                        int32_t *dst, int max_out) {
    int32_t *syms = malloc((plen ? plen : 1) * sizeof(int32_t));
    if (!syms) return -1;
    size_t n = 0;
    for (size_t i = 0; i < plen; i++) {
        uint32_t cp = cp_of_byte((uint32_t)(unsigned char)p[i]);
        char tok[5];
        utf8_encode(cp, tok);
        int32_t id = -1;
        if (!artifact_token_id(a, tok, &id)) { free(syms); return -1; }
        syms[n++] = id;
    }
    for (;;) {
        uint32_t best_rank = UINT32_MAX;
        size_t best_i = SIZE_MAX;
        for (size_t i = 0; i + 1 < n; i++) {
            uint32_t r;
            if (artifact_merge_rank(a, (uint32_t)syms[i], (uint32_t)syms[i + 1], &r)) {
                if (r < best_rank) { best_rank = r; best_i = i; }
            }
        }
        if (best_i == SIZE_MAX) break;
        const char *l = a->id_to_token[syms[best_i]];
        const char *r = a->id_to_token[syms[best_i + 1]];
        char merged[512];
        size_t ll = strlen(l), rl = strlen(r);
        if (ll + rl + 1 > sizeof(merged)) break;
        memcpy(merged, l, ll);
        memcpy(merged + ll, r, rl + 1);
        int32_t mid = -1;
        if (!artifact_token_id(a, merged, &mid)) break;
        syms[best_i] = mid;
        memmove(syms + best_i + 1, syms + best_i + 2, (n - best_i - 2) * sizeof(int32_t));
        n--;
    }
    size_t emit = n < (size_t)max_out ? n : (size_t)max_out;
    for (size_t i = 0; i < emit; i++) dst[i] = syms[i];
    free(syms);
    return (int)n;
}

int bpe_encode(const Artifact *a, const char *text, int32_t *ids, int max_ids) {
    if (!a || !text || !ids || max_ids < 2) return -1;
    int32_t cls_id = -1, sep_id = -1;
    if (!artifact_token_id(a, "<cls>", &cls_id)) return -1;
    if (!artifact_token_id(a, "<sep>", &sep_id)) return -1;

    /* Step 1 (normalizer): encode raw bytes through the byte→cp GPT-2 table.
     * The tokenizers crate applies this mapping, then the BPE model operates
     * on the UTF-8 bytes of that result — i.e. the table applies twice.
     * Output is always valid UTF-8 (every byte maps to a valid cp). */
    size_t len = strlen(text);
    char *norm = malloc(2 * len + 1);
    if (!norm) return -1;
    size_t n1 = 0;
    for (size_t i = 0; i < len; i++) {
        uint32_t cp = cp_of_byte((uint32_t)(unsigned char)text[i]);
        n1 += utf8_encode(cp, norm + n1);
    }
    norm[n1] = '\0';

    int budget = max_ids - 2;
    int used = 0;

    size_t i = 0;
    while (i < n1 && used < budget) {
        size_t end;
        if (!match_piece(norm, n1, i, &end)) {
            uint32_t cp;
            end = i + utf8_decode(norm + i, n1 - i, &cp); /* one full codepoint */
        }
        int produced = encode_piece(a, norm + i, end - i, ids + 1 + used, budget - used);
        if (produced < 0) { free(norm); return -1; }
        int take = produced < budget - used ? produced : budget - used;
        used += take;
        i = end;
    }
    free(norm);

    ids[0] = cls_id;
    ids[1 + used] = sep_id;
    return used + 2;
}
