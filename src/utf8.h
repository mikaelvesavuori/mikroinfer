#ifndef MIKROINFER_UTF8_H
#define MIKROINFER_UTF8_H

/* Header-only UTF-8 helpers shared by the tokenizer and (later) protocol code.
 * Invalid sequences decode as U+FFFD consuming 1 byte — never throws, never
 * reads past `remaining`. */

#include <stddef.h>
#include <stdint.h>

/* Decode at s[0..remaining). Returns bytes consumed (>0 always) and *cp. */
static inline size_t utf8_decode(const char *s, size_t remaining, uint32_t *cp) {
    unsigned char c = (unsigned char)s[0];
    if (c < 0x80) { *cp = c; return 1; }
    unsigned need;
    unsigned long value;
    if ((c & 0xE0) == 0xC0) { need = 1; value = c & 0x1F; }
    else if ((c & 0xF0) == 0xE0) { need = 2; value = c & 0x0F; }
    else if ((c & 0xF8) == 0xF0) { need = 3; value = c & 0x07; }
    else { *cp = 0xFFFD; return 1; }
    if (remaining < (size_t)need + 1) { *cp = 0xFFFD; return 1; }
    for (unsigned i = 1; i <= need; i++) {
        unsigned char k = (unsigned char)s[i];
        if ((k & 0xC0) != 0x80) { *cp = 0xFFFD; return 1; }
        value = (value << 6) | (k & 0x3F);
    }
    if (value > 0x10FFFF || (value >= 0xD800 && value <= 0xDFFF)) { *cp = 0xFFFD; return 1; }
    if ((need == 2 && value < 0x800) || (need == 3 && value < 0x10000)) { *cp = 0xFFFD; return 1; }
    *cp = (uint32_t)value;
    return (size_t)need + 1;
}

static inline size_t utf8_encode(uint32_t cp, char out[5]) {
    if (cp < 0x80) { out[0] = (char)cp; out[1] = '\0'; return 1; }
    if (cp < 0x800) {
        out[0] = (char)(0xC0 | (cp >> 6)); out[1] = (char)(0x80 | (cp & 0x3F));
        out[2] = '\0'; return 2;
    }
    if (cp < 0x10000) {
        out[0] = (char)(0xE0 | (cp >> 12)); out[1] = (char)(0x80 | ((cp >> 6) & 0x3F));
        out[2] = (char)(0x80 | (cp & 0x3F)); out[3] = '\0'; return 3;
    }
    out[0] = (char)(0xF0 | (cp >> 18)); out[1] = (char)(0x80 | ((cp >> 12) & 0x3F));
    out[2] = (char)(0x80 | ((cp >> 6) & 0x3F)); out[3] = (char)(0x80 | (cp & 0x3F));
    out[4] = '\0'; return 4;
}

#endif
