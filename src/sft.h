#ifndef MIKROINFER_SFT_H
#define MIKROINFER_SFT_H

/* Bounds-checked safetensors reader (v0: F32 little-endian only).
 *
 * Guarantees after sft_open() returns non-NULL, the following hold for the
 * whole file lifetime:
 *   - 8 + header_len + max(data_offsets[1]) == file_size
 *   - every tensor's data_offsets lie inside the file's data section
 *   - no two tensors overlap
 *   - every tensor is F32 with shape product * 4 == data_offsets span
 * Weight bytes are mmap'd read-only; the header JSON DOM is owned by the
 * returned struct (tensor names point into it — zero-copy).
 */

#include <stdint.h>
#include <stddef.h>

typedef enum { SFT_DTYPE_F32 = 1, SFT_DTYPE_I8 = 2 } SftDtype;

typedef struct {
    const char *name;       /* into the header DOM; valid until sft_close */
    int ndim;
    int64_t shape[8];
    int dtype;              /* SftDtype: SFT_DTYPE_F32 or SFT_DTYPE_I8 */
    const float *data;      /* F32 tensors: bytes reinterpreted as floats.
                             * I8 tensors: raw int8 bytes — read via sft_tensor_i8(). */
    int64_t numel;
} SftTensor;

typedef struct SftFile SftFile;

/* On failure returns NULL and fills err (NUL-terminated) with a reason. */
SftFile *sft_open(const char *path, char *err, size_t err_len);
const SftTensor *sft_find(const SftFile *f, const char *name);
const SftTensor *sft_tensor(const SftFile *f, size_t i); /* header order */
size_t sft_count(const SftFile *f);
void sft_close(SftFile *f);

/* Raw int8 view of an I8 tensor (NULL for F32 or when t is NULL). */
const int8_t *sft_tensor_i8(const SftTensor *t);

#endif
