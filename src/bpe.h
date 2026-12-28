#ifndef MIKROINFER_BPE_H
#define MIKROINFER_BPE_H

/* Byte-level BPE (GPT-2-style) over the artifact's vocab.json/merges.json.
 * Emits the full sequence: <cls> + content (truncated to max_len-2) + <sep>.
 *
 * Documented deviations from HF tokenizers:
 *   - literal added-token strings in the input (e.g. "<cls>") are encoded as
 *     ordinary text, not recognized as special tokens;
 *   - invalid UTF-8 in the input decodes as U+FFFD (never errors out);
 *   - normalization is ByteLevel (identity) — no NFC/NFKC, matching the
 *     artifact tokenizer.json.
 */

#include <stdint.h>
#include <stddef.h>
#include "artifact.h"

/* Writes token ids into ids[0..max_ids). Returns count (>=2), or -1 on error.
 * max_ids should be artifact->max_len. */
int bpe_encode(const Artifact *a, const char *text, int32_t *ids, int max_ids);

#endif
