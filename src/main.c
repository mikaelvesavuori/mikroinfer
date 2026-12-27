#include <stdio.h>
#include <string.h>
#include <stdint.h>

#define MIKROINFER_VERSION "0.0.0"

/*
 * mikroinfer — v0 scaffold.
 *
 * Protocol: stdio JSONL, one request per line, one response per line.
 * A request must contain "op". Supported ops in v0 scaffold:
 *   {"op":"version"}  -> {"op":"version","version":"0.0.0"}
 * Everything else answers {"op":"error","message":"..."}.
 *
 * The real engine (safetensors reader, kernels, BPE) lands next; this file
 * exists so the protocol, build system, and CI are pinned down first.
 */

static void emit(const char *s) { fputs(s, stdout); fputc('\n', stdout); }

static void handle_line(const char *line, size_t len) {
    if (len == 0) return;

    if (strstr(line, "\"op\":\"version\"") != NULL || strstr(line, "\"op\": \"version\"") != NULL) {
        emit("{\"op\":\"version\",\"version\":\"" MIKROINFER_VERSION "\"}");
        return;
    }
    if (strstr(line, "\"op\":\"peek\"") != NULL || strstr(line, "\"op\": \"peek\"") != NULL) {
        emit("{\"op\":\"error\",\"message\":\"peek not implemented yet\"}");
        return;
    }
    emit("{\"op\":\"error\",\"message\":\"unknown op\"}");
}

int main(int argc, char **argv) {
    if (argc > 1 && strcmp(argv[1], "--version") == 0) {
        printf("mikroinfer %s\n", MIKROINFER_VERSION);
        return 0;
    }
    if (argc > 1 && (strcmp(argv[1], "--help") == 0 || strcmp(argv[1], "-h") == 0)) {
        printf("mikroinfer %s — zero-dependency inference engine\n", MIKROINFER_VERSION);
        printf("stdio JSONL protocol; one request per line, one response per line.\n");
        return 0;
    }

    char line[16384];
    while (fgets(line, sizeof(line), stdin)) {
        size_t len = strlen(line);
        while (len > 0 && (line[len - 1] == '\n' || line[len - 1] == '\r')) line[--len] = '\0';
        handle_line(line, len);
        fflush(stdout);
    }
    return 0;
}
