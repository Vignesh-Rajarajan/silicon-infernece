/*
 * tools/dump_ref.c — CPU-only libllama reference tensor & logits dumper for silicon-infer.
 *
 * Why this tool exists:
 * Comparing Rust's forward pass against llama.cpp via stdout logs is brittle and slow.
 * This small C11 binary links directly against Homebrew's libllama/libggml in CPU-only
 * mode (identical compute graph to `--device none`), steps through a prompt 1 token at
 * a time (batch size = 1, matching our single-token Rust path), and writes exact f32
 * binary dumps to `golden/ref/`:
 *
 *   golden/ref/<step>/<name>.bin      — graph tensors captured via `cb_eval`
 *   golden/ref/logits_<step>.bin      — full vocabulary logits (200,058 f32s) per step
 *   golden/ref/greedy.txt             — `--greedy N` generated token IDs (M5 exit oracle)
 *
 * Binary format (little-endian, shared by both graph tensors and logits_<step>.bin):
 *   [u32 ndims] [i64 dims[0..ndims]] [f32 data[nelements]]
 *
 * If a tensor name appears multiple times in the same step (e.g. Inkling-2's looped core
 * layers 6..17 run 3 times per token), subsequent occurrences are saved as
 * `<name>__1.bin`, `<name>__2.bin`, etc., so passes never overwrite each other.
 */

#include <errno.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#include "ggml-backend.h"
#include "ggml.h"
#include "llama.h"

#define DEFAULT_PROMPT  "The capital of France is"
#define DEFAULT_OUT_DIR "golden/ref"
#define MAX_PATTERNS       64
#define MAX_SEEN_NAMES     4096

typedef struct {
    char name[128];
    int  count;
} NameCount;

typedef struct {
    const char * out_dir;
    int          step;
    bool         dump_tensors;

    /* Optional comma-separated glob filters (supports '*' wildcards). */
    char       * filter_buf;
    const char * patterns[MAX_PATTERNS];
    int          n_patterns;

    /* Tracks repeated tensor names within a single step (for looped layers). */
    NameCount    seen[MAX_SEEN_NAMES];
    int          n_seen;
    int          dumped_this_step;
} DumpCtx;

/* Simple recursive glob matcher supporting '*' (matches any 0+ characters). */
static bool glob_match(const char * pat, const char * str) {
    while (*pat) {
        if (*pat == '*') {
            while (*pat == '*') pat++;
            if (*pat == '\0') return true;
            while (*str) {
                if (glob_match(pat, str)) return true;
                str++;
            }
            return false;
        }
        if (*str == '\0' || *pat != *str) return false;
        pat++;
        str++;
    }
    return *str == '\0';
}

static bool name_matches_filter(const DumpCtx * d, const char * name) {
    if (d->n_patterns == 0) return true;
    for (int i = 0; i < d->n_patterns; i++) {
        if (glob_match(d->patterns[i], name)) return true;
    }
    return false;
}

static void mkdir_p(const char * path) {
    char tmp[1024];
    snprintf(tmp, sizeof(tmp), "%s", path);
    size_t len = strlen(tmp);
    if (len > 0 && tmp[len - 1] == '/') tmp[len - 1] = '\0';
    for (char * p = tmp + 1; *p; p++) {
        if (*p == '/') {
            *p = '\0';
            mkdir(tmp, 0755);
            *p = '/';
        }
    }
    mkdir(tmp, 0755);
}

static void sanitize_name(const char * src, char * dst, size_t dst_sz) {
    size_t i = 0;
    for (; src[i] != '\0' && i + 1 < dst_sz; i++) {
        char c = src[i];
        if (c == '/' || c == '\\' || c == ' ' || c == ':') {
            dst[i] = '_';
        } else {
            dst[i] = c;
        }
    }
    dst[i] = '\0';
    if (i == 0) snprintf(dst, dst_sz, "unnamed");
}

static int next_occurrence(DumpCtx * d, const char * safe_name) {
    for (int i = 0; i < d->n_seen; i++) {
        if (strcmp(d->seen[i].name, safe_name) == 0) {
            return d->seen[i].count++;
        }
    }
    if (d->n_seen < MAX_SEEN_NAMES) {
        snprintf(d->seen[d->n_seen].name, sizeof(d->seen[d->n_seen].name), "%s", safe_name);
        d->seen[d->n_seen].count = 1;
        d->n_seen++;
    }
    return 0;
}

/* Writes `[u32 ndims][i64 dims[ndims]][f32 data[nelements]]` in little-endian format. */
static bool write_f32_bin(const char * path, uint32_t ndims, const int64_t * dims, const float * data, size_t n_elems) {
    FILE * fp = fopen(path, "wb");
    if (!fp) {
        fprintf(stderr, "dump_ref: failed to open '%s' for writing: %s\n", path, strerror(errno));
        return false;
    }
    bool ok = true;
    ok = ok && (fwrite(&ndims, sizeof(uint32_t), 1, fp) == 1);
    ok = ok && (fwrite(dims, sizeof(int64_t), ndims, fp) == ndims);
    ok = ok && (fwrite(data, sizeof(float), n_elems, fp) == n_elems);
    fclose(fp);
    return ok;
}

/*
 * GGML scheduler evaluation callback.
 * Called twice per graph node:
 *   1. `ask == true`:  return true if we want GGML to pause and hand us `t` after computing it.
 *   2. `ask == false`: `t` has just finished executing; copy its contents and write to disk.
 */
static bool cb_eval_dump(struct ggml_tensor * t, bool ask, void * user_data) {
    DumpCtx * d = (DumpCtx *)user_data;
    if (!d->dump_tensors) return false;

    const char * tname = (t && t->name[0] != '\0') ? t->name : "unnamed";
    if (ask) {
        return name_matches_filter(d, tname);
    }

    int64_t ne = ggml_nelements(t);
    if (ne <= 0) return true;

    size_t nbytes = ggml_nbytes(t);
    uint8_t * raw = (uint8_t *)malloc(nbytes > 0 ? nbytes : 1);
    float * f32 = (float *)malloc((size_t)ne * sizeof(float));
    if (!raw || !f32) {
        free(raw);
        free(f32);
        return true;
    }

    ggml_backend_tensor_get(t, raw, 0, nbytes);

    bool converted = true;
    if (ggml_is_quantized(t->type)) {
        const struct ggml_type_traits * traits = ggml_get_type_traits(t->type);
        if (traits && traits->to_float && ggml_is_contiguous(t)) {
            traits->to_float(raw, f32, ne);
        } else {
            converted = false;
        }
    } else {
        /* Handle potentially strided views via nb[0..3] in GGML column-major element order. */
        size_t idx = 0;
        for (int64_t i3 = 0; i3 < t->ne[3]; i3++) {
            for (int64_t i2 = 0; i2 < t->ne[2]; i2++) {
                for (int64_t i1 = 0; i1 < t->ne[1]; i1++) {
                    for (int64_t i0 = 0; i0 < t->ne[0]; i0++) {
                        size_t off = (size_t)i3 * t->nb[3]
                                   + (size_t)i2 * t->nb[2]
                                   + (size_t)i1 * t->nb[1]
                                   + (size_t)i0 * t->nb[0];
                        float val = 0.0f;
                        switch (t->type) {
                            case GGML_TYPE_F32: {
                                float v;
                                memcpy(&v, raw + off, sizeof(float));
                                val = v;
                                break;
                            }
                            case GGML_TYPE_F16: {
                                ggml_fp16_t v;
                                memcpy(&v, raw + off, sizeof(ggml_fp16_t));
                                val = ggml_fp16_to_fp32(v);
                                break;
                            }
                            case GGML_TYPE_BF16: {
                                ggml_bf16_t v;
                                memcpy(&v, raw + off, sizeof(ggml_bf16_t));
                                val = ggml_bf16_to_fp32(v);
                                break;
                            }
                            case GGML_TYPE_I32: {
                                int32_t v;
                                memcpy(&v, raw + off, sizeof(int32_t));
                                val = (float)v;
                                break;
                            }
                            case GGML_TYPE_I64: {
                                int64_t v;
                                memcpy(&v, raw + off, sizeof(int64_t));
                                val = (float)v;
                                break;
                            }
                            default:
                                converted = false;
                                break;
                        }
                        if (!converted) break;
                        f32[idx++] = val;
                    }
                    if (!converted) break;
                }
                if (!converted) break;
            }
            if (!converted) break;
        }
    }

    if (converted) {
        char safe[128];
        sanitize_name(tname, safe, sizeof(safe));
        int occ = next_occurrence(d, safe);

        char path[1024];
        if (occ == 0) {
            snprintf(path, sizeof(path), "%s/%d/%s.bin", d->out_dir, d->step, safe);
        } else {
            snprintf(path, sizeof(path), "%s/%d/%s__%d.bin", d->out_dir, d->step, safe, occ);
        }

        uint32_t ndims = (uint32_t)ggml_n_dims(t);
        if (ndims < 1) ndims = 1;
        if (ndims > 4) ndims = 4;
        if (write_f32_bin(path, ndims, t->ne, f32, (size_t)ne)) {
            d->dumped_this_step++;
        }
    }

    free(raw);
    free(f32);
    return true;
}

static llama_token argmax_logits(const float * logits, int32_t n_vocab) {
    int32_t best_id = 0;
    float best_val = logits[0];
    for (int32_t i = 1; i < n_vocab; i++) {
        if (logits[i] > best_val) {
            best_val = logits[i];
            best_id = i;
        }
    }
    return (llama_token)best_id;
}

static const char * env_either(const char * primary, const char * fallback, const char * def) {
    const char * v = getenv(primary);
    if (v && v[0] != '\0') return v;
    v = getenv(fallback);
    return (v && v[0] != '\0') ? v : def;
}

static void print_usage(const char * prog) {
    fprintf(stderr,
        "Usage: %s [options]\n"
        "  -m, --model <path>     GGUF model path (or $SILICON_INFER_MODEL / $INKLING_MODEL; required)\n"
        "  -p, --prompt <text>    Input prompt (or $SILICON_INFER_PROMPT; default: \"The capital of France is\")\n"
        "  -o, --out <dir>        Output directory (default: golden/ref)\n"
        "  -f, --filter <globs>   Comma-separated tensor name globs (e.g. l_out-*,ffn_moe_*,attn_*)\n"
        "      --no-tensors       Skip cb_eval graph tensor dumps (only write logits / greedy.txt)\n"
        "      --no-repack        Disable repacked CPU weight layouts (plain vec_dot kernels)\n"
        "      --greedy <N>       Run N greedy decode steps after prefill, writing <out>/greedy.txt\n"
        "  -t, --threads <N>      CPU thread count (default: 4)\n",
        prog);
}

int main(int argc, char ** argv) {
    const char * model_path = env_either("SILICON_INFER_MODEL", "INKLING_MODEL", NULL);
    const char * prompt     = env_either("SILICON_INFER_PROMPT", "INKLING_PROMPT", DEFAULT_PROMPT);
    const char * out_dir    = DEFAULT_OUT_DIR;
    const char * filter_arg = NULL;
    bool dump_tensors       = true;
    int greedy_steps        = 0;
    int n_threads           = 4;
    bool no_repack          = false;

    for (int i = 1; i < argc; i++) {
        if ((strcmp(argv[i], "-m") == 0 || strcmp(argv[i], "--model") == 0) && i + 1 < argc) {
            model_path = argv[++i];
        } else if ((strcmp(argv[i], "-p") == 0 || strcmp(argv[i], "--prompt") == 0) && i + 1 < argc) {
            prompt = argv[++i];
        } else if ((strcmp(argv[i], "-o") == 0 || strcmp(argv[i], "--out") == 0) && i + 1 < argc) {
            out_dir = argv[++i];
        } else if ((strcmp(argv[i], "-f") == 0 || strcmp(argv[i], "--filter") == 0) && i + 1 < argc) {
            filter_arg = argv[++i];
        } else if (strcmp(argv[i], "--no-repack") == 0) {
            no_repack = true;
        } else if (strcmp(argv[i], "--no-tensors") == 0) {
            dump_tensors = false;
        } else if (strcmp(argv[i], "--greedy") == 0 && i + 1 < argc) {
            greedy_steps = atoi(argv[++i]);
        } else if ((strcmp(argv[i], "-t") == 0 || strcmp(argv[i], "--threads") == 0) && i + 1 < argc) {
            n_threads = atoi(argv[++i]);
        } else if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) {
            print_usage(argv[0]);
            return 0;
        } else {
            fprintf(stderr, "Unknown option: %s\n", argv[i]);
            print_usage(argv[0]);
            return 1;
        }
    }

    if (!model_path) {
        fprintf(stderr, "error: model path required (-m/--model or $SILICON_INFER_MODEL)\n");
        print_usage(argv[0]);
        return 1;
    }

    DumpCtx dctx;
    memset(&dctx, 0, sizeof(dctx));
    dctx.out_dir      = out_dir;
    dctx.dump_tensors = dump_tensors;

    if (filter_arg && filter_arg[0] != '\0') {
        dctx.filter_buf = strdup(filter_arg);
        char * tok = strtok(dctx.filter_buf, ",");
        while (tok && dctx.n_patterns < MAX_PATTERNS) {
            while (*tok == ' ') tok++;
            if (*tok != '\0') {
                dctx.patterns[dctx.n_patterns++] = tok;
            }
            tok = strtok(NULL, ",");
        }
    }

    mkdir_p(out_dir);

    /* Initialize llama backend and pin strictly to CPU (matches `--device none`). */
    llama_backend_init();

    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    ggml_backend_dev_t devices[2] = { cpu_dev, NULL };

    struct llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 0;
    /* Repacked (interleaved) CPU weights use different GEMV kernels than `vec_dot`. */
    mparams.use_extra_bufts = !no_repack;
    if (cpu_dev != NULL) {
        mparams.devices = devices;
    }

    struct llama_model * model = llama_model_load_from_file(model_path, mparams);
    if (!model) {
        fprintf(stderr, "dump_ref: failed to load model '%s'\n", model_path);
        free(dctx.filter_buf);
        llama_backend_free();
        return 1;
    }

    const struct llama_vocab * vocab = llama_model_get_vocab(model);
    int32_t n_vocab = llama_vocab_n_tokens(vocab);

    /* Tokenize prompt without adding extra special tokens (matches `-no-cnv`). */
    int32_t max_tokens = (int32_t)strlen(prompt) + 32;
    llama_token * prompt_tokens = (llama_token *)malloc((size_t)max_tokens * sizeof(llama_token));
    int32_t n_prompt = llama_tokenize(
        vocab, prompt, (int32_t)strlen(prompt), prompt_tokens, max_tokens, false, true);
    if (n_prompt <= 0) {
        fprintf(stderr, "dump_ref: failed to tokenize prompt (err=%d)\n", n_prompt);
        free(prompt_tokens);
        llama_model_free(model);
        free(dctx.filter_buf);
        llama_backend_free();
        return 1;
    }

    struct llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx              = (uint32_t)(n_prompt + greedy_steps + 64);
    if (cparams.n_ctx < 512) cparams.n_ctx = 512;
    cparams.n_batch            = 1;
    cparams.n_ubatch           = 1;
    cparams.n_threads          = n_threads;
    cparams.n_threads_batch    = n_threads;
    cparams.cb_eval            = cb_eval_dump;
    cparams.cb_eval_user_data  = &dctx;

    struct llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) {
        fprintf(stderr, "dump_ref: failed to create llama_context\n");
        free(prompt_tokens);
        llama_model_free(model);
        free(dctx.filter_buf);
        llama_backend_free();
        return 1;
    }

    fprintf(stderr, "dump_ref: CPU-only | n_vocab=%d | prompt_tokens=%d | greedy=%d | filter=%s\n",
            n_vocab, n_prompt, greedy_steps, filter_arg ? filter_arg : (dump_tensors ? "*" : "<off>"));

    /* Step 1: Prefill prompt strictly 1 token at a time (batch size = 1). */
    llama_token next_tok = 0;
    for (int32_t s = 0; s < n_prompt; s++) {
        dctx.step = s;
        dctx.n_seen = 0;
        dctx.dumped_this_step = 0;

        if (dctx.dump_tensors) {
            char step_dir[1024];
            snprintf(step_dir, sizeof(step_dir), "%s/%d", out_dir, s);
            mkdir_p(step_dir);
        }

        struct llama_batch batch = llama_batch_get_one(&prompt_tokens[s], 1);
        if (llama_decode(ctx, batch) != 0) {
            fprintf(stderr, "dump_ref: llama_decode failed at prefill step %d\n", s);
            break;
        }

        const float * logits = llama_get_logits_ith(ctx, 0);
        if (logits) {
            char lpath[1024];
            snprintf(lpath, sizeof(lpath), "%s/logits_%d.bin", out_dir, s);
            int64_t dims[1] = { (int64_t)n_vocab };
            write_f32_bin(lpath, 1, dims, logits, (size_t)n_vocab);
            next_tok = argmax_logits(logits, n_vocab);

            char piece[128] = {0};
            int32_t plen = llama_token_to_piece(vocab, prompt_tokens[s], piece, sizeof(piece) - 1, 0, true);
            if (plen < 0) plen = 0;
            piece[plen] = '\0';
            fprintf(stderr, "  step %d: in_tok=%d (%s) | dumped=%d tensors | top1=%d (logit=%.3f)\n",
                    s, prompt_tokens[s], piece, dctx.dumped_this_step, next_tok, logits[next_tok]);
        }
    }

    /* Step 2: Optional `--greedy N` decode loop -> golden/ref/greedy.txt (M5 exit oracle). */
    if (greedy_steps > 0) {
        /* Disable per-node tensor dumping during greedy rollout so 32-token runs stay fast. */
        dctx.dump_tensors = false;

        char gpath[1024];
        snprintf(gpath, sizeof(gpath), "%s/greedy.txt", out_dir);
        FILE * gfp = fopen(gpath, "w");
        if (!gfp) {
            fprintf(stderr, "dump_ref: failed to open '%s': %s\n", gpath, strerror(errno));
        } else {
            fprintf(stderr, "dump_ref: generating %d greedy tokens -> %s\n", greedy_steps, gpath);
            printf("%s", prompt);
            fflush(stdout);

            for (int g = 0; g < greedy_steps; g++) {
                fprintf(gfp, "%d\n", next_tok);

                char piece[128] = {0};
                int32_t plen = llama_token_to_piece(vocab, next_tok, piece, sizeof(piece) - 1, 0, true);
                if (plen > 0) {
                    fwrite(piece, 1, (size_t)plen, stdout);
                    fflush(stdout);
                }

                if (g + 1 == greedy_steps) break;

                int step_idx = n_prompt + g;
                dctx.step = step_idx;
                struct llama_batch batch = llama_batch_get_one(&next_tok, 1);
                if (llama_decode(ctx, batch) != 0) {
                    fprintf(stderr, "\ndump_ref: llama_decode failed at greedy step %d\n", g);
                    break;
                }
                const float * logits = llama_get_logits_ith(ctx, 0);
                if (!logits) break;

                char lpath[1024];
                snprintf(lpath, sizeof(lpath), "%s/logits_%d.bin", out_dir, step_idx);
                int64_t dims[1] = { (int64_t)n_vocab };
                write_f32_bin(lpath, 1, dims, logits, (size_t)n_vocab);
                next_tok = argmax_logits(logits, n_vocab);
            }
            printf("\n");
            fclose(gfp);
        }
    }

    llama_free(ctx);
    llama_model_free(model);
    free(prompt_tokens);
    free(dctx.filter_buf);
    llama_backend_free();
    return 0;
}
