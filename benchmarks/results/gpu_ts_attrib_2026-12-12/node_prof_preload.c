// node_prof_preload.c — per-node GPU attribution WITHOUT touching any source.
//
// WHY an LD_PRELOAD interposer and not a ggml patch / a src/ change:
//   * RESULTS.md §19.6 asks for a per-node GPU attribution on BOTH backends with
//     the SAME method. Vulkan has an upstream per-op logger (GGML_VK_PERF_LOGGER)
//     and CUDA has none, so "use each backend's own logger" would not be the same
//     method. This interposer is backend-agnostic: it splits the graph the same
//     way for CUDA and Vulkan, so the two sides are measured by identical code.
//   * It needs no change to libmapggml / vggt-cli, so the shipped binaries stay
//     byte-identical and no gate has to be re-run for a measurement tool.
//
// HOW it measures (identical for every backend):
//   vggt-cli calls ggml_backend_graph_compute(backend, graph) once per
//   inference. In "prof" mode this interposer replaces that single call with N
//   single-node graph views — `struct ggml_cgraph gv` with n_nodes = 1 and
//   nodes = graph->nodes + i, exactly what ggml_graph_view(graph, i, i+1)
//   builds inside ggml-backend.cpp's own eval-callback path (line ~1920) — and
//   times each one. ggml_backend_graph_compute is async + synchronize, so each
//   single-node call is a COMPLETE, wall-clock-closed unit of work.
//
//   In "pass" mode it forwards to the real function untouched and only times
//   the whole graph, i.e. the production path. Both phases run in ONE process,
//   so the profile and its own production reference cannot come from different
//   sessions (AGENTS iron rule #2).
//
// WHAT THIS COSTS (stated, not hidden): per-node splitting removes the batched
// submission of the production path — CUDA graph replay of the whole graph, and
// Vulkan's command-buffer batching — and adds one synchronize per node. The
// profiled total is therefore ABOVE the production total on both backends. The
// parser reports that difference per backend and calls it what it is: an
// attribution residual, never "the same".
//
// ENV
//   MAPGGML_NODE_PROF_OUT    output file (unset = pure passthrough, zero cost)
//   MAPGGML_NODE_PROF_PLAN   "pass=<n>,prof=<m>" (default "pass=12,prof=6")
//   MAPGGML_NODE_PROF_TAG    free-form tag echoed into the header
//
// OUTPUT (appended, flushed after every intercepted call)
//   HDR <tag> plan=...
//   CALL <idx> <pass|prof> <n_nodes> <us> <first_node_ptr>
//   NODE <idx> <i> <op_id> <op> <type> <ne0> <ne1> <ne2> <ne3> <us> <s0op> <s1op> <flags>
//   flags: 1 = no-op/view node (not submitted, recorded as 0 us)
//          2 = MUL_MAT whose src0 chain reaches an IM2COL (conv-path GEMM)
//          4 = same for src1

#define _GNU_SOURCE
#include "ggml-impl.h"   // struct ggml_cgraph (internal header, header-only use)
#include "ggml-backend.h"

#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef enum ggml_status (*graph_compute_fn)(ggml_backend_t, struct ggml_cgraph *);
typedef void (*sync_fn)(ggml_backend_t);
typedef const char * (*name_fn)(int);

static graph_compute_fn g_real_compute = NULL;
static sync_fn          g_sync         = NULL;
static name_fn          g_op_name      = NULL;
static name_fn          g_type_name    = NULL;

static FILE * g_out       = NULL;
static int    g_enabled   = 0;
static int    g_plan_pass = 12;
static int    g_plan_prof = 6;
static int    g_call_idx  = 0;
static int    g_pass_done = 0;
static int    g_prof_done = 0;
static char   g_tag[256]  = "untagged";

static void resolve_symbols(void) {
    if (g_real_compute) {
        return;
    }
    g_real_compute = (graph_compute_fn) dlsym(RTLD_NEXT, "ggml_backend_graph_compute");
    g_sync         = (sync_fn)          dlsym(RTLD_DEFAULT, "ggml_backend_synchronize");
    g_op_name      = (name_fn)          dlsym(RTLD_DEFAULT, "ggml_op_name");
    g_type_name    = (name_fn)          dlsym(RTLD_DEFAULT, "ggml_type_name");
    if (!g_real_compute) {
        fprintf(stderr, "[nodeprof] FATAL: cannot resolve ggml_backend_graph_compute\n");
        abort();
    }
}

static void init_once(void) {
    static int done = 0;
    if (done) {
        return;
    }
    done = 1;

    const char * out = getenv("MAPGGML_NODE_PROF_OUT");
    if (!out || !*out) {
        return;  // passthrough
    }
    const char * plan = getenv("MAPGGML_NODE_PROF_PLAN");
    if (plan && *plan) {
        int p = 0, m = 0;
        if (sscanf(plan, "pass=%d,prof=%d", &p, &m) == 2 && p >= 0 && m >= 0) {
            g_plan_pass = p;
            g_plan_prof = m;
        } else {
            fprintf(stderr, "[nodeprof] bad MAPGGML_NODE_PROF_PLAN '%s', using defaults\n", plan);
        }
    }
    const char * tag = getenv("MAPGGML_NODE_PROF_TAG");
    if (tag && *tag) {
        snprintf(g_tag, sizeof(g_tag), "%s", tag);
    }
    g_out = fopen(out, "w");
    if (!g_out) {
        fprintf(stderr, "[nodeprof] cannot open %s\n", out);
        return;
    }
    g_enabled = 1;
    fprintf(g_out, "HDR %s plan=pass=%d,prof=%d\n", g_tag, g_plan_pass, g_plan_prof);
    fflush(g_out);
}

static double now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double) ts.tv_sec * 1e6 + (double) ts.tv_nsec / 1e3;
}

static const char * opname(int op) {
    return g_op_name ? g_op_name(op) : "?";
}

static const char * typename_(int t) {
    return g_type_name ? g_type_name(t) : "?";
}

static int is_noop(const struct ggml_tensor * t) {
    if (t->op == GGML_OP_NONE || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_VIEW ||
        t->op == GGML_OP_PERMUTE || t->op == GGML_OP_TRANSPOSE) {
        return 1;
    }
    for (int i = 0; i < GGML_MAX_DIMS; i++) {
        if (t->ne[i] == 0) {
            return 1;  // ggml_is_empty
        }
    }
    return 0;
}

static int is_transparent(int op) {
    return op == GGML_OP_RESHAPE || op == GGML_OP_VIEW || op == GGML_OP_PERMUTE ||
           op == GGML_OP_CONT;
}

// walk src0 backwards through the layout-only chain, mirroring the CPU
// dot-join in benchmarks/results/moge_cpu_ab_2026-12-12/parse_cpu_logger.py
static int reaches_im2col(const struct ggml_tensor * t, int depth) {
    if (!t || depth > 8) {
        return 0;
    }
    if (t->op == GGML_OP_IM2COL) {
        return 1;
    }
    if (!is_transparent(t->op)) {
        return 0;
    }
    return reaches_im2col(t->src[0], depth + 1);
}

enum ggml_status ggml_backend_graph_compute(ggml_backend_t backend, struct ggml_cgraph * cgraph) {
    resolve_symbols();
    init_once();

    if (!g_enabled || !cgraph || cgraph->n_nodes <= 0) {
        return g_real_compute(backend, cgraph);
    }

    int mode;  // 0 = pass (production), 1 = prof (per node)
    if (g_pass_done < g_plan_pass) {
        mode = 0;
        g_pass_done++;
    } else if (g_prof_done < g_plan_prof) {
        mode = 1;
        g_prof_done++;
    } else {
        return g_real_compute(backend, cgraph);  // beyond the plan: untouched
    }

    const int idx = g_call_idx++;

    if (mode == 0) {
        const double t0 = now_us();
        const enum ggml_status st = g_real_compute(backend, cgraph);
        const double t1 = now_us();
        fprintf(g_out, "CALL %d pass %d %.3f %p\n", idx, cgraph->n_nodes, t1 - t0,
                (void *) cgraph->nodes[0]);
        fflush(g_out);
        return st;
    }

    enum ggml_status last = GGML_STATUS_SUCCESS;
    double total = 0.0;
    for (int i = 0; i < cgraph->n_nodes; i++) {
        const struct ggml_tensor * node = cgraph->nodes[i];
        const int noop = is_noop(node);
        int flags = noop ? 1 : 0;
        if (node->op == GGML_OP_MUL_MAT) {
            if (reaches_im2col(node->src[0], 1)) flags |= 2;
            if (reaches_im2col(node->src[1], 1)) flags |= 4;
        }
        const char * s0 = node->src[0] ? opname(node->src[0]->op) : "-";
        const char * s1 = node->src[1] ? opname(node->src[1]->op) : "-";

        double us = 0.0;
        if (!noop) {
            // identical to ggml_graph_view(cgraph, i, i+1): one node, no leafs,
            // no grads, uid 0 (so the CUDA graph cache keys on the node and
            // settles after two identical calls)
            struct ggml_cgraph gv = {
                .size             = 0,
                .n_nodes          = 1,
                .n_leafs          = 0,
                .nodes            = cgraph->nodes + i,
                .grads            = NULL,
                .grad_accs        = NULL,
                .leafs            = NULL,
                .use_counts       = cgraph->use_counts,
                .visited_hash_set = cgraph->visited_hash_set,
                .order            = cgraph->order,
                .uid              = 0,
            };
            const double t0 = now_us();
            last = g_real_compute(backend, &gv);
            const double t1 = now_us();
            us = t1 - t0;
            total += us;
        }
        fprintf(g_out, "NODE %d %d %d %s %s %lld %lld %lld %lld %.3f %s %s %d\n",
                idx, i, (int) node->op, opname(node->op), typename_((int) node->type),
                (long long) node->ne[0], (long long) node->ne[1],
                (long long) node->ne[2], (long long) node->ne[3], us, s0, s1, flags);
    }
    fprintf(g_out, "CALL %d prof %d %.3f %p\n", idx, cgraph->n_nodes, total,
            (void *) cgraph->nodes[0]);
    fflush(g_out);
    return last;
}
