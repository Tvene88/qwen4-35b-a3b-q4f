#pragma once

#include <cstdint>
#include <cstring>

// Counts of the code paths taken, for a test that must show that a path ran. See llama_perf_context_coverage().
// Always counted, an increment each. An entry with _max_ in its name holds a maximum.
// The entries a test needs most come first: a reader can cut a long line.
#define LLAMA_COV_LIST(X) \
    /* llama_memory_hybrid_idx::kpool_layout_truncate(), a tail seq_rm on a clean sequence */ \
    X(IDX_TAIL_CUT_POOL_BOUNDARY, idx_tail_cut_pool_boundary) /* pools dropped, cut between two pools */ \
    X(IDX_TAIL_CUT_POOL_INSIDE,   idx_tail_cut_pool_inside)   /* pools dropped, cut inside a pool */ \
    X(IDX_TAIL_CUT_TAILONLY,      idx_tail_cut_tailonly)      /* cells dropped, no pool dropped */ \
    X(IDX_TAIL_NOOP,              idx_tail_noop)              /* nothing to drop */ \
    X(IDX_TAIL_FALLBACK,          idx_tail_fallback)          /* layout behind the cache: stale position set instead */ \
    X(IDX_TAIL_MAX_CELLS,         idx_tail_max_cells)         /* most cells dropped by one call */ \
    X(IDX_TAIL_MAX_POOLS,         idx_tail_max_pools)         /* most pools dropped by one call */ \
    /* llama_memory_hybrid_idx::seq_rm(), not a tail removal */ \
    X(IDX_RM_NONTAIL_STALE,       idx_rm_nontail_stale)       /* sequence already stale */ \
    X(IDX_RM_NONTAIL_FIRST,       idx_rm_nontail_first)       /* from the first position or below */ \
    X(IDX_RM_NONTAIL_RANGE,       idx_rm_nontail_range)       /* bounded range */ \
    X(IDX_RM_NONTAIL_EMPTY,       idx_rm_nontail_empty)       /* sequence without cells */ \
    X(IDX_RM_NONTAIL_ANYSEQ,      idx_rm_nontail_anyseq)      /* seq_id < 0 */ \
    /* set_input_kpool() */ \
    X(INPUTS_GENERAL,             inputs_general)             /* kpool_inputs_ref() */ \
    X(INPUTS_FAST,                inputs_fast)                /* kpool_inputs_fast(), all calls */ \
    X(INPUTS_FAST_STORE_ONLY,     inputs_fast_store_only)     /* of these, a graph that only re-pools */ \
    X(INPUTS_MASK_CLEARED,        inputs_mask_cleared)        /* pool mask cleared in one call */ \
    X(LISTS_REBUILT,              lists_rebuilt)              /* kept lists of a sequence made anew */ \
    X(LISTS_CUT,                  lists_cut)                  /* kept lists of a sequence cut at the end */ \
    X(LISTS_UNSORTED,             lists_unsorted)             /* calls with pool cells out of order */ \
    X(STORE_ONLY_MAX_N_NEW,       store_only_max_n_new)       /* most pools re-pooled by a graph that only re-pools */ \
    /* llama_kv_cache::seq_rm(), attention and indexer cache */ \
    X(KV_RM_NONE,                 kv_rm_none)                 /* no cell in range */ \
    X(KV_RM_SOME,                 kv_rm_some) \
    X(KV_RM_ALL,                  kv_rm_all)                  /* every cell of the sequence */ \
    X(KV_RM_ANYSEQ,               kv_rm_anyseq)               /* seq_id < 0 */ \
    X(KV_RM_MAX_CELLS,            kv_rm_max_cells)            /* most cells removed by one call */ \
    /* kpool_layout_update(), per sequence that has cells */ \
    X(LAYOUT_APPEND,              layout_append)              /* kept, cells added at the end if any */ \
    X(LAYOUT_RESET_STALE,         layout_reset_stale)         /* made anew after a sequence edit */ \
    X(LAYOUT_RESET_SIZE,          layout_reset_size)          /* made anew, cell count did not match */ \
    /* kpool_build_state() */ \
    X(STATE_REUSED,               state_reused)               /* buffers kept from an earlier ubatch */ \
    X(STATE_GEN_WRAP,             state_gen_wrap)             /* generation counter wrapped, buffers cleared */ \
    X(STATE_MAX_N_NEW,            state_max_n_new)            /* most pools re-pooled by one ubatch */ \
    X(REPOOL_STALE_POOLS,         repool_stale_pools)         /* pools re-pooled because of a sequence edit */ \
    /* llama_memory_hybrid_idx::seq_rm_tail_is_noop() by answer */ \
    X(NOOP_TRUE,                  noop_true) \
    X(NOOP_FALSE_RECURRENT,       noop_false_recurrent) \
    X(NOOP_FALSE_STALE,           noop_false_stale) \
    X(NOOP_FALSE_POS,             noop_false_pos) \
    X(NOOP_FALSE_LAYOUT,          noop_false_layout) \
    X(NOOP_FALSE_ATTENTION,       noop_false_attention) \
    /* llama_context::process_ubatch() of a context with a store-only graph */ \
    X(STORE_ONLY_SMALL,           store_only_small)           /* no output, up to LLAMA_PERF_HOST_N_SMALL tokens */ \
    X(STORE_ONLY_LARGE,           store_only_large)           /* no output, more tokens */ \
    X(MTP_FULL,                   mtp_full)                   /* with outputs: the whole block */ \
    /* self-checks that ran (LLAMA_KPOOL_VERIFY, LLAMA_MTP_STORE_ONLY_VERIFY) */ \
    X(VERIFY_RM,                  verify_rm) \
    X(VERIFY_LAYOUT_CUT,          verify_layout_cut) \
    X(VERIFY_LAYOUT_APPEND,       verify_layout_append) \
    X(VERIFY_STATE,               verify_state) \
    X(VERIFY_STALE_SKIP_POOLS,    verify_stale_skip_pools) \
    X(VERIFY_LISTS,               verify_lists) \
    X(VERIFY_INPUTS,              verify_inputs) \
    X(VERIFY_NOOP,                verify_noop) \
    X(VERIFY_STORE_ONLY,          verify_store_only)

enum llama_cov_id {
#define X(id, name) LLAMA_COV_##id,
    LLAMA_COV_LIST(X)
#undef X
    LLAMA_COV_COUNT,
};

inline const char * llama_cov_name(int id) {
    static const char * const names[LLAMA_COV_COUNT] = {
#define X(id, name) #name,
        LLAMA_COV_LIST(X)
#undef X
    };

    return names[id];
}

inline bool llama_cov_is_max(int id) {
    return strstr(llama_cov_name(id), "_max_") != nullptr;
}

struct llama_cov {
    int64_t n[LLAMA_COV_COUNT] = {};

    void add(llama_cov_id id, int64_t v = 1) {
        n[id] += v;
    }

    void max(llama_cov_id id, int64_t v) {
        if (v > n[id]) {
            n[id] = v;
        }
    }

    void merge(const llama_cov & other) {
        for (int i = 0; i < LLAMA_COV_COUNT; ++i) {
            if (llama_cov_is_max(i)) {
                max((llama_cov_id) i, other.n[i]);
            } else {
                n[i] += other.n[i];
            }
        }
    }

    void reset() {
        *this = llama_cov();
    }
};
