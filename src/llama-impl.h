#pragma once

#include "ggml.h" // for ggml_log_level

#include <string>
#include <type_traits>
#include <vector>

#ifdef __GNUC__
#    if defined(__MINGW32__) && !defined(__clang__)
#        define LLAMA_ATTRIBUTE_FORMAT(...) __attribute__((format(gnu_printf, __VA_ARGS__)))
#    else
#        define LLAMA_ATTRIBUTE_FORMAT(...) __attribute__((format(printf, __VA_ARGS__)))
#    endif
#else
#    define LLAMA_ATTRIBUTE_FORMAT(...)
#endif

//
// logging
//

LLAMA_ATTRIBUTE_FORMAT(2, 3)
void llama_log_internal        (ggml_log_level level, const char * format, ...);
void llama_log_callback_default(ggml_log_level level, const char * text, void * user_data);

#define LLAMA_LOG(...)       llama_log_internal(GGML_LOG_LEVEL_NONE , __VA_ARGS__)
#define LLAMA_LOG_INFO(...)  llama_log_internal(GGML_LOG_LEVEL_INFO , __VA_ARGS__)
#define LLAMA_LOG_WARN(...)  llama_log_internal(GGML_LOG_LEVEL_WARN , __VA_ARGS__)
#define LLAMA_LOG_ERROR(...) llama_log_internal(GGML_LOG_LEVEL_ERROR, __VA_ARGS__)
#define LLAMA_LOG_DEBUG(...) llama_log_internal(GGML_LOG_LEVEL_DEBUG, __VA_ARGS__)
#define LLAMA_LOG_CONT(...)  llama_log_internal(GGML_LOG_LEVEL_CONT , __VA_ARGS__)

//
// helpers
//

template <typename T>
struct no_init {
    T value;
    no_init() = default;
};

template <typename dst_t, typename src_t>
static inline dst_t llama_cast(src_t v) {
    if constexpr (std::is_same_v<src_t, dst_t>) {
        return v;
    } else if constexpr (std::is_same_v<src_t, ggml_fp16_t> && std::is_same_v<dst_t, float>) {
        return ggml_fp16_to_fp32(v);
    } else if constexpr (std::is_same_v<src_t, float> && std::is_same_v<dst_t, ggml_fp16_t>) {
        return ggml_fp32_to_fp16(v);
    } else {
        static_assert(std::is_same_v<dst_t, void>, "unsupported type combination");
    }
}

static inline ggml_tensor * llama_mul_mat_hadamard(
        ggml_context * ctx,
        ggml_tensor * cur,
        ggml_tensor * rot) {
    const auto n = rot->ne[0];

    ggml_tensor * res;

    if (!ggml_is_contiguous(cur)) {
        res = ggml_cont_2d(ctx, cur, n, ggml_nelements(cur)/n);
    } else {
        res = ggml_reshape_2d(ctx, cur, n, ggml_nelements(cur)/n);
    }
    res = ggml_mul_mat(ctx, rot, res);
    ggml_mul_mat_set_hint(res, GGML_HINT_SRC0_IS_HADAMARD);
    res = ggml_reshape_4d(ctx, res, cur->ne[0], cur->ne[1], cur->ne[2], cur->ne[3]);

    return res;
}

// Prefetch the host pages needed to gather these rows.
void llama_prefetch_rows(const ggml_tensor * tensor, const int32_t * rows, size_t n_rows);

// env: LLAMA_KPOOL_VERIFY, check the seq_rm, pool layout and k-pool input shortcuts against the computation they replace
bool llama_kpool_verify();

// env: LLAMA_KPOOL_VERIFY_INJECT=<n>, a deliberate fault in one shortcut, to show that its check aborts. 0: none.
// Only with LLAMA_KPOOL_VERIFY, so a fault never goes unchecked.
// 1: kpool_layout_truncate() keeps one pool too many, 2: llama_kv_cache::seq_rm() leaves the last cell of the range,
// 3: seq_rm_tail_is_noop() answers true while a cell at or after p0 exists, 4: kpool_layout_update() appends a cell twice,
// 5: kpool_inputs_fast() writes one wrong pool_idxs entry
int llama_kpool_verify_inject();

// env: LLAMA_KPOOL_GEN_SEED=<n>, first value of the generation counter of the kept k-pool state. It wraps after 2^32 - n ubatches.
uint32_t llama_kpool_gen_seed();

// env: LLAMA_MTP_STORE_ONLY_VERIFY, compare the cache rows a store-only graph wrote with the rows the full graph writes
bool llama_mtp_store_only_verify();

// FNV-1a digest of host-side state, to tell whether a call changed any of it (LLAMA_KPOOL_VERIFY)
struct llama_digest {
    uint64_t h = 0xcbf29ce484222325ull;

    void add(uint64_t v) {
        for (int i = 0; i < 8; ++i) {
            h ^= (v >> (8*i)) & 0xff;
            h *= 0x100000001b3ull;
        }
    }
};

// env: LLAMA_SPEC_TIMING, host-side time of the graph inputs by class of input
// a set_input() implementation times a part of its work with llama_host_timer
// keep in step with llama_perf_host_input in llama-ext.h
enum llama_host_input {
    LLAMA_HOST_INPUT_KQ_MASK,      // attention KQ mask
    LLAMA_HOST_INPUT_KPOOL_LIST,   // k-pool pool lists, from the lists kept across decode calls
    LLAMA_HOST_INPUT_KPOOL_LIST_G, // k-pool pool lists, general path: built again in full
    LLAMA_HOST_INPUT_KPOOL_MASK,   // k-pool pool mask and tail
    LLAMA_HOST_INPUT_PLE_ROWS,     // PLE predecessor tokens and n-gram hash
    LLAMA_HOST_INPUT_PLE_PREFETCH, // PLE row prefetch, an OS call that can wait for the disk
    LLAMA_HOST_INPUT_VERIFY,       // LLAMA_KPOOL_VERIFY comparisons
    LLAMA_HOST_INPUT_COUNT,
};

struct llama_host_input_times {
    int64_t t_us    [LLAMA_HOST_INPUT_COUNT] = {};
    int64_t t_max_us[LLAMA_HOST_INPUT_COUNT] = {}; // longest single call
    int64_t n_items [LLAMA_HOST_INPUT_COUNT] = {}; // elements written, or rows prefetched
    int32_t n       [LLAMA_HOST_INPUT_COUNT] = {};
};

// where the timers of this thread add up, null when the timing is off
void llama_host_input_times_set(llama_host_input_times * times);

struct llama_host_timer {
    llama_host_timer(llama_host_input input, int64_t n_items = 0, bool enable = true);
    ~llama_host_timer();

    // add the time up to here, the destructor then adds nothing
    void stop();

    // leave the time from pause() to resume() out, for work that another timer books. The call still counts once
    void pause();
    void resume();

    llama_host_input_times * times;

    const llama_host_input input;
    const int64_t n_items;
    int64_t t_start_us;
    int64_t t_pause_us = 0;
};

struct time_meas {
    time_meas(int64_t & t_acc, bool disable = false);
    ~time_meas();

    const int64_t t_start_us;

    int64_t & t_acc;
};

template <typename T>
struct buffer_view {
    T * data;
    size_t size = 0;

    bool has_data() const {
        return data && size > 0;
    }
};

void llama_clear_tensor_data(ggml_tensor * t, size_t offset, size_t size);

void replace_all(std::string & s, const std::string & search, const std::string & replace);

// TODO: rename to llama_format ?
LLAMA_ATTRIBUTE_FORMAT(1, 2)
std::string format(const char * fmt, ...);

std::string llama_format_tensor_shape(const std::vector<int64_t> & ne);
std::string llama_format_tensor_shape(const struct ggml_tensor * t);

// arrays are rendered only until the result is longer than max_len
std::string gguf_kv_to_str(const struct gguf_context * ctx_gguf, int i, size_t max_len = SIZE_MAX);
