#include "llama-memory-hybrid-idx.h"

#include "llama-impl.h"
#include "llama-batch.h"
#include "llama-io.h"
#include "llama-model.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>
#include <iterator>
#include <stdexcept>
#include <type_traits>

//
// llama_memory_hybrid_idx
//

llama_memory_hybrid_idx::llama_memory_hybrid_idx(
        const llama_model & model,
                     bool   no_alloc,
                            /* attn */
                ggml_type   type_k,
                ggml_type   type_v,
                     bool   v_trans,
                 uint32_t   kv_size,
                 uint32_t   n_swa,
           llama_swa_type   swa_type,
                            /* recurrent */
                ggml_type   type_r,
                ggml_type   type_s,
                 uint32_t   rs_size,
                            /* common */
                 uint32_t   n_seq_max,
                 uint32_t   n_rs_seq,
                     bool   offload,
                     bool   unified,
                            /* layer filters */
    const layer_filter_cb & filter_attn,
    const layer_filter_cb & filter_recr,
    const layer_filter_cb & filter_idx) :
    llama_memory_hybrid(
        model,
        no_alloc,
        type_k, type_v, v_trans, kv_size, n_swa, swa_type,
        type_r, type_s, rs_size,
        n_seq_max, n_rs_seq, offload, unified,
        filter_attn, filter_recr),
    hparams_idx(model.hparams),
    mem_idx(filter_idx == nullptr ? nullptr : [&] {
        // MQA with a single key head of indexer_head_size, as llama_kv_cache_dsa shapes its own
        std::fill(hparams_idx.n_head_kv_arr.begin(), hparams_idx.n_head_kv_arr.end(), 1);
        // a k-pool indexer caches its per-token rows and the pooled key side by side
        // (glm5-next: key | gate | pooled, qwen4exp: key | pooled)
        hparams_idx.n_embd_head_k_full = model.hparams.indexer_head_size * (model.hparams.indexer_kpool > 0 ? model.hparams.indexer_kpool_row : 1);

        // the cached indexer keys are raw, rotation happens after pooling at read time, so a
        // K-shift must not rotate them while the stream copies in the same update still apply
        hparams_idx.rope_type = LLAMA_ROPE_TYPE_NONE;

        // fool llama_kv_cache into thinking this is a MLA cache, so it won't cache V tensors
        hparams_idx.n_embd_head_k_mla_impl = model.hparams.indexer_head_size;
        hparams_idx.n_embd_head_v_mla_impl = model.hparams.indexer_head_size;

        LLAMA_LOG_INFO("%s: creating indexer KV cache, size = %u cells\n", __func__, kv_size);

        return new llama_kv_cache(
            model, no_alloc, hparams_idx, type_k, type_v, v_trans, offload, unified,
            kv_size, n_seq_max, n_swa, swa_type,
            nullptr, filter_idx, nullptr, nullptr, "idx_");
    }()) {}

llama_memory_context_ptr llama_memory_hybrid_idx::init_batch(llama_batch_allocr & balloc, uint32_t n_ubatch, bool embd_all) {
    // note: repeats llama_memory_hybrid::init_batch, as the indexer needs the attention slot infos that the base context hides
    do {
        balloc.split_reset();

        // follow the recurrent pattern for creating the ubatch splits
        std::vector<llama_ubatch> ubatches;

        while (true) {
            llama_ubatch ubatch;

            if (embd_all) {
                // if all tokens are output, split by sequence
                ubatch = balloc.split_seq(n_ubatch);
            } else {
                // Use non-sequential split when KV cache is unified (needed for hellaswag/winogrande/multiple-choice)
                const bool unified = (get_mem_attn()->get_n_stream() == 1);

                // [TAG_RECURRENT_ROLLBACK_SPLITS]
                // the trailing (1 + n_rs_seq) tokens of each seq must stay in the same ubatch
                //   so that the rollback snapshots remain valid
                const uint32_t n_rs_seq = get_mem_recr()->n_rs_seq;

                ubatch = balloc.split_equal(n_ubatch, !unified, n_rs_seq > 0 ? n_rs_seq + 1 : 0);
            }

            if (ubatch.n_tokens == 0) {
                break;
            }

            ubatches.push_back(std::move(ubatch)); // NOLINT
        }

        if (balloc.get_n_used() < balloc.get_n_tokens()) {
            // failed to find a suitable split
            break;
        }

        // prepare the recurrent batches first
        if (!get_mem_recr()->prepare(ubatches)) {
            // TODO: will the recurrent cache be in an undefined context at this point?
            LLAMA_LOG_ERROR("%s: failed to prepare recurrent ubatches\n", __func__);
            return std::make_unique<llama_memory_hybrid_idx_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
        }

        // prepare the attention cache
        auto heads_attn = get_mem_attn()->prepare(ubatches);
        if (heads_attn.empty()) {
            LLAMA_LOG_ERROR("%s: failed to prepare attention ubatches\n", __func__);
            return std::make_unique<llama_memory_hybrid_idx_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
        }

        // the indexer uses the attention cache's slot layout; a separate one can drift from it
        llama_kv_cache::slot_info_vec_t heads_idx;
        if (mem_idx) {
            heads_idx = heads_attn;
        }

        return std::make_unique<llama_memory_hybrid_idx_context>(
                this, std::move(heads_attn), std::move(heads_idx), std::move(ubatches));
    } while(false);

    return std::make_unique<llama_memory_hybrid_idx_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
}

llama_memory_context_ptr llama_memory_hybrid_idx::init_full() {
    return std::make_unique<llama_memory_hybrid_idx_context>(this);
}

llama_memory_context_ptr llama_memory_hybrid_idx::init_update(llama_context * lctx, bool optimize) {
    return std::make_unique<llama_memory_hybrid_idx_context>(this, lctx, optimize);
}

void llama_memory_hybrid_idx::clear(bool data) {
    llama_memory_hybrid::clear(data);

    if (mem_idx) {
        mem_idx->clear(data);
        mem_idx_stale_set(-1, 0);
    }
}

// A pooled key is only valid while the grouping that produced it holds. Grouping is sequence relative,
// so an edit at p0 leaves every pool that ends before p0 alone.
void llama_memory_hybrid_idx::mem_idx_stale_set(llama_seq_id seq_id, llama_pos p0) {
    p0 = std::max<llama_pos>(p0, 0);

    if (seq_id < 0) {
        for (auto & p : mem_idx_stale) {
            p = std::min(p, p0);
        }

        return;
    }

    GGML_ASSERT(seq_id < (llama_seq_id) LLAMA_MAX_SEQ);

    mem_idx_stale[seq_id] = std::min(mem_idx_stale[seq_id], p0);
}

// An edit at or below the first position moves pos_min, which regroups the whole sequence.
llama_pos llama_memory_hybrid_idx::mem_idx_stale_pos(llama_seq_id seq_id, llama_pos p0) const {
    if (seq_id < 0 || p0 <= mem_idx->seq_pos_min(seq_id)) {
        return 0;
    }

    return p0;
}

bool llama_memory_hybrid_idx::seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) {
    // same order as llama_memory_hybrid::seq_rm: the recurrent cache can refuse, so try it first
    if (!get_mem_recr()->seq_rm(seq_id, p0, p1)) {
        return false;
    }

    if (mem_idx) {
        // a removal up to the end of a clean sequence, above its first position, regroups no pool: the cells
        // before p0 keep their rank, so the pools before p0 keep their members and their pooled keys
        bool is_tail = false;
        // a seq_id >= LLAMA_MAX_SEQ has no class and is not counted
        llama_cov_id why = LLAMA_COV_COUNT;
        if (seq_id >= 0 && seq_id < (llama_seq_id) LLAMA_MAX_SEQ && mem_idx_stale[seq_id] == POS_CLEAN) {
            const llama_pos pos_min = mem_idx->seq_pos_min(seq_id);
            is_tail = pos_min >= 0 && p0 > pos_min && (p1 < 0 || p1 > mem_idx->seq_pos_max(seq_id));
            why = pos_min < 0 ? LLAMA_COV_IDX_RM_NONTAIL_EMPTY : p0 <= pos_min ? LLAMA_COV_IDX_RM_NONTAIL_FIRST : LLAMA_COV_IDX_RM_NONTAIL_RANGE;
        } else if (seq_id >= 0 && seq_id < (llama_seq_id) LLAMA_MAX_SEQ) {
            why = LLAMA_COV_IDX_RM_NONTAIL_STALE;
        } else if (seq_id < 0) {
            why = LLAMA_COV_IDX_RM_NONTAIL_ANYSEQ;
        }
        if (!is_tail && why != LLAMA_COV_COUNT) {
            cov.add(why);
        }

        const llama_pos stale = mem_idx_stale_pos(seq_id, p0);
        mem_idx->seq_rm(seq_id, p0, p1);
        if (!is_tail || !kpool_layout_truncate(seq_id, p0)) {
            mem_idx_stale_set(seq_id, stale);
        }
    }

    return get_mem_attn()->seq_rm(seq_id, p0, p1);
}

void llama_memory_hybrid_idx::seq_cp(llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) {
    // only whole sequences are copied: the recurrent state ignores the range, and a shared cell holds a single pool grouping
    GGML_ASSERT(p0 <= 0 && p1 < 0 && "partial seq_cp is not supported");

    llama_memory_hybrid::seq_cp(seq_id_src, seq_id_dst, p0, p1);

    if (mem_idx) {
        mem_idx->seq_cp(seq_id_src, seq_id_dst, p0, p1);
        // a whole sequence copy gives the destination the source's pools, rep rows included: the source keeps its
        // pooled keys, the destination rebuilds its layout and re-pools into the same rows
        mem_idx_stale_set(seq_id_dst, 0);
    }
}

void llama_memory_hybrid_idx::seq_keep(llama_seq_id seq_id) {
    llama_memory_hybrid::seq_keep(seq_id);

    if (mem_idx) {
        mem_idx->seq_keep(seq_id);
        // every other sequence loses its cells, so their layouts must rebuild
        mem_idx_stale_set(-1, 0);
    }
}

void llama_memory_hybrid_idx::seq_add(llama_seq_id seq_id, llama_pos p0, llama_pos p1, llama_pos shift) {
    llama_memory_hybrid::seq_add(seq_id, p0, p1, shift);

    if (mem_idx) {
        // a negative shift moves the cells below p0, so they regroup as well
        const llama_pos stale = mem_idx_stale_pos(seq_id, shift < 0 ? p0 + shift : p0);
        mem_idx->seq_add(seq_id, p0, p1, shift);
        mem_idx_stale_set(seq_id, stale);
    }
}

void llama_memory_hybrid_idx::seq_div(llama_seq_id seq_id, llama_pos p0, llama_pos p1, int d) {
    llama_memory_hybrid::seq_div(seq_id, p0, p1, d);

    if (mem_idx) {
        mem_idx->seq_div(seq_id, p0, p1, d);
        mem_idx_stale_set(seq_id, 0);
    }
}

llama_memory_hybrid_idx::coverage_saved llama_memory_hybrid_idx::coverage_save() const {
    coverage_saved res;
    res.mem  = cov;
    res.attn = get_mem_attn()->cov;
    if (mem_idx) {
        res.idx = mem_idx->cov;
    }

    return res;
}

void llama_memory_hybrid_idx::coverage_restore(const coverage_saved & saved) {
    cov                 = saved.mem;
    get_mem_attn()->cov = saved.attn;
    if (mem_idx) {
        mem_idx->cov = saved.idx;
    }
}

void llama_memory_hybrid_idx::coverage_get(llama_cov & cov, bool reset) {
    cov.merge(this->cov);

    if (reset) {
        this->cov.reset();
    }

    get_mem_attn()->coverage_get(cov, reset);

    if (mem_idx) {
        mem_idx->coverage_get(cov, reset);
    }
}

std::map<ggml_backend_buffer_type_t, size_t> llama_memory_hybrid_idx::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, size_t> mb = llama_memory_hybrid::memory_breakdown();

    if (mem_idx) {
        for (const auto & buft_size : mem_idx->memory_breakdown()) {
            mb[buft_size.first] += buft_size.second;
        }
    }

    return mb;
}

void llama_memory_hybrid_idx::state_write(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) const {
    llama_memory_hybrid::state_write(io, seq_id, flags);

    // [TAG_HYBRID_IDX_STATE] the indexer section goes last, so it is a pure suffix: an old reader stops early instead of misparsing it
    if (mem_idx) {
        mem_idx->state_write(io, seq_id, flags);
    }
}

void llama_memory_hybrid_idx::state_read(llama_io_read_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    // note: repeats llama_memory_hybrid::state_read
    // the indexer needs the attention cache's cells, and a half-failed restore must leave all three caches alike

    // [TAG_HYBRID_IDX_SINFO]
    // the indexer restore adopts the attention cache's layout instead of searching for cells of its own
    // two find_slot calls agree only while both caches see the same occupancy, which a restore cannot promise
    llama_kv_cache::slot_info_vec_t sinfos_attn;

    try {
        // the indexer cache has the SWA type of the attention cache, so both read the same partial state
        get_mem_attn()->state_read_sinfo(io, seq_id, flags, mem_idx ? &sinfos_attn : nullptr, nullptr);

        get_mem_recr()->state_read(io, seq_id, flags);

        // [TAG_HYBRID_IDX_STATE] must mirror the write order in state_write
        if (mem_idx) {
            mem_idx->state_read_sinfo(io, seq_id, flags, nullptr, &sinfos_attn);
            // a restore that rewrites cells does it behind the pool layout's back
            if (!sinfos_attn.empty()) {
                mem_idx_stale_set(seq_id, 0);
            }
        }

    } catch (...) {
        // a half-restored context is the one state the indexer cannot fix by itself: attention holds new cells, the indexer old ones
        // drop what was being restored from all of them, which is a state they do agree on.
        state_drop(seq_id);

        throw;
    }
}

void llama_memory_hybrid_idx::state_drop(llama_seq_id seq_id) {
    // dropped directly, not via seq_rm: the recurrent cache may refuse it and then only the other two get cleared
    if (seq_id < 0) {
        clear(true);

        return;
    }

    get_mem_attn()->state_clear(seq_id);
    get_mem_recr()->seq_rm(seq_id, -1, -1);

    if (mem_idx) {
        mem_idx->state_clear(seq_id);
        mem_idx_stale_set(seq_id, 0);
    }
}

llama_kv_cache * llama_memory_hybrid_idx::get_mem_idx() const {
    return mem_idx.get();
}

//
// llama_memory_hybrid_idx_context
//

// streams in each ubatch's slot info, matching get_k/get_v's `ns`
static std::vector<uint32_t> llama_memory_hybrid_idx_ns(const llama_kv_cache::slot_info_vec_t & sinfos) {
    std::vector<uint32_t> res;
    res.reserve(sinfos.size());

    for (const auto & sinfo : sinfos) {
        res.push_back(sinfo.s1 - sinfo.s0 + 1);
    }

    return res;
}

// Which cells of a sequence make up which pool, for the whole cache.
struct llama_memory_hybrid_idx::kpool_layout {
    struct seq {
        llama_pos pos_min = 0;
        uint32_t  strm    = 0; // Stream holding this sequence's cells
        std::vector<std::pair<llama_pos, uint32_t>> cells; // Position and stream local cell pairs, sorted by position.
        std::vector<uint32_t> pools;

        // Where the pool scan stopped, so an append resumes instead of starting over.
        size_t j_next = 0;

        // How often the pools were made anew. In between, pools are only added at the end or dropped from it,
        // so what kpool_lists holds for the pools that stay is still right.
        uint64_t n_rebuild = 0;
    };

    std::array<seq, LLAMA_MAX_SEQ> seqs;

    uint32_t n_pool_real = 0;
};

// The pool_cells and pool_idxs entries of the pools of each sequence, see set_input_kpool().
// They follow from the layout alone, so they are kept across ubatches and batches and extended with it,
// instead of being made again for every pool of the cache on every decode call.
struct llama_memory_hybrid_idx::kpool_lists {
    struct seq {
        uint64_t n_rebuild = 0; // of the layout the entries were made from

        std::vector<int32_t> cells; // per pool, the global cell of its pooled key
        std::vector<int32_t> idxs;  // per pool, its kpool member cells

        // cells is in ascending order. Never set when it is not, but it can stay unset after a cut.
        bool sorted = true;
    };

    std::array<seq, LLAMA_MAX_SEQ> seqs;
};

// Which pools of the layout the current ubatch must re-pool, in the layout's pool order.
struct llama_memory_hybrid_idx::kpool_state {
    std::vector<uint32_t> is_new;
    std::vector<uint32_t> rep_gen; // per global cell, the generation that last marked a pool with that rep
    uint32_t generation = 0;

    // The pools is_new marks for this ubatch, by ascending pool index.
    struct new_pool {
        uint32_t     ip;  // pool index over all sequences
        llama_seq_id seq;
        uint32_t     pi;  // pool index in the sequence
    };

    std::vector<new_pool> new_pools;

    uint32_t n_pool_real = 0;
    uint32_t n_new       = 0;
    uint32_t n_new_g     = 1; // graph size of the new pool list, stable across decode steps
};

namespace {

// The last padded pool is always unused.
uint32_t kpool_pad(uint32_t n_pool) {
    return std::max<uint32_t>(64u, GGML_PAD(n_pool + 1, 64u));
}

// Rank of (pos, cell) in a sequence's cells sorted by position then cell, or -1 when absent.
// In order mode the rank alone places a token: cells sharing a position (M-RoPE images) have distinct ranks.
int64_t kpool_rank(const std::vector<std::pair<llama_pos, uint32_t>> & cells, llama_pos pos, uint32_t cell) {
    auto it = std::lower_bound(cells.begin(), cells.end(), std::make_pair(pos, cell));
    return it != cells.end() && it->second == cell && it->first == pos ? it - cells.begin() : -1;
}

// Start a sequence's layout over from its cells.
void kpool_seq_reset(llama_memory_hybrid_idx::kpool_layout::seq & sq, const std::set<std::pair<llama_pos, uint32_t>> & sp) {
    sq.cells.assign(sp.begin(), sp.end());
    sq.pools.clear();
    sq.j_next  = 0;
    sq.pos_min = sp.empty() ? 0 : sp.begin()->first;
    sq.n_rebuild++;
}

// Continue the pool scan from j_next. The scan state is j alone, so it can resume after any pool.
void kpool_seq_scan(llama_memory_hybrid_idx::kpool_layout::seq & sq, uint32_t kpool, bool by_order) {
    // Pools start at the first valid token
    size_t j = sq.j_next;
    if (by_order) {
        // consecutive cells in sequence order, whatever their positions
        for (; j + kpool <= sq.cells.size(); j += kpool) {
            sq.pools.push_back((uint32_t) j);
        }
    } else {
        while (j + kpool <= sq.cells.size()) {
            const llama_pos p0 = sq.cells[j].first;
            if ((p0 - sq.pos_min) % (llama_pos) kpool != 0) {
                ++j;
                continue;
            }
            bool ok = true;
            for (uint32_t k = 1; k < kpool; ++k) {
                if (sq.cells[j + k].first != p0 + (llama_pos) k) {
                    ok = false;
                    break;
                }
            }
            if (ok) {
                sq.pools.push_back((uint32_t) j);
                j += kpool;
            } else {
                ++j;
            }
        }
    }
    sq.j_next = j;
}

// The layout of a sequence must be the one a full rebuild from the cache cells gives.
// what: how the layout got here, a truncation at p0 or appends (p0 = -1)
void kpool_seq_verify(const llama_memory_hybrid_idx::kpool_layout::seq & sq, const std::set<std::pair<llama_pos, uint32_t>> & sp,
        uint32_t kpool, bool by_order, const char * what, llama_seq_id seq_id, llama_pos p0) {
    llama_memory_hybrid_idx::kpool_layout::seq ref;

    kpool_seq_reset(ref, sp);
    kpool_seq_scan(ref, kpool, by_order);

    if (ref.cells != sq.cells || ref.pools != sq.pools || ref.j_next != sq.j_next || ref.pos_min != sq.pos_min) {
        GGML_ABORT("LLAMA_KPOOL_VERIFY: %s (seq_id = %d, p0 = %d): the pool layout differs from a full rebuild: "
                "cells %zu / %zu (same: %d), pools %zu / %zu (same: %d), j_next %zu / %zu, pos_min %d / %d (kept / rebuilt)\n",
                what, seq_id, p0,
                sq.cells.size(), ref.cells.size(), (int) (ref.cells == sq.cells),
                sq.pools.size(), ref.pools.size(), (int) (ref.pools == sq.pools),
                sq.j_next, ref.j_next, sq.pos_min, ref.pos_min);
    }
}

// Add the entries of the pools that a sequence has and its lists do not.
void kpool_lists_seq_add(llama_memory_hybrid_idx::kpool_lists::seq & ls, const llama_memory_hybrid_idx::kpool_layout::seq & sq,
        uint32_t kpool, uint32_t kv_size) {
    const size_t n_pools = sq.pools.size();

    // from nothing the size is known, later the lists grow by a pool at a time
    if (ls.cells.empty()) {
        ls.cells.reserve(n_pools);
        ls.idxs.reserve(n_pools*kpool);
    }

    for (size_t pi = ls.cells.size(); pi < n_pools; ++pi) {
        const uint32_t j = sq.pools[pi];

        // The pooled key lives in the last member's row.
        const int32_t rep = (int32_t) ((int64_t) sq.strm*kv_size + sq.cells[j + kpool - 1].second);

        ls.sorted = ls.sorted && (ls.cells.empty() || ls.cells.back() <= rep);
        ls.cells.push_back(rep);

        for (uint32_t k = 0; k < kpool; ++k) {
            ls.idxs.push_back((int32_t) sq.cells[j + k].second);
        }
    }
}

// Drop the entries of the pools that a sequence lost at its end.
bool kpool_lists_seq_cut(llama_memory_hybrid_idx::kpool_lists::seq & ls, size_t n_pools, uint32_t kpool) {
    if (ls.cells.size() > n_pools) {
        ls.cells.resize(n_pools);
        ls.idxs.resize(n_pools*kpool);

        return true;
    }

    return false;
}

// Bring the lists of every sequence up to date with the layout.
// cov: where to count the paths taken, can be null
void kpool_lists_update(llama_memory_hybrid_idx::kpool_lists & lists, const llama_memory_hybrid_idx::kpool_layout & lay,
        uint32_t kpool, uint32_t kv_size, llama_cov * cov) {
    bool unsorted = false;

    for (llama_seq_id s = 0; s < LLAMA_MAX_SEQ; ++s) {
        const auto & sq = lay.seqs[s];
        auto &       ls = lists.seqs[s];

        // made from other pools, or for more pools than there are: nothing of it can be kept
        if (ls.n_rebuild != sq.n_rebuild || ls.cells.size() > sq.pools.size()) {
            ls.cells.clear();
            ls.idxs.clear();
            ls.sorted    = true;
            ls.n_rebuild = sq.n_rebuild;

            if (cov != nullptr) {
                cov->add(LLAMA_COV_LISTS_REBUILT);
            }
        }

        kpool_lists_seq_add(ls, sq, kpool, kv_size);

        unsorted = unsorted || !ls.sorted;
    }

    if (unsorted && cov != nullptr) {
        cov->add(LLAMA_COV_LISTS_UNSORTED);
    }
}

// LLAMA_KPOOL_VERIFY: the kept entries must be the ones that lists made from nothing have
void kpool_lists_verify(const llama_memory_hybrid_idx::kpool_lists & lists, const llama_memory_hybrid_idx::kpool_layout & lay,
        uint32_t kpool, uint32_t kv_size) {
    for (llama_seq_id s = 0; s < LLAMA_MAX_SEQ; ++s) {
        const auto & sq = lay.seqs[s];
        const auto & ls = lists.seqs[s];

        llama_memory_hybrid_idx::kpool_lists::seq ref;
        kpool_lists_seq_add(ref, sq, kpool, kv_size);

        if (ref.cells != ls.cells || ref.idxs != ls.idxs || (ls.sorted && !ref.sorted)) {
            GGML_ABORT("LLAMA_KPOOL_VERIFY: the kept pool lists of seq_id %d differ from lists made anew: "
                    "pools %zu / %zu, cells same: %d, idxs same: %d, in order: %d / %d (kept / anew)\n",
                    s, ls.cells.size(), ref.cells.size(), (int) (ref.cells == ls.cells), (int) (ref.idxs == ls.idxs),
                    (int) ls.sorted, (int) ref.sorted);
        }
    }
}

// What the k-pool inputs are made from, besides the layout, the state and the ubatch.
struct kpool_env {
    uint32_t kpool       = 0;
    uint32_t n_kv        = 0; // cells the graph sees, also the sentinel row
    uint32_t kv_size     = 0;
    uint32_t n_stream_kv = 0;
    bool     by_order    = false;

    // for the 2D position of a cell
    const llama_kv_cache * idx = nullptr;

    // in order mode, the cells of the ubatch tokens: token s*n + i sits in cell idxs[s][i]
    const llama_kv_cache::slot_info * sinfo = nullptr;

    // a pool mask of at least this many bytes is cleared in one call before its rows are written, see kpool_inputs_fast()
    size_t mask_clear_min = (size_t) 4 << 20;

    // where to count the paths taken, can be null
    llama_cov * cov = nullptr;
};

// The k-pool input tensors as host arrays, see set_input_kpool() for their shapes.
struct kpool_out {
    // the selection inputs, null together for a graph that only re-pools
    int32_t * pool_cells = nullptr;
    int32_t * pool_idxs  = nullptr;
    void *    pool_mask  = nullptr;
    int32_t * tail_idxs  = nullptr;

    // optional
    float * sel_mask = nullptr;

    int32_t * new_pool_idxs = nullptr;
    int64_t * new_pool_rep  = nullptr;
    int32_t * new_pool_pos  = nullptr; // optional

    bool     pool_mask_f16 = false;
    uint32_t n_pool        = 0;
    uint32_t n_sel         = 0;
};

// Make the k-pool inputs from the layout, every list in full: one pass over all the pools of the cache.
// This is the general path. timed: add the time to the host timing of the inputs.
void kpool_inputs_ref(const kpool_env & env, const llama_memory_hybrid_idx::kpool_layout & lay,
        const llama_memory_hybrid_idx::kpool_state & st, const llama_ubatch * ubatch, const kpool_out & out, bool timed) {
    const bool has_sel = out.pool_cells != nullptr;

    const uint32_t kpool = env.kpool;
    const uint32_t n_kv  = env.n_kv;

    const uint32_t n_tokens = ubatch->n_tokens;
    const uint32_t n_pool   = out.n_pool;
    const uint32_t n_new    = st.n_new;
    // the graph always pools at least one entry, padded to a stable bound, see kpool_build_state
    const uint32_t n_new_g  = st.n_new_g;

    const bool by_order = env.by_order;

    const uint32_t kv_size = env.kv_size;
    const uint32_t n_stream_kv = env.n_stream_kv;

    llama_host_timer tm_list(LLAMA_HOST_INPUT_KPOOL_LIST_G, st.n_pool_real, timed);

    auto gcell = [&](const llama_memory_hybrid_idx::kpool_layout::seq & sq, uint32_t cell) {
        return (int64_t) sq.strm*kv_size + cell;
    };

    // Sequences present in this ubatch, pools of absent sequences must fall on the scatter sentinel row.
    std::vector<uint8_t> seq_in_ub(LLAMA_MAX_SEQ, 0);
    for (uint32_t i = 0; i < n_tokens; ++i) {
        for (int32_t k = 0; k < ubatch->n_seq_id[i]; ++k) {
            seq_in_ub[ubatch->seq_id[i][k]] = 1;
        }
    }

    // a cell of this ubatch, written before any read, so the padded pools read a finite K row
    int64_t dummy_cell = 0;
    {
        const llama_seq_id s = ubatch->seq_id[0][0];
        const auto & sq = lay.seqs[s];
        auto it = std::lower_bound(sq.cells.begin(), sq.cells.end(), std::make_pair(ubatch->pos[0], 0u));
        GGML_ASSERT(it != sq.cells.end() && it->first == ubatch->pos[0]);
        dummy_cell = gcell(sq, it->second);
    }

    // in order mode a token sees the pools and the tail up to its own rank in the sequence, which its cell pins down
    std::vector<int64_t> rank;
    if (by_order) {
        const auto &   sinfo = *env.sinfo;
        const uint32_t n_tps = (uint32_t) sinfo.size();

        rank.resize(n_tokens);
        for (uint32_t i = 0; i < n_tokens; ++i) {
            rank[i] = kpool_rank(lay.seqs[ubatch->seq_id[i][0]].cells, ubatch->pos[i], sinfo.idxs[i / n_tps][i % n_tps]);
            GGML_ASSERT(rank[i] >= 0);
        }
    }

    // padding and absent cells point at the n_kv sentinel row, one past the live cells
    const int32_t sentinel = (int32_t) n_kv;

    float *  gm    = out.sel_mask;
    uint32_t n_sel = out.n_sel;
    uint32_t n_top = 0; // Pools per token in the selection.
    if (gm != nullptr) {
        // The tail slots, when selected, are the n_sel % kpool != 0 remainder.
        n_top = n_sel / kpool;
        GGML_ASSERT(n_sel % kpool == 0 || n_sel % kpool == kpool - 1);
    }

    // pools are laid out per sequence
    std::vector<uint32_t>  seq_pool_start(LLAMA_MAX_SEQ, 0);
    std::vector<llama_pos> pool_end;
    pool_end.reserve(n_pool);

    // the re-pool entries below are picked from the pool list, so without selection inputs it goes to a scratch
    std::vector<int32_t> pool_scratch(has_sel ? 0 : (size_t) n_pool*(1 + kpool));

    int32_t * pcell = has_sel ? out.pool_cells : pool_scratch.data();
    int32_t * pidx  = has_sel ? out.pool_idxs  : pool_scratch.data() + n_pool;
    int32_t * nidx  = out.new_pool_idxs;
    int64_t * nrep  = out.new_pool_rep;
    int32_t * npos  = out.new_pool_pos;

    if (npos != nullptr) {
        std::fill(npos, npos + 4*n_new_g, 0);
    }

    uint32_t i_new = 0;
    for (llama_seq_id s = 0; s < LLAMA_MAX_SEQ; ++s) {
        const auto & sq = lay.seqs[s];
        seq_pool_start[s] = (uint32_t) pool_end.size();

        const bool inert = n_stream_kv > 1 && !seq_in_ub[s];

        for (size_t pi = 0; pi < sq.pools.size(); ++pi) {
            const uint32_t j  = sq.pools[pi];
            const uint32_t ip = (uint32_t) pool_end.size();
            GGML_ASSERT(ip + 1 < n_pool);

            // The pooled key lives in the last member's row.
            const uint32_t rep = sq.cells[j + kpool - 1].second;
            pcell[ip] = (int32_t) gcell(sq, rep);

            for (uint32_t k = 0; k < kpool; ++k) {
                pidx[(size_t) ip*kpool + k] = inert ? sentinel : (int32_t) sq.cells[j + k].second;
            }

            if (st.is_new[ip] == st.generation) {
                GGML_ASSERT(i_new < n_new);
                for (uint32_t k = 0; k < kpool; ++k) {
                    nidx[(size_t) i_new*kpool + k] = (int32_t) gcell(sq, sq.cells[j + k].second);
                }
                nrep[i_new] = gcell(sq, rep);
                if (npos != nullptr) {
                    // a pooled key is rotated to the M-RoPE position of its first member
                    const uint32_t c = sq.cells[j].second;
                    const auto &   e = env.idx->get_cells(s).ext_get(c);
                    npos[0*n_new_g + i_new] = sq.cells[j].first;
                    npos[1*n_new_g + i_new] = e.y;
                    npos[2*n_new_g + i_new] = e.x;
                    npos[3*n_new_g + i_new] = sq.cells[j].first;
                }
                ++i_new;
            }

            pool_end.push_back(sq.cells[j + kpool - 1].first);
        }
    }
    GGML_ASSERT(i_new == n_new);

    // Padded entries re-pool cells whose pooled slot is never read: only the reps of complete pools are read.
    // Each entry takes its own cell, entries sharing one would write it from several threads in the scatter.
    if (n_new_g > n_new) {
        std::vector<int64_t> reps(pcell, pcell + pool_end.size());
        // one sequence filled in order has its reps in order already
        if (!std::is_sorted(reps.begin(), reps.end())) {
            std::sort(reps.begin(), reps.end());
        }

        int64_t pad_cell = 0;
        for (uint32_t i = n_new; i < n_new_g; ++i, ++pad_cell) {
            while (std::binary_search(reps.begin(), reps.end(), pad_cell)) {
                ++pad_cell;
            }
            GGML_ASSERT(pad_cell < (int64_t) kv_size*n_stream_kv);
            for (uint32_t k = 0; k < kpool; ++k) {
                nidx[(size_t) i*kpool + k] = (int32_t) pad_cell;
            }
            nrep[i] = pad_cell;
        }
    }

    const uint32_t n_pool_real = (uint32_t) pool_end.size();
    for (uint32_t ip = n_pool_real; ip < n_pool; ++ip) {
        pcell[ip] = (int32_t) dummy_cell; // pool_cells always addresses the K storage
        for (uint32_t k = 0; k < kpool; ++k) {
            pidx[(size_t) ip*kpool + k] = sentinel;
        }
    }

    // the rest fills the selection inputs
    if (!has_sel) {
        return;
    }

    tm_list.stop();

    llama_host_timer tm_mask(LLAMA_HOST_INPUT_KPOOL_MASK, (int64_t) n_pool*n_tokens, timed);

    // a pool is visible when it belongs to the token's sequence and ends at or before it
    auto fill_mask = [&](auto * data) {
        using T = std::remove_pointer_t<decltype(data)>;
        const T keep = llama_cast<T>(0.0f);
        const T drop = llama_cast<T>(-INFINITY);

        for (uint32_t i = 0; i < n_tokens; ++i) {
            const llama_seq_id s = ubatch->seq_id[i][0];
            const llama_pos    p = ubatch->pos[i];

            T * row = data + (size_t) i*n_pool;
            std::fill(row, row + n_pool, drop);

            const uint32_t p0 = seq_pool_start[s];
            const uint32_t p1 = p0 + (uint32_t) lay.seqs[s].pools.size();
            const uint32_t nv = by_order ? std::min(p1 - p0, (uint32_t) ((rank[i] + 1)/kpool)) :
                (uint32_t) (std::upper_bound(pool_end.begin() + p0, pool_end.begin() + p1, p) - (pool_end.begin() + p0));
            std::fill(row + p0, row + p0 + nv, keep);

            // Finite visible pools occupy the first min(nv, n_top) ranked slots.
            if (gm != nullptr) {
                const uint32_t nvc = std::min(nv, n_top);
                float * grow = gm + (size_t) i*n_sel;
                std::fill(grow,                        grow + (size_t) nvc*kpool,  0.0f);
                std::fill(grow + (size_t) nvc*kpool,   grow + (size_t) n_top*kpool, -INFINITY);
            }
        }
    };
    if (out.pool_mask_f16) {
        fill_mask((ggml_fp16_t *) out.pool_mask);
    } else {
        fill_mask((float *) out.pool_mask);
    }

    int32_t * tidx = out.tail_idxs;
    for (uint32_t i = 0; i < n_tokens; ++i) {
        const llama_seq_id s = ubatch->seq_id[i][0];
        const llama_pos    p = ubatch->pos[i];
        const auto & sq = lay.seqs[s];

        const uint32_t n_tail = by_order ?
            (uint32_t) ((rank[i] + 1) % kpool) :
            (uint32_t) ((p - sq.pos_min + 1) % (llama_pos) kpool);

        for (uint32_t k = 0; k < kpool - 1; ++k) {
            int32_t cell = sentinel;
            bool    real = false;
            if (k < n_tail && by_order) {
                const uint32_t c = sq.cells[rank[i] - k].second;
                cell = (int32_t) c;
                real = true;
            } else if (k < n_tail) {
                const llama_pos pt = p - (llama_pos) k;
                auto it = std::lower_bound(sq.cells.begin(), sq.cells.end(), std::make_pair(pt, 0u));
                if (it != sq.cells.end() && it->first == pt) {
                    cell = (int32_t) it->second;
                    real = true;
                }
            }
            tidx[(size_t) i*(kpool - 1) + k] = cell;

            if (gm != nullptr && n_sel % kpool != 0) {
                gm[(size_t) i*n_sel + (size_t) n_top*kpool + k] = real ? 0.0f : -INFINITY;
            }
        }
    }
}

// Whether kpool_inputs_fast() handles the case: one stream, pools in sequence order, no selection mask (qwen4exp).
bool kpool_inputs_fast_ok(const kpool_env & env, const llama_memory_hybrid_idx::kpool_state & st, const kpool_out & out) {
    return env.n_stream_kv == 1 && env.by_order && out.sel_mask == nullptr && st.new_pools.size() == st.n_new;
}

// The inputs kpool_inputs_ref() makes, without its pass over all the pools: the pool lists are copied from the
// kept ones, the new pools come from the state, and a mask row is written once.
void kpool_inputs_fast(const kpool_env & env, const llama_memory_hybrid_idx::kpool_layout & lay,
        const llama_memory_hybrid_idx::kpool_state & st, llama_memory_hybrid_idx::kpool_lists & lists,
        const llama_ubatch * ubatch, const kpool_out & out) {
    GGML_ASSERT(kpool_inputs_fast_ok(env, st, out));

    const bool has_sel = out.pool_cells != nullptr;

    const uint32_t kpool    = env.kpool;
    const uint32_t kv_size  = env.kv_size;
    const uint32_t n_tokens = ubatch->n_tokens;
    const uint32_t n_pool   = out.n_pool;
    const uint32_t n_new    = st.n_new;
    const uint32_t n_new_g  = st.n_new_g;

    llama_host_timer tm_list(LLAMA_HOST_INPUT_KPOOL_LIST, st.n_pool_real);

    kpool_lists_update(lists, lay, kpool, kv_size, env.cov);

    // LLAMA_KPOOL_VERIFY: the kept lists, before the asserts below read them. Booked as a check, not as list time
    if (llama_kpool_verify()) {
        tm_list.pause();
        {
            llama_host_timer tm(LLAMA_HOST_INPUT_VERIFY);

            kpool_lists_verify(lists, lay, kpool, kv_size);
        }
        tm_list.resume();

        if (env.cov != nullptr) {
            env.cov->add(LLAMA_COV_VERIFY_LISTS);
        }
    }

    auto gcell = [&](const llama_memory_hybrid_idx::kpool_layout::seq & sq, uint32_t cell) {
        return (int64_t) sq.strm*kv_size + cell;
    };

    // a cell of this ubatch, written before any read, so the padded pools read a finite K row
    int64_t dummy_cell = 0;
    {
        const llama_seq_id s = ubatch->seq_id[0][0];
        const auto & sq = lay.seqs[s];
        auto it = std::lower_bound(sq.cells.begin(), sq.cells.end(), std::make_pair(ubatch->pos[0], 0u));
        GGML_ASSERT(it != sq.cells.end() && it->first == ubatch->pos[0]);
        dummy_cell = gcell(sq, it->second);
    }

    // a token sees the pools and the tail up to its own rank in the sequence, which its cell pins down
    std::vector<int64_t> rank(n_tokens);
    {
        const auto &   sinfo = *env.sinfo;
        const uint32_t n_tps = (uint32_t) sinfo.size();

        for (uint32_t i = 0; i < n_tokens; ++i) {
            rank[i] = kpool_rank(lay.seqs[ubatch->seq_id[i][0]].cells, ubatch->pos[i], sinfo.idxs[i / n_tps][i % n_tps]);
            GGML_ASSERT(rank[i] >= 0);
        }
    }

    // padding and absent cells point at the n_kv sentinel row, one past the live cells
    const int32_t sentinel = (int32_t) env.n_kv;

    // pools are laid out per sequence
    std::array<uint32_t, LLAMA_MAX_SEQ> seq_pool_start;

    // the lists of the sequence that has pools, when it is the only one
    const llama_memory_hybrid_idx::kpool_lists::seq * ls_one = nullptr;
    uint32_t n_seq_pools = 0;

    uint32_t n_pool_real = 0;
    for (llama_seq_id s = 0; s < LLAMA_MAX_SEQ; ++s) {
        const auto & ls = lists.seqs[s];
        const size_t n  = ls.cells.size();

        GGML_ASSERT(n == lay.seqs[s].pools.size() && ls.idxs.size() == n*kpool);

        seq_pool_start[s] = n_pool_real;

        if (n == 0) {
            continue;
        }

        GGML_ASSERT(n_pool_real + n < n_pool);

        if (has_sel) {
            memcpy(out.pool_cells + n_pool_real,               ls.cells.data(), n*sizeof(int32_t));
            memcpy(out.pool_idxs + (size_t) n_pool_real*kpool, ls.idxs.data(),  n*kpool*sizeof(int32_t));
        }

        n_pool_real += (uint32_t) n;

        ls_one = n_seq_pools++ == 0 ? &ls : nullptr;
    }
    GGML_ASSERT(n_pool_real == st.n_pool_real);

    int32_t * nidx = out.new_pool_idxs;
    int64_t * nrep = out.new_pool_rep;
    int32_t * npos = out.new_pool_pos;

    if (npos != nullptr) {
        std::fill(npos, npos + 4*n_new_g, 0);
    }

    // the pools this ubatch re-pools, in pool order
    uint32_t i_new = 0;
    for (const auto & np : st.new_pools) {
        const auto &   sq = lay.seqs[np.seq];
        const uint32_t j  = sq.pools[np.pi];

        GGML_ASSERT(np.ip == seq_pool_start[np.seq] + np.pi && np.ip < n_pool_real);

        // The pooled key lives in the last member's row.
        const uint32_t rep = sq.cells[j + kpool - 1].second;

        for (uint32_t k = 0; k < kpool; ++k) {
            nidx[(size_t) i_new*kpool + k] = (int32_t) gcell(sq, sq.cells[j + k].second);
        }
        nrep[i_new] = gcell(sq, rep);
        if (npos != nullptr) {
            // a pooled key is rotated to the M-RoPE position of its first member
            const uint32_t c = sq.cells[j].second;
            const auto &   e = env.idx->get_cells(np.seq).ext_get(c);
            npos[0*n_new_g + i_new] = sq.cells[j].first;
            npos[1*n_new_g + i_new] = e.y;
            npos[2*n_new_g + i_new] = e.x;
            npos[3*n_new_g + i_new] = sq.cells[j].first;
        }
        ++i_new;
    }
    GGML_ASSERT(i_new == n_new);

    // Padded entries re-pool cells whose pooled slot is never read: only the reps of complete pools are read.
    // Each entry takes its own cell, entries sharing one would write it from several threads in the scatter.
    if (n_new_g > n_new) {
        // the reps of all the pools in ascending order: the kept list itself for one sequence filled in order
        std::vector<int64_t> reps;
        if (ls_one == nullptr || !ls_one->sorted) {
            ls_one = nullptr;

            reps.reserve(n_pool_real);
            for (const auto & ls : lists.seqs) {
                reps.insert(reps.end(), ls.cells.begin(), ls.cells.end());
            }
            if (!std::is_sorted(reps.begin(), reps.end())) {
                std::sort(reps.begin(), reps.end());
            }
        }

        const auto is_rep = [&](int64_t cell) {
            return ls_one != nullptr ?
                std::binary_search(ls_one->cells.begin(), ls_one->cells.end(), cell) :
                std::binary_search(reps.begin(), reps.end(), cell);
        };

        int64_t pad_cell = 0;
        for (uint32_t i = n_new; i < n_new_g; ++i, ++pad_cell) {
            while (is_rep(pad_cell)) {
                ++pad_cell;
            }
            GGML_ASSERT(pad_cell < (int64_t) kv_size*env.n_stream_kv);
            for (uint32_t k = 0; k < kpool; ++k) {
                nidx[(size_t) i*kpool + k] = (int32_t) pad_cell;
            }
            nrep[i] = pad_cell;
        }
    }

    // the rest fills the selection inputs
    if (!has_sel) {
        return;
    }

    for (uint32_t ip = n_pool_real; ip < n_pool; ++ip) {
        out.pool_cells[ip] = (int32_t) dummy_cell; // pool_cells always addresses the K storage
        for (uint32_t k = 0; k < kpool; ++k) {
            out.pool_idxs[(size_t) ip*kpool + k] = sentinel;
        }
    }

    // env: LLAMA_KPOOL_VERIFY_INJECT
    if (n_pool_real > 0 && llama_kpool_verify_inject() == 5) {
        out.pool_idxs[0] ^= 1;
    }

    tm_list.stop();

    llama_host_timer tm_mask(LLAMA_HOST_INPUT_KPOOL_MASK, (int64_t) n_pool*n_tokens);

    // a pool is visible when it belongs to the token's sequence and ends at or before it
    // a row is written once: the pools before the sequence's, its visible ones, then all the others
    auto fill_mask = [&](auto * data) {
        using T = std::remove_pointer_t<decltype(data)>;
        const T keep = llama_cast<T>(0.0f);
        const T drop = llama_cast<T>(-INFINITY);

        // The mask of a prompt ubatch is large and nearly all keep, which is all zero bits. One memset of the whole
        // mask does not read the memory before writing it, the fill of a row does: so clear it all, then write the drops.
        const size_t n_bytes   = (size_t) n_pool*n_tokens*sizeof(T);
        const T      zero      = T();
        const bool   clear_all = n_bytes >= env.mask_clear_min && memcmp(&keep, &zero, sizeof(T)) == 0;
        if (clear_all) {
            memset(data, 0, n_bytes);

            if (env.cov != nullptr) {
                env.cov->add(LLAMA_COV_INPUTS_MASK_CLEARED);
            }
        }

        for (uint32_t i = 0; i < n_tokens; ++i) {
            const llama_seq_id s = ubatch->seq_id[i][0];

            T * row = data + (size_t) i*n_pool;

            const uint32_t p0 = seq_pool_start[s];
            const uint32_t p1 = p0 + (uint32_t) lay.seqs[s].pools.size();
            const uint32_t nv = std::min(p1 - p0, (uint32_t) ((rank[i] + 1)/kpool));

            std::fill(row, row + p0, drop);
            if (!clear_all) {
                std::fill(row + p0, row + p0 + nv, keep);
            }
            std::fill(row + p0 + nv, row + n_pool, drop);
        }
    };
    if (out.pool_mask_f16) {
        fill_mask((ggml_fp16_t *) out.pool_mask);
    } else {
        fill_mask((float *) out.pool_mask);
    }

    for (uint32_t i = 0; i < n_tokens; ++i) {
        const auto & sq = lay.seqs[ubatch->seq_id[i][0]];

        const uint32_t n_tail = (uint32_t) ((rank[i] + 1) % kpool);

        for (uint32_t k = 0; k < kpool - 1; ++k) {
            out.tail_idxs[(size_t) i*(kpool - 1) + k] = k < n_tail ? (int32_t) sq.cells[rank[i] - k].second : sentinel;
        }
    }
}

// LLAMA_KPOOL_VERIFY: every input that kpool_inputs_fast() wrote must be what the general path makes, byte for byte.
void kpool_inputs_verify(const kpool_env & env, const llama_memory_hybrid_idx::kpool_layout & lay,
        const llama_memory_hybrid_idx::kpool_state & st, const llama_ubatch * ubatch, const kpool_out & out) {
    const bool has_sel = out.pool_cells != nullptr;

    const size_t kpool     = env.kpool;
    const size_t n_tokens  = ubatch->n_tokens;
    const size_t n_pool    = out.n_pool;
    const size_t n_new_g   = st.n_new_g;
    const size_t mask_size = out.pool_mask_f16 ? sizeof(ggml_fp16_t) : sizeof(float);

    // the general path writes to buffers of its own
    std::vector<int32_t> pool_cells   (has_sel ? n_pool : 0);
    std::vector<int32_t> pool_idxs    (has_sel ? n_pool*kpool : 0);
    std::vector<float>   pool_mask    (has_sel ? (n_pool*n_tokens*mask_size + sizeof(float) - 1)/sizeof(float) : 0);
    std::vector<int32_t> tail_idxs    (has_sel ? n_tokens*(kpool - 1) : 0);
    std::vector<int32_t> new_pool_idxs(kpool*n_new_g);
    std::vector<int64_t> new_pool_rep (n_new_g);
    std::vector<int32_t> new_pool_pos (out.new_pool_pos != nullptr ? 4*n_new_g : 0);

    kpool_out ref = out;
    if (has_sel) {
        ref.pool_cells = pool_cells.data();
        ref.pool_idxs  = pool_idxs.data();
        ref.pool_mask  = pool_mask.data();
        ref.tail_idxs  = tail_idxs.data();
    }
    ref.new_pool_idxs = new_pool_idxs.data();
    ref.new_pool_rep  = new_pool_rep.data();
    ref.new_pool_pos  = out.new_pool_pos != nullptr ? new_pool_pos.data() : nullptr;

    kpool_inputs_ref(env, lay, st, ubatch, ref, false);

    const auto check = [&](const char * name, const void * got, const void * want, size_t n, size_t size) {
        if (n == 0 || memcmp(got, want, n*size) == 0) {
            return;
        }

        size_t i = 0;
        while (memcmp((const char *) got + i*size, (const char *) want + i*size, size) == 0) {
            ++i;
        }

        // the bits of the element
        uint64_t v_got  = 0;
        uint64_t v_want = 0;
        memcpy(&v_got,  (const char *) got  + i*size, size);
        memcpy(&v_want, (const char *) want + i*size, size);

        GGML_ABORT("LLAMA_KPOOL_VERIFY: the k-pool input %s differs from the general path at element %zu of %zu: "
                "0x%llx, expected 0x%llx (n_pool = %zu, n_tokens = %zu, n_new = %u / %zu)\n",
                name, i, n, (unsigned long long) v_got, (unsigned long long) v_want, n_pool, n_tokens, st.n_new, n_new_g);
    };

    if (has_sel) {
        check("pool_cells", out.pool_cells, pool_cells.data(), n_pool,               sizeof(int32_t));
        check("pool_idxs",  out.pool_idxs,  pool_idxs.data(),  n_pool*kpool,         sizeof(int32_t));
        check("pool_mask",  out.pool_mask,  pool_mask.data(),  n_pool*n_tokens,      mask_size);
        check("tail_idxs",  out.tail_idxs,  tail_idxs.data(),  n_tokens*(kpool - 1), sizeof(int32_t));
    }
    check("new_pool_idxs", out.new_pool_idxs, new_pool_idxs.data(), kpool*n_new_g, sizeof(int32_t));
    check("new_pool_rep",  out.new_pool_rep,  new_pool_rep.data(),  n_new_g,       sizeof(int64_t));
    if (out.new_pool_pos != nullptr) {
        check("new_pool_pos", out.new_pool_pos, new_pool_pos.data(), 4*n_new_g, sizeof(int32_t));
    }
}

}

llama_memory_hybrid_idx::~llama_memory_hybrid_idx() = default;

const llama_memory_hybrid_idx::kpool_layout & llama_memory_hybrid_idx::kpool_layout_get() const {
    GGML_ASSERT(kpool_lay != nullptr);

    return *kpool_lay;
}

// kpool_build_state() tells the entries of earlier ubatches apart by their generation, so the state can be kept
llama_memory_hybrid_idx::kpool_state & llama_memory_hybrid_idx::kpool_state_batch() {
    if (!kpool_st) {
        kpool_st = std::make_unique<kpool_state>();
        // env: LLAMA_KPOOL_GEN_SEED
        kpool_st->generation = llama_kpool_gen_seed();
    }

    return *kpool_st;
}

llama_memory_hybrid_idx::kpool_lists & llama_memory_hybrid_idx::kpool_lists_get() {
    if (!kpool_lst) {
        kpool_lst = std::make_unique<kpool_lists>();
    }

    return *kpool_lst;
}

// Pools are fixed by the positions relative to the sequence's first one, so the layout survives a plain
// append. A sequence edit can regroup them, and mem_idx_stale tells us it happened.
const llama_memory_hybrid_idx::kpool_layout & llama_memory_hybrid_idx::kpool_layout_update() {
    GGML_ASSERT(mem_idx != nullptr);

    if (!kpool_lay) {
        kpool_lay = std::make_unique<kpool_layout>();
    }

    auto & lay = *kpool_lay;

    const uint32_t kpool       = get_kpool();
    const uint32_t n_stream_kv = mem_idx->get_n_stream();
    const bool     unified     = n_stream_kv == 1;

    lay.n_pool_real = 0;

    for (llama_seq_id s = 0; s < LLAMA_MAX_SEQ; ++s) {
        auto & sq = lay.seqs[s];

        // a non unified cache gives each sequence its own stream, with stream local cell indices
        if (!unified && s >= (llama_seq_id) n_stream_kv) {
            // the count goes on, lists made from the dropped pools must not pass for current
            const uint64_t n_rebuild = sq.n_rebuild + 1;
            sq = kpool_layout::seq();
            sq.n_rebuild = n_rebuild;
            continue;
        }

        const auto & cells = mem_idx->get_cells(unified ? 0 : s);
        const auto & sp    = cells.seq_pos_get(s);

        const uint32_t strm = unified ? 0 : mem_idx->get_stream(s);
        if (sq.strm != strm) {
            // the global cells of its pools move with the stream
            sq.strm = strm;
            sq.n_rebuild++;
        }

        const bool stale = mem_idx_stale[s] != POS_CLEAN;

        bool appended = false;
        if (!stale && !sq.cells.empty() && !sp.empty() &&
                sq.pos_min == sp.begin()->first) {
            for (auto it = sp.upper_bound(sq.cells.back()); it != sp.end(); ++it) {
                sq.cells.push_back(*it);
                appended = true;
            }
        }

        // the appended tail accounts for every cell only if nothing before it was dropped, but an edit can
        // regroup a sequence without changing its cell count, so a stale sequence must rebuild regardless
        if (sq.cells.size() != sp.size() || stale) {
            kpool_seq_reset(sq, sp);

            if (!sp.empty()) {
                cov.add(stale ? LLAMA_COV_LAYOUT_RESET_STALE : LLAMA_COV_LAYOUT_RESET_SIZE);
            }
        } else if (!sp.empty()) {
            cov.add(LLAMA_COV_LAYOUT_APPEND);
        }

        // env: LLAMA_KPOOL_VERIFY_INJECT
        if (appended && !stale && llama_kpool_verify_inject() == 4) {
            sq.cells.push_back(sq.cells.back());
        }

        kpool_seq_scan(sq, kpool, hparams_idx.indexer_kpool_by_order);

        // a clean sequence keeps the layout of its appends and tail truncations, it must still be the rebuilt one
        if (llama_kpool_verify() && !stale) {
            kpool_seq_verify(sq, sp, kpool, hparams_idx.indexer_kpool_by_order, "kpool_layout_update() of a clean sequence", s, -1);

            if (!sp.empty()) {
                cov.add(LLAMA_COV_VERIFY_LAYOUT_APPEND);
            }
        }

        lay.n_pool_real += (uint32_t) sq.pools.size();
    }

    return lay;
}

uint64_t llama_memory_hybrid_idx::kpool_layout_digest() const {
    llama_digest d;

    if (!kpool_lay) {
        return d.h;
    }

    d.add(kpool_lay->n_pool_real);
    for (const auto & sq : kpool_lay->seqs) {
        d.add((uint32_t) sq.pos_min);
        d.add(sq.strm);
        d.add(sq.j_next);

        d.add(sq.cells.size());
        for (const auto & pc : sq.cells) {
            d.add((uint32_t) pc.first);
            d.add(pc.second);
        }

        d.add(sq.pools.size());
        for (const uint32_t j : sq.pools) {
            d.add(j);
        }
    }

    return d.h;
}

int64_t llama_memory_hybrid_idx::kpool_layout_n_keep(llama_seq_id seq_id, llama_pos p0) const {
    if (!kpool_lay || get_kpool() == 0) {
        return -1;
    }

    const uint32_t n_stream_kv = mem_idx->get_n_stream();
    const bool     unified     = n_stream_kv == 1;

    if (!unified && seq_id >= (llama_seq_id) n_stream_kv) {
        return -1;
    }

    const auto & sq = kpool_lay->seqs[seq_id];

    // same cells as kpool_layout_update() reads
    const auto & sp = mem_idx->get_cells(unified ? 0 : seq_id).seq_pos_get(seq_id);

    // the cells are sorted by position, so the ones at or after p0 are the end of the list
    const size_t n_cells = std::lower_bound(sq.cells.begin(), sq.cells.end(), std::make_pair(p0, 0u)) - sq.cells.begin();

    // the kept cells must be the cells the cache has now, else the layout was behind and must rebuild
    if (n_cells == 0 || n_cells != sp.size() || sq.cells[n_cells - 1] != *sp.rbegin() || sq.pos_min != sp.begin()->first) {
        return -1;
    }

    return (int64_t) n_cells;
}

bool llama_memory_hybrid_idx::kpool_layout_truncate(llama_seq_id seq_id, llama_pos p0) {
    const int64_t n_keep = kpool_layout_n_keep(seq_id, p0);
    if (n_keep < 0) {
        cov.add(LLAMA_COV_IDX_TAIL_FALLBACK);

        return false;
    }

    const uint32_t kpool   = get_kpool();
    const size_t   n_cells = (size_t) n_keep;

    auto & lay = *kpool_lay;
    auto & sq  = lay.seqs[seq_id];

    const bool by_order = hparams_idx.indexer_kpool_by_order;

    // the caller leaves the sequence clean, remember the stale position it would have set
    const auto verify = [&]() {
        if (!llama_kpool_verify()) {
            return;
        }

        const bool unified = mem_idx->get_n_stream() == 1;
        kpool_seq_verify(sq, mem_idx->get_cells(unified ? 0 : seq_id).seq_pos_get(seq_id), kpool, by_order,
                "after a tail seq_rm", seq_id, p0);

        mem_idx_stale_skip[seq_id] = std::min(mem_idx_stale_skip[seq_id], p0);

        cov.add(LLAMA_COV_VERIFY_LAYOUT_CUT);
    };

    if (n_cells == sq.cells.size()) {
        cov.add(LLAMA_COV_IDX_TAIL_NOOP);

        verify();

        return true; // nothing was removed
    }

    const size_t n_cells_old = sq.cells.size();
    const size_t n_pools_old = sq.pools.size();

    sq.cells.resize(n_cells);

    // a pool stays if all its cells do. the pool scan passed the end of the last such pool,
    // so going on from there gives what a scan of the kept cells from 0 gives
    // env: LLAMA_KPOOL_VERIFY_INJECT=1, keep one pool too many: the first one that had to go
    const bool inject_pool = llama_kpool_verify_inject() == 1;
    const std::vector<uint32_t> pools_old = inject_pool ? sq.pools : std::vector<uint32_t>();

    while (!sq.pools.empty() && (size_t) sq.pools.back() + kpool > n_cells) {
        sq.pools.pop_back();
    }

    if (inject_pool && sq.pools.size() < n_pools_old) {
        sq.pools.push_back(pools_old[sq.pools.size()]);
    }
    sq.j_next = sq.pools.empty() ? 0 : (size_t) sq.pools.back() + kpool;

    // the kept lists lose the dropped pools here, before other pools can take their indices
    if (kpool_lst && kpool_lists_seq_cut(kpool_lst->seqs[seq_id], sq.pools.size(), kpool)) {
        cov.add(LLAMA_COV_LISTS_CUT);
    }

    kpool_seq_scan(sq, kpool, by_order);

    GGML_ASSERT(sq.pools.size() <= n_pools_old);
    lay.n_pool_real -= (uint32_t) (n_pools_old - sq.pools.size());

    // the cut is between two pools when the kept cells end with a complete pool
    const size_t n_pools_cut = n_pools_old - sq.pools.size();
    cov.add(n_pools_cut == 0 ? LLAMA_COV_IDX_TAIL_CUT_TAILONLY :
            sq.j_next == n_cells ? LLAMA_COV_IDX_TAIL_CUT_POOL_BOUNDARY : LLAMA_COV_IDX_TAIL_CUT_POOL_INSIDE);
    cov.max(LLAMA_COV_IDX_TAIL_MAX_CELLS, (int64_t) (n_cells_old - n_cells));
    cov.max(LLAMA_COV_IDX_TAIL_MAX_POOLS, (int64_t) n_pools_cut);

    verify();

    return true;
}

// mirrors seq_rm() with p1 < 0, cache by cache
bool llama_memory_hybrid_idx::seq_rm_tail_is_noop(llama_seq_id seq_id, llama_pos p0) const {
    // env: LLAMA_KPOOL_VERIFY_INJECT, a wrong yes while there are cells to remove
    if (llama_kpool_verify_inject() == 3 && seq_id >= 0 && (uint32_t) seq_id < get_mem_attn()->get_n_seq_max() &&
            get_mem_attn()->seq_pos_max(seq_id) >= p0) {
        return true;
    }

    // also checks 0 <= seq_id < n_seq_max and p0 > 0
    if (!get_mem_recr()->seq_rm_tail_is_noop(seq_id, p0)) {
        cov.add(LLAMA_COV_NOOP_FALSE_RECURRENT);

        return false;
    }

    if (mem_idx) {
        if (seq_id >= (llama_seq_id) LLAMA_MAX_SEQ || mem_idx_stale[seq_id] != POS_CLEAN) {
            cov.add(LLAMA_COV_NOOP_FALSE_STALE);

            return false; // seq_rm() would lower the stale position
        }

        // seq_rm() takes its tail path, and that path must find the layout complete below p0
        if (mem_idx->seq_pos_min(seq_id) < 0 || mem_idx->seq_pos_max(seq_id) >= p0) {
            cov.add(LLAMA_COV_NOOP_FALSE_POS);

            return false;
        }

        const int64_t n_keep = kpool_layout_n_keep(seq_id, p0);
        if (n_keep < 0 || (size_t) n_keep != kpool_lay->seqs[seq_id].cells.size()) {
            cov.add(LLAMA_COV_NOOP_FALSE_LAYOUT);

            return false;
        }
    }

    const bool res = get_mem_attn()->seq_pos_max(seq_id) < p0;

    cov.add(res ? LLAMA_COV_NOOP_TRUE : LLAMA_COV_NOOP_FALSE_ATTENTION);

    return res;
}

void llama_memory_hybrid_idx::seq_rm_tail_verify_noop(llama_seq_id seq_id, llama_pos p0) {
    struct state {
        uint64_t    recr;
        uint64_t    idx;
        uint64_t    attn;
        uint64_t    layout;
        stale_pos_t stale;
    };

    const auto get_state = [&]() {
        return state {
            get_mem_recr()->meta_digest(),
            mem_idx ? mem_idx->meta_digest() : 0,
            get_mem_attn()->meta_digest(),
            kpool_layout_digest(),
            mem_idx_stale,
        };
    };

    const state before = get_state();

    // seq_rm() notes its position for the checks of the next batch, the skipped call does not: put it back after
    const stale_pos_t stale_skip = mem_idx_stale_skip;

    // the server skipped this call: count the check, not the paths the call takes
    const coverage_saved cov_saved = coverage_save();

    const bool ok = seq_rm(seq_id, p0, -1);

    const state after = get_state();

    mem_idx_stale_skip = stale_skip;

    coverage_restore(cov_saved);
    cov.add(LLAMA_COV_VERIFY_NOOP);

    if (!ok || after.recr != before.recr || after.idx != before.idx || after.attn != before.attn ||
            after.layout != before.layout || after.stale != before.stale) {
        GGML_ABORT("LLAMA_KPOOL_VERIFY: seq_rm(seq_id = %d, p0 = %d, p1 = -1) was skipped as a no-op, but it changes the memory: "
                "returned %d, changed: recurrent cells / tail / rs_idx = %d, indexer cells / seq_pos = %d, attention cells / seq_pos = %d, "
                "pool layout = %d, stale flag = %d\n",
                seq_id, p0, (int) ok,
                (int) (after.recr   != before.recr),
                (int) (after.idx    != before.idx),
                (int) (after.attn   != before.attn),
                (int) (after.layout != before.layout),
                (int) (after.stale  != before.stale));
    }
}

llama_memory_hybrid_idx_context::llama_memory_hybrid_idx_context(llama_memory_status status) :
    llama_memory_hybrid_context(status) {}

llama_memory_hybrid_idx_context::llama_memory_hybrid_idx_context(llama_memory_hybrid_idx * mem) :
    llama_memory_hybrid_context(mem),
    mem(mem),
    // graph reservation walks a full context, and qwen4exp builds the sparse attention only when this is set
    // without it the reserved worst case is the dense graph, so ggml-alloc must grow the buffer on the first decode
    ns_ubatch(mem->get_mem_idx() == nullptr ?
        std::vector<uint32_t>() : std::vector<uint32_t>{ mem->get_mem_idx()->get_n_stream() }),
    ctx_idx(mem->get_mem_idx() == nullptr ? nullptr :
        new llama_kv_cache_context(mem->get_mem_idx())) {
    if (kpool_track()) {
        mem->kpool_layout_update();
        auto st = kpool_build_sizes();
        const auto * idx = mem->get_mem_idx();
        const uint64_t n_pool_max = uint64_t(idx->get_size() / mem->get_kpool()) * idx->get_n_seq_max();
        GGML_ASSERT(n_pool_max <= UINT32_MAX - 64);
        st.n_pool_real = std::max(st.n_pool_real, uint32_t(n_pool_max));
        st.n_new   = st.n_pool_real;
        st.n_new_g = std::max(st.n_new, 1u);
        kpool_st_full = std::make_unique<kpool_state>(std::move(st));
        kpool_st = kpool_st_full.get();
        i_kpool  = 0;
    }
}

llama_memory_hybrid_idx_context::llama_memory_hybrid_idx_context(
        llama_memory_hybrid_idx * mem,
                  llama_context * lctx,
                           bool   optimize) :
    llama_memory_hybrid_context(mem, lctx, optimize),
    mem(mem),
    // update() applies a pending cross-stream seq_cp, else the copy keeps stale indexer keys
    ctx_idx(mem->get_mem_idx() == nullptr ? nullptr :
        mem->get_mem_idx()->init_update(lctx, optimize)) {}

llama_memory_hybrid_idx_context::llama_memory_hybrid_idx_context(
        llama_memory_hybrid_idx * mem,
                slot_info_vec_t   sinfos_attn,
                slot_info_vec_t   sinfos_idx,
      std::vector<llama_ubatch>   ubatches) :
    // note: the base copies the ubatches; ctx_idx gets a copy of its own
    llama_memory_hybrid_context(mem, std::move(sinfos_attn), ubatches),
    mem(mem),
    ns_ubatch(llama_memory_hybrid_idx_ns(sinfos_idx)),
    sinfos_kpool(mem->get_mem_idx() != nullptr && mem->get_kpool() > 0 && mem->get_kpool_by_order() ? sinfos_idx : slot_info_vec_t()),
    ctx_idx(mem->get_mem_idx() == nullptr ? nullptr :
        new llama_kv_cache_context(mem->get_mem_idx(), std::move(sinfos_idx), ubatches)) {
    // Sequence edits force the touched positions to re-pool.
    mem_idx_stale_batch = mem->mem_idx_stale_get();

    mem_idx_stale_skip_batch = mem->mem_idx_stale_skip_get();
}

llama_memory_hybrid_idx_context::~llama_memory_hybrid_idx_context() = default;

bool llama_memory_hybrid_idx_context::next() {
    // Clear only after a successful ubatch.
    if (i_cur == 0 && mem != nullptr) {
        mem->mem_idx_stale_clear();
    }

    if (ctx_idx) {
        ctx_idx->next();
    }

    ++i_cur;

    return llama_memory_hybrid_context::next();
}

bool llama_memory_hybrid_idx_context::apply() {
    bool res = llama_memory_hybrid_context::apply();

    if (ctx_idx) {
        res = res & ctx_idx->apply();
    }

    // Extend the pool layout with this ubatch's cells, then pick what it must re-pool.
    if (res && kpool_track()) {
        mem->kpool_layout_update();
        kpool_st = &mem->kpool_state_batch();
        kpool_build_state(get_ubatch());
        i_kpool  = i_cur;
    }

    return res;
}

bool llama_memory_hybrid_idx_context::kpool_track() const {
    // Derived from mem instead of being cached.
    return mem != nullptr && mem->get_mem_idx() != nullptr && mem->get_kpool() > 0 && !ns_ubatch.empty();
}

const llama_kv_cache_context * llama_memory_hybrid_idx_context::get_idx() const {
    return static_cast<const llama_kv_cache_context *>(ctx_idx.get());
}

uint32_t llama_memory_hybrid_idx_context::get_n_stream() const {
    GGML_ASSERT(i_cur < ns_ubatch.size());

    return ns_ubatch[i_cur];
}

llama_memory_hybrid_idx_context::kpool_access::kpool_access(ggml_context * ctx, ggml_tensor * k, int64_t n_embd) : ctx(ctx) {
    // rows are the per-token part (glm5-next: key | gate, qwen4exp: key), then the pooled key
    const int64_t n_tok = k->ne[0] - n_embd;
    GGML_ASSERT(n_tok > 0 && n_tok % n_embd == 0);

    const int64_t n_cells = k->ne[1]*k->ne[2];

    // Pool indices can refer to other streams. Revisit these full-storage views if that changes:
    // https://github.com/ggml-org/llama.cpp/pull/27773#discussion_r4130905603
    key_gate = ggml_view_2d(ctx, k, n_tok,  n_cells, k->nb[1], 0);
    pooled   = ggml_view_2d(ctx, k, n_embd, n_cells, k->nb[1], ggml_row_size(k->type, n_tok));
}

ggml_tensor * llama_memory_hybrid_idx_context::kpool_access::gather_key_gate(ggml_tensor * idxs) const {
    return ggml_get_rows(ctx, key_gate, idxs);
}

ggml_tensor * llama_memory_hybrid_idx_context::kpool_access::scatter_pooled(ggml_tensor * values, ggml_tensor * idxs) const {
    return ggml_set_rows(ctx, pooled, values, idxs);
}

ggml_tensor * llama_memory_hybrid_idx_context::kpool_access::gather_pooled(ggml_tensor * idxs) const {
    return ggml_get_rows(ctx, pooled, idxs);
}

llama_memory_hybrid_idx_context::kpool_access llama_memory_hybrid_idx_context::get_kpool_access(
        ggml_context * ctx, int32_t il, int64_t n_embd) const {
    GGML_ASSERT(mem != nullptr && mem->get_mem_idx() != nullptr);

    return kpool_access(ctx, mem->get_mem_idx()->get_k_storage(il), n_embd);
}

void llama_memory_hybrid_idx_context::state_write_ubatch_rows(llama_io_write_i & io) const {
    const auto & ubatch = get_ubatch();

    const auto * attn = mem->get_mem_attn();
    const auto * idx  = mem->get_mem_idx();

    // per stream, the cells of the tokens of the ubatch
    std::map<uint32_t, std::vector<uint32_t>> cells_attn;
    for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
        const llama_seq_id s  = ubatch.seq_id[i][0];
        const auto &       sp = attn->get_cells(s).seq_pos_get(s);

        for (auto it = sp.lower_bound({ ubatch.pos[i], 0 }); it != sp.end() && it->first == ubatch.pos[i]; ++it) {
            cells_attn[attn->get_stream(s)].push_back(it->second);
        }
    }

    // the indexer rows also take the pooled keys: the reps of the pools to re-pool, then the padded entries
    auto cells_idx = cells_attn;
    if (kpool_track()) {
        const auto & st  = kpool_cur();
        const auto & lay = mem->kpool_layout_get();

        const uint32_t kpool   = mem->get_kpool();
        const int64_t  kv_size = idx->get_size();

        for (const auto & np : st.new_pools) {
            const auto & sq = lay.seqs[np.seq];
            cells_idx[sq.strm].push_back(sq.cells[sq.pools[np.pi] + kpool - 1].second);
        }

        if (st.n_new_g > st.n_new) {
            // as the input functions pick them: the lowest cells that hold no pooled key
            std::vector<int64_t> reps;
            for (const auto & sq : lay.seqs) {
                for (const uint32_t j : sq.pools) {
                    reps.push_back((int64_t) sq.strm*kv_size + sq.cells[j + kpool - 1].second);
                }
            }
            std::sort(reps.begin(), reps.end());

            int64_t pad_cell = 0;
            for (uint32_t i = st.n_new; i < st.n_new_g; ++i, ++pad_cell) {
                while (std::binary_search(reps.begin(), reps.end(), pad_cell)) {
                    ++pad_cell;
                }
                cells_idx[(uint32_t) (pad_cell / kv_size)].push_back((uint32_t) (pad_cell % kv_size));
            }
        }
    }

    const auto write = [&](const llama_kv_cache * kv, std::map<uint32_t, std::vector<uint32_t>> & cells) {
        for (auto & [strm, c] : cells) {
            std::sort(c.begin(), c.end());
            c.erase(std::unique(c.begin(), c.end()), c.end());

            const uint64_t n_cells = c.size();
            io.write(&strm,    sizeof(strm));
            io.write(&n_cells, sizeof(n_cells));

            kv->state_write_rows(io, strm, c);
        }
    };

    write(attn, cells_attn);

    if (idx != nullptr) {
        write(idx, cells_idx);
    }
}

// k-pool DSA indexer (glm5-next, qwen4exp QSA)

// Sizes only, used by the full cache context so get_n_kpool() works during graph reserve.
llama_memory_hybrid_idx_context::kpool_state llama_memory_hybrid_idx_context::kpool_build_sizes() const {
    const auto & lay = mem->kpool_layout_get();

    kpool_state st;
    st.n_pool_real = lay.n_pool_real;

    return st;
}

// Which pools this ubatch must re-pool.
// Pool cache lifecycle:
// 1. cpy_k writes each token's key | gate into its idx cache row, pooled slot are zeroed.
// 2. This marks the pools the ubatch touches or completes as new, during decode that's one pool every kpool tokens, zero elsewise.
// 3. The graph pools only the new pools and set_rows each result into the pooled slot of the pool's last member row.
// 4. All pools are gathered in one get_rows via pool_cells, fresh ones just written, older ones from whatever batch last wrote them.
// A seq_* edit regroups the pools from the edited position on, so it stales them and the first ubatch of the next batch
// rebuilds them from the still-valid key | gate rows, rewriting the (possibly different) rep rows.
// Orphaned pooled slots are never cleared, a slot is only ever read through pool_cells, which follows the current grouping.
void llama_memory_hybrid_idx_context::kpool_build_state(const llama_ubatch & ubatch) {
    auto & st = *kpool_st;

    kpool_mark_state(st, ubatch, &mem->cov);

    if (!llama_kpool_verify()) {
        return;
    }

    const auto & lay = mem->kpool_layout_get();

    const uint32_t kv_size = mem->get_mem_idx()->get_size();
    const uint32_t kpool   = mem->get_kpool();

    // a tail seq_rm sets no stale position, as the tokens of this ubatch mark the pools it would add: check that
    if (i_cur == 0) {
        for (llama_seq_id s = 0; s < LLAMA_MAX_SEQ; ++s) {
            const llama_pos stale_from = mem_idx_stale_skip_batch[s];
            if (stale_from == llama_memory_hybrid_idx::POS_CLEAN) {
                continue;
            }

            const auto & sq = lay.seqs[s];

            auto first = std::lower_bound(sq.pools.begin(), sq.pools.end(), stale_from,
                    [&](uint32_t j, llama_pos p) { return sq.cells[j + kpool - 1].first < p; });
            for (auto it = first; it != sq.pools.end(); ++it) {
                const size_t rep = (size_t) sq.strm*kv_size + sq.cells[*it + kpool - 1].second;
                if (st.rep_gen[rep] != st.generation) {
                    GGML_ABORT("LLAMA_KPOOL_VERIFY: pool %zu of seq_id %d ends at pos %d, at or after the tail seq_rm at pos %d, "
                            "but no token of the next ubatch re-pools it\n",
                            (size_t) (it - sq.pools.begin()), s, sq.cells[*it + kpool - 1].first, stale_from);
                }

                mem->cov.add(LLAMA_COV_VERIFY_STALE_SKIP_POOLS);
            }
        }
    }

    // the state is kept across ubatches and batches: it must mark what a state made from nothing marks
    kpool_state ref;
    kpool_mark_state(ref, ubatch, nullptr);

    const bool same_sizes = ref.n_pool_real == st.n_pool_real && ref.n_new == st.n_new && ref.n_new_g == st.n_new_g &&
        ref.new_pools.size() == st.new_pools.size() && ref.is_new.size() == st.is_new.size() && ref.rep_gen.size() == st.rep_gen.size();

    size_t n_diff_list = 0;
    size_t n_diff_pool = 0;
    size_t n_diff_rep  = 0;
    if (same_sizes) {
        for (size_t i = 0; i < st.new_pools.size(); ++i) {
            const auto & a = st.new_pools[i];
            const auto & b = ref.new_pools[i];
            n_diff_list += a.ip != b.ip || a.seq != b.seq || a.pi != b.pi;
        }
        for (size_t i = 0; i < st.is_new.size(); ++i) {
            n_diff_pool += (st.is_new[i] == st.generation) != (ref.is_new[i] == ref.generation);
        }
        for (size_t i = 0; i < st.rep_gen.size(); ++i) {
            n_diff_rep += (st.rep_gen[i] == st.generation) != (ref.rep_gen[i] == ref.generation);
        }
    }

    if (!same_sizes || n_diff_list + n_diff_pool + n_diff_rep > 0) {
        GGML_ABORT("LLAMA_KPOOL_VERIFY: the kept k-pool state differs from a state made from nothing: "
                "n_pool_real %u / %u, n_new %u / %u, n_new_g %u / %u, new_pools %zu / %zu (kept / anew), "
                "entries that differ: new_pools %zu, marked pools %zu, marked reps %zu (generation %u, ubatch %zu of the batch)\n",
                st.n_pool_real, ref.n_pool_real, st.n_new, ref.n_new, st.n_new_g, ref.n_new_g, st.new_pools.size(), ref.new_pools.size(),
                n_diff_list, n_diff_pool, n_diff_rep, st.generation, i_cur);
    }

    mem->cov.add(LLAMA_COV_VERIFY_STATE);
}

// Mark in st the pools the ubatch must re-pool. st is the kept state or an empty one, the marks are the same.
// cov: where to count the paths taken, can be null
void llama_memory_hybrid_idx_context::kpool_mark_state(kpool_state & st, const llama_ubatch & ubatch, llama_cov * cov) const {
    const auto & lay = mem->kpool_layout_get();

    const auto *   idx     = mem->get_mem_idx();
    const uint32_t kv_size = idx->get_size();
    const uint32_t kpool   = mem->get_kpool();

    if (cov != nullptr && !st.rep_gen.empty()) {
        cov->add(LLAMA_COV_STATE_REUSED);
    }

    st.n_pool_real = lay.n_pool_real;
    st.n_new       = 0;
    st.new_pools.clear();
    if (++st.generation == 0) {
        std::fill(st.is_new.begin(),  st.is_new.end(),  0);
        std::fill(st.rep_gen.begin(), st.rep_gen.end(), 0);
        st.generation = 1;

        if (cov != nullptr) {
            cov->add(LLAMA_COV_STATE_GEN_WRAP);
        }
    }
    st.is_new.resize(lay.n_pool_real, 0);
    st.rep_gen.resize((size_t) kv_size*idx->get_n_stream(), 0);

    std::array<uint32_t, LLAMA_MAX_SEQ> pool_start;

    // a pool is marked once per rep: sequences sharing cells (a seq_cp, or tokens decoded for several sequences)
    // share their pools, whose single pooled row they all read through pool_cells, so the scatter rows stay unique
    auto mark = [&](llama_seq_id s, size_t k) {
        const auto & sq  = lay.seqs[s];
        const size_t rep = (size_t) sq.strm*kv_size + sq.cells[sq.pools[k] + kpool - 1].second;
        if (st.rep_gen[rep] != st.generation) {
            st.rep_gen[rep] = st.generation;
            st.is_new[pool_start[s] + k] = st.generation;
            st.new_pools.push_back({ pool_start[s] + (uint32_t) k, s, (uint32_t) k });
            ++st.n_new;
        }
    };

    uint32_t ip = 0;
    for (llama_seq_id s = 0; s < LLAMA_MAX_SEQ; ++s) {
        const auto & sq = lay.seqs[s];
        pool_start[s] = ip;
        ip += (uint32_t) sq.pools.size();

        // A sequence edit invalidates only pools ending after the edited position.
        const llama_pos stale_from = i_cur == 0 ?
            mem_idx_stale_batch[s] : llama_memory_hybrid_idx::POS_CLEAN;
        if (stale_from == llama_memory_hybrid_idx::POS_CLEAN) {
            continue;
        }

        auto first = std::lower_bound(sq.pools.begin(), sq.pools.end(), stale_from,
                [&](uint32_t j, llama_pos p) { return sq.cells[j + kpool - 1].first < p; });
        for (auto it = first; it != sq.pools.end(); ++it) {
            mark(s, it - sq.pools.begin());
        }
    }
    GGML_ASSERT(ip == st.is_new.size());

    if (cov != nullptr) {
        cov->add(LLAMA_COV_REPOOL_STALE_POOLS, st.n_new);
    }

    // in order mode a token's cell gives its rank, and the rank its pool: positions cannot, as an image shares one
    const bool by_order = mem->get_kpool_by_order();
    const auto *   sinfo = by_order ? &sinfos_kpool[i_cur] : nullptr;
    const uint32_t n_tps = by_order ? (uint32_t) sinfo->size() : 0;

    for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
        const llama_pos p = ubatch.pos[i];
        for (int32_t k = 0; k < ubatch.n_seq_id[i]; ++k) {
            const llama_seq_id s = ubatch.seq_id[i][k];
            const auto & sq = lay.seqs[s];
            if (by_order) {
                const int64_t r = kpool_rank(sq.cells, p, sinfo->idxs[i / n_tps][i % n_tps]);
                GGML_ASSERT(r >= 0);
                if ((size_t) r / kpool < sq.pools.size()) {
                    mark(s, (size_t) r / kpool);
                }
                continue;
            }
            auto it = std::upper_bound(sq.pools.begin(), sq.pools.end(), p,
                    [&](llama_pos pos, uint32_t j) { return pos < sq.cells[j].first; });
            if (it == sq.pools.begin()) {
                continue;
            }
            --it;
            if (p <= sq.cells[*it + kpool - 1].first) {
                mark(s, it - sq.pools.begin());
            }
        }
    }

    // the graph inputs list the new pools in pool order, which is the order of the marks only for one sequence
    const auto by_ip = [](const kpool_state::new_pool & a, const kpool_state::new_pool & b) { return a.ip < b.ip; };
    if (!std::is_sorted(st.new_pools.begin(), st.new_pools.end(), by_ip)) {
        std::sort(st.new_pools.begin(), st.new_pools.end(), by_ip);
    }

    // a ubatch touches at most t_s/kpool + 1 pools per sequence, pad to that bound so the graph keeps its shape
    // as the count moves; reserve sizes the list for every pool the cache can hold, so never pad past n_pool_max
    const uint32_t n_pool_max = kv_size / kpool * idx->get_n_seq_max();
    const uint32_t bound = ubatch.n_tokens/kpool + ubatch.n_seqs_unq;
    st.n_new_g = std::max({st.n_new, 1u, std::min({bound, kpool_pad(st.n_pool_real) - 1, n_pool_max})});

    if (cov != nullptr) {
        cov->max(LLAMA_COV_STATE_MAX_N_NEW, st.n_new);
    }
}

const llama_memory_hybrid_idx_context::kpool_state & llama_memory_hybrid_idx_context::kpool_cur() const {
    GGML_ASSERT(kpool_st != nullptr && i_kpool == i_cur && "k-pool state read before apply()");

    return *kpool_st;
}

uint32_t llama_memory_hybrid_idx_context::get_n_kpool() const {
    return kpool_pad(kpool_cur().n_pool_real);
}

uint32_t llama_memory_hybrid_idx_context::get_n_kpool_new() const {
    return kpool_cur().n_new_g;
}

void llama_memory_hybrid_idx_context::set_input_kpool(ggml_tensor * pool_cells, ggml_tensor * pool_idxs, ggml_tensor * pool_mask, ggml_tensor * tail_idxs,
        ggml_tensor * sel_mask, ggml_tensor * new_pool_idxs, ggml_tensor * new_pool_rep,
        const llama_ubatch * ubatch, ggml_tensor * new_pool_pos) const {
    GGML_ASSERT(mem != nullptr && mem->get_mem_idx() != nullptr);

    // a graph that only re-pools has no selection inputs: all four are null, and so is sel_mask
    const bool has_sel = pool_cells != nullptr;
    GGML_ASSERT(has_sel == (pool_idxs != nullptr) && has_sel == (pool_mask != nullptr) && has_sel == (tail_idxs != nullptr));
    GGML_ASSERT(has_sel || sel_mask == nullptr);

    GGML_ASSERT(!has_sel || ggml_backend_buffer_is_host(pool_cells->buffer));
    GGML_ASSERT(!has_sel || ggml_backend_buffer_is_host(pool_idxs->buffer));
    GGML_ASSERT(!has_sel || ggml_backend_buffer_is_host(pool_mask->buffer));
    GGML_ASSERT(!has_sel || ggml_backend_buffer_is_host(tail_idxs->buffer));

    const uint32_t kpool = mem->get_kpool();
    const uint32_t n_kv  = get_idx()->get_n_kv();

    const auto & st  = kpool_cur();
    const auto & lay = mem->kpool_layout_get();

    const uint32_t n_tokens = ubatch->n_tokens;
    const uint32_t n_pool   = has_sel ? (uint32_t) pool_cells->ne[0] : kpool_pad(st.n_pool_real);
    // the graph always pools at least one entry, padded to a stable bound, see kpool_build_state
    const uint32_t n_new_g  = st.n_new_g;

    const bool by_order = mem->get_kpool_by_order();

    GGML_ASSERT(n_pool == kpool_pad(st.n_pool_real));
    GGML_ASSERT(st.is_new.size() == st.n_pool_real);
    GGML_ASSERT(!has_sel || (pool_mask->ne[0] == (int64_t) n_pool && pool_mask->ne[1] == (int64_t) n_tokens));
    GGML_ASSERT(!has_sel || (tail_idxs->ne[0] == (int64_t) kpool - 1 && tail_idxs->ne[1] == (int64_t) n_tokens));
    GGML_ASSERT(!has_sel || (pool_idxs->ne[0] == (int64_t) kpool && pool_idxs->ne[1] == (int64_t) n_pool));
    GGML_ASSERT(ggml_backend_buffer_is_host(new_pool_idxs->buffer));
    GGML_ASSERT(ggml_nelements(new_pool_idxs) == (int64_t) kpool*n_new_g);
    // the graph always scatters the fresh pooled keys back into the cache, see build_qsa_sel
    GGML_ASSERT(new_pool_rep != nullptr && ggml_backend_buffer_is_host(new_pool_rep->buffer));
    GGML_ASSERT(new_pool_rep->ne[0] == (int64_t) n_new_g);
    if (new_pool_pos != nullptr) {
        GGML_ASSERT(ggml_backend_buffer_is_host(new_pool_pos->buffer));
        GGML_ASSERT(new_pool_pos->ne[0] == 4*(int64_t) n_new_g);
    }

    kpool_env env;
    env.kpool       = kpool;
    env.n_kv        = n_kv;
    env.kv_size     = mem->get_mem_idx()->get_size();
    env.n_stream_kv = mem->get_mem_idx()->get_n_stream();
    env.by_order    = by_order;
    env.idx         = mem->get_mem_idx();
    env.sinfo       = by_order ? &sinfos_kpool[i_cur] : nullptr;
    env.cov         = &mem->cov;

    kpool_out out;
    if (has_sel) {
        out.pool_cells    = (int32_t *) pool_cells->data;
        out.pool_idxs     = (int32_t *) pool_idxs->data;
        out.pool_mask     = pool_mask->data;
        out.pool_mask_f16 = pool_mask->type == GGML_TYPE_F16;
        out.tail_idxs     = (int32_t *) tail_idxs->data;
    }
    if (sel_mask != nullptr) {
        GGML_ASSERT(ggml_backend_buffer_is_host(sel_mask->buffer));
        GGML_ASSERT(sel_mask->type == GGML_TYPE_F32);
        GGML_ASSERT(sel_mask->ne[3] == (int64_t) n_tokens && sel_mask->ne[1] == 1 && sel_mask->ne[2] == 1);
        out.sel_mask = (float *) sel_mask->data;
        out.n_sel    = (uint32_t) sel_mask->ne[0];
    }
    out.new_pool_idxs = (int32_t *) new_pool_idxs->data;
    out.new_pool_rep  = (int64_t *) new_pool_rep->data;
    out.new_pool_pos  = new_pool_pos != nullptr ? (int32_t *) new_pool_pos->data : nullptr;
    out.n_pool        = n_pool;

    // the pool lists change little from one decode call to the next, so they are kept where that is handled
    if (kpool_inputs_fast_ok(env, st, out)) {
        mem->cov.add(LLAMA_COV_INPUTS_FAST);
        if (!has_sel) {
            mem->cov.add(LLAMA_COV_INPUTS_FAST_STORE_ONLY);
            mem->cov.max(LLAMA_COV_STORE_ONLY_MAX_N_NEW, st.n_new);
        }

        kpool_inputs_fast(env, lay, st, mem->kpool_lists_get(), ubatch, out);

        // the kept lists are checked inside, see kpool_inputs_fast()
        if (llama_kpool_verify()) {
            llama_host_timer tm(LLAMA_HOST_INPUT_VERIFY);

            kpool_inputs_verify(env, lay, st, ubatch, out);
            mem->cov.add(LLAMA_COV_VERIFY_INPUTS);
        }

        return;
    }

    mem->cov.add(LLAMA_COV_INPUTS_GENERAL);

    kpool_inputs_ref(env, lay, st, ubatch, out, true);
}
