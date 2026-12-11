#pragma once

#include "ggml-cpp.h"
#include "gguf.h"
#include <array>
#include <deque>
#include <string>
#include <unordered_map>
#include <vector>

struct qfn_loop_adapter {
    struct pair { ggml_tensor * a; ggml_tensor * b; };
    ggml_context_ptr ctx;
    ggml_backend_buffer_ptr buf;
    int passes = 0;
    int version = 1;   // 1 = QFN-C (v3 math), 2 = Qwen4-35B (v4 math: rms_match + delta_rms_match)
    int H = 0, HC = 0, W = 0;
    int core_start = 0, core_end = 0, core_size = 0;
    int tail = 8;      // virtual layers skipped at the end by the expert-visit guard in load_loop_adapter
    std::string overlay_sha256;
    std::string source_sha256;
    std::unordered_map<std::string, ggml_tensor *> tensors;
    std::vector<std::unordered_map<const ggml_tensor *, pair>> deltas;
    std::vector<int> physical;
    // Stable GGML identities for separate sparse transfers, over one immutable weight allocation.
    std::deque<ggml_tensor> expert_visits;
    std::unordered_map<const ggml_tensor *, const ggml_tensor *> physical_experts;

    static ggml_tensor * visit_descriptor(std::deque<ggml_tensor> & descriptors, ggml_tensor * src) {
        if (!src) return nullptr;
        descriptors.push_back(*src);
        return &descriptors.back();
    }

    void bind_expert_visit(ggml_tensor * & weight) {
        if (!weight) return;
        auto * original = weight;
        weight = visit_descriptor(expert_visits, original);
        physical_experts.emplace(weight, original);
    }

    qfn_loop_adapter(const char * path, ggml_backend_dev_t dev, int n_real);
    ggml_tensor * require(const std::string & key, int x, int y = 1) const;
    void bind(int il, const char * name, const ggml_tensor * base);
    ggml_tensor * entry(ggml_context * g, int il, ggml_tensor * anchor, ggml_tensor * prev) const;
    ggml_tensor * mix(ggml_context * g, int il, ggml_tensor * x, ggml_tensor * prev) const;
    bool is_mixer(int il) const;
    ggml_tensor * flat(ggml_context * g, ggml_tensor * x) const;
};
