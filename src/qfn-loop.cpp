#include "qfn-loop.h"

#include <cstring>
#include "hash/hash.h"
extern "C" {
#include "hash/sha256/sha256.h"
}
#include <fstream>
#include <sstream>
#include <iomanip>
#include <stdexcept>

// QFN-C (loop.version 1) fixed geometry; Qwen4-35B (loop.version 2) reads geometry
// from the overlay metadata so one adapter serves both looped checkpoints.
static constexpr int QFN_H          = 2560;
static constexpr int QFN_HC         = 4;
static constexpr int QFN_CORE_START = 16;
static constexpr int QFN_CORE_END   = 32;
static const char * QFN_SOURCE_SHA   = "021b46c882468bd623b81a887ebd3ed2dcbc4c3a00a53e1ebb3b7c1d21230602";

// Qwen4-35B overlays this engine accepts: sidecar digest, depth, digest of the converted overlay.
// The per-pass gates of a sidecar are folded for one total depth, so each sidecar pairs with one depth.
struct qwen4_overlay_id { const char * source; int passes; const char * overlay; };
static const qwen4_overlay_id QWEN4_OVERLAYS[] = {
    // v2.2 (sliderforthewin/Looped-Qwen4-35B-A3B @ 1574631bdf25566d969a65292cc41234da4228c8)
    {"0ea469a73beed5b4efbe1e629bbd96318e6579055a1c185bcc147655f352cddc", 3, "cae811b50f9a4ce95dfca5c46e2b777039a7616bd7e2f748510ac96fc87e5613"},
    {"2795b9111492ce5a1a4afab373f322f85dd66e1e47d9450642dbb6aa537ab23b", 2, "cc1fdae0386da2100b7f2fb46fa39bac72a87350a7099a30fbcd33355e821d54"},
    // v1.0 (superseded by v2.2). The T=2 file is the pass-1 subset of the T=3 export, not an upstream
    // T=2 export; it stays accepted because the deployed profile of 2026-12-07 names it.
    {"c589e2b94a15703f52f79410dc7d0029502c104d46b4e9c2e6e691ca350ac8fc", 3, "f714f647a839de65b9bd7b6f85681ed7798e019404b560eaf67bf0d857fbe053"},
    {"c589e2b94a15703f52f79410dc7d0029502c104d46b4e9c2e6e691ca350ac8fc", 2, "2a67e7588fefb296d18d034e1a87df847c327bc884fe8ee3a76cb827c6462e6b"},
};

qfn_loop_adapter::qfn_loop_adapter(const char * path, ggml_backend_dev_t dev, int n_real) {
    std::ifstream src(path, std::ios::binary);
    if (!src) throw std::runtime_error("unable to open loop adapter");
    sha256_t hasher;
    sha256_init(&hasher);
    std::vector<unsigned char> chunk(1024*1024);
    while (src.read((char*)chunk.data(),chunk.size()) || src.gcount())
        sha256_update(&hasher,chunk.data(),(size_t) src.gcount());
    if (!src.eof()) throw std::runtime_error("unable to hash loop adapter");
    std::array<unsigned char,32> digest;
    sha256_final(&hasher,digest.data());
    std::ostringstream hex;
    for (auto c : digest) hex << std::hex << std::setfill('0') << std::setw(2) << static_cast<int>(c);
    overlay_sha256 = hex.str();
    ggml_context * raw = nullptr;
    gguf_context_ptr meta(gguf_init_from_file(path, {true, &raw}));
    ctx.reset(raw);
    if (!meta || !ctx) throw std::runtime_error("invalid loop GGUF");
    auto key = [&](const char * name, gguf_type expected) {
        int64_t k = gguf_find_key(meta.get(), name);
        if (k < 0 || gguf_get_kv_type(meta.get(), k) != expected) throw std::runtime_error(std::string("invalid loop metadata: ") + name);
        return k;
    };
    if (strcmp(gguf_get_val_str(meta.get(), key("general.type", GGUF_TYPE_STRING)), "loop_adapter"))
        throw std::runtime_error("not a loop_adapter overlay");
    version      = (int) gguf_get_val_u32(meta.get(), key("loop.version", GGUF_TYPE_UINT32));
    source_sha256 = gguf_get_val_str(meta.get(), key("loop.source_sha256", GGUF_TYPE_STRING));
    passes       = (int) gguf_get_val_u32(meta.get(), key("loop.passes", GGUF_TYPE_UINT32));
    if (passes != 2 && passes != 3) throw std::runtime_error("expected T=2 or T=3 loop overlay");

    if (version == 1) {
        // QFN-C: fixed geometry, pinned overlay digest (the overlay is a shipped artifact).
        if (source_sha256 != QFN_SOURCE_SHA) throw std::runtime_error("incompatible QFN-C loop overlay");
        const char * expected = passes == 2
                ? "93efc8fd5c72a3d167595ccae2ab8c206b9589fca60f16d88093de0b26d5ce45"
                : "8c25f7aa7c60a706fd795097f260da6c904651909c39d2d272152d0b2e7eb2ac";
        if (overlay_sha256 != expected) throw std::runtime_error("loop overlay SHA-256 mismatch");
        H = QFN_H; HC = QFN_HC;
        core_start = QFN_CORE_START; core_end = QFN_CORE_END;
        tail = 8;
    } else if (version == 2) {
        // Qwen4-35B-A3B: geometry from overlay metadata, pinned sidecar and overlay digests.
        bool known = false;
        for (const auto & id : QWEN4_OVERLAYS) {
            known = known || (source_sha256 == id.source && passes == id.passes && overlay_sha256 == id.overlay);
        }
        if (!known) throw std::runtime_error("unknown Qwen4-35B loop overlay (sidecar, depth and overlay SHA-256 must match a pinned set)");
        H          = (int) gguf_get_val_u32(meta.get(), key("loop.hidden_size", GGUF_TYPE_UINT32));
        HC         = (int) gguf_get_val_u32(meta.get(), key("loop.hc_count", GGUF_TYPE_UINT32));
        core_start = (int) gguf_get_val_u32(meta.get(), key("loop.core_start", GGUF_TYPE_UINT32));
        core_end   = (int) gguf_get_val_u32(meta.get(), key("loop.core_end", GGUF_TYPE_UINT32));
        tail = 12;
    } else {
        throw std::runtime_error("unsupported loop overlay version");
    }
    W = H * HC;
    core_size = core_end - core_start;
    if (H <= 0 || HC <= 0 || core_size <= 0 || core_start < 0 || core_end > n_real)
        throw std::runtime_error("invalid loop overlay geometry");

    // Virtual layer map: prelude + looped core (passes) + coda.
    for (int i = 0; i < core_start; ++i) physical.push_back(i);
    for (int p = 0; p < passes; ++p) for (int i = core_start; i < core_end; ++i) physical.push_back(i);
    for (int i = core_end; i < n_real; ++i) physical.push_back(i);
    deltas.resize(physical.size());
    buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), ggml_backend_dev_buffer_type(dev)));
    if (!buf) throw std::runtime_error("could not allocate loop overlay");
    ggml_backend_buffer_set_usage(buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    src.clear();
    std::vector<uint8_t> bytes;
    const size_t start = gguf_get_data_offset(meta.get());
    for (int64_t i=0;i<gguf_get_n_tensors(meta.get());++i) {
        const char * name = gguf_get_tensor_name(meta.get(),i);
        auto * t=ggml_get_tensor(ctx.get(),name);
        if (!t || t->type != GGML_TYPE_F32) throw std::runtime_error("expected FP32 loop tensors");
        bytes.resize(ggml_nbytes(t));
        src.seekg(start + gguf_get_tensor_offset(meta.get(),i));
        if (!src.read((char *)bytes.data(),bytes.size())) throw std::runtime_error("truncated loop overlay");
        ggml_backend_tensor_set(t,bytes.data(),0,bytes.size());
        tensors.emplace(name,t);
    }

    // Validate the overlay tensors against the version's layout.
    if (version == 1) {
        // QFN-C: dense mixing (a mixer at every core layer) + rank-64 layer LoRA at {25,35,45}.
        for (int v=core_end;v<core_start+core_size*passes;++v) {
            auto m="m."+std::to_string(v)+".";
            require(m+"n",W); require(m+"a",W,128); require(m+"b",128,W);
            require(m+"g",W); require(m+"dk",W);
            if ((v-core_end)%core_size==0) {
                auto e="e."+std::to_string(v)+".";
                require(e+"ns",W); require(e+"na",W); require(e+"a",W*2,128);
                require(e+"b",128,W); require(e+"gs",W); require(e+"gm",W);
            }
        }
        for (int i : {25,35,45}) {
            auto d="d."+std::to_string(i)+".";
            require(d+"n",H); require(d+"a",H,64); require(d+"b",64,H);
        }
    } else {
        // Qwen4-35B: one workspace entry per extra pass; sparse mixers only at the
        // QSA-boundary layers (is_mixer), no layer LoRA (the winning checkpoint is zero-LoRA).
        for (int p=1;p<passes;++p) {
            int ev = core_end + (p-1)*core_size;
            auto e="e."+std::to_string(ev)+".";
            require(e+"ns",W); require(e+"na",W); require(e+"a",2*W,128);
            require(e+"b",128,W); require(e+"gs",W); require(e+"gm",W);
        }
        for (int v=core_end;v<core_start+core_size*passes;++v) {
            if (!is_mixer(v)) continue;
            auto m="m."+std::to_string(v)+".";
            require(m+"n",W); require(m+"a",W,128); require(m+"b",128,W);
            require(m+"g",W); require(m+"dk",W);
        }
    }
}

ggml_tensor * qfn_loop_adapter::require(const std::string & key,int x,int y) const {
    auto it = tensors.find(key);
    if (it == tensors.end() || it->second->ne[0]!=x || it->second->ne[1]!=y ||
        it->second->ne[2]!=1 || it->second->ne[3]!=1) throw std::runtime_error("missing or incompatible loop tensor " + key);
    return it->second;
}

bool qfn_loop_adapter::is_mixer(int il) const {
    return tensors.count("m."+std::to_string(il)+".a") > 0;
}

void qfn_loop_adapter::bind(int v, const char * name, const ggml_tensor * w) {
    if (!w) throw std::runtime_error(std::string("base lacks QFN-C split projection ")+name);
    const auto prefix="l."+std::to_string(v)+"."+name;
    deltas.at(v).emplace(w,pair{require(prefix+".a",w->ne[0],16),require(prefix+".b",16,w->ne[1])});
}

ggml_tensor * qfn_loop_adapter::flat(ggml_context * g, ggml_tensor * x) const {
    return ggml_reshape_2d(g,ggml_cont(g,x),W,x->ne[2]);
}

// Per-stream RMS over the hidden dim: sqrt(mean(x^2)+eps) -> [1, HC, n].
static ggml_tensor * stream_rms(ggml_context * g, ggml_tensor * x) {
    return ggml_sqrt(g,ggml_scale_bias(g,ggml_mean(g,ggml_sqr(g,x)),1.0f,1e-6f));
}

// rms_match(src, ref) = src * rms(ref)/rms(src), per-stream. src, ref are [H, HC, n].
static ggml_tensor * rms_match(ggml_context * g, ggml_tensor * src, ggml_tensor * ref) {
    return ggml_mul(g,src,ggml_div(g,stream_rms(g,ref),stream_rms(g,src)));
}

ggml_tensor * qfn_loop_adapter::entry(ggml_context * g, int il, ggml_tensor * anchor, ggml_tensor * prev) const {
    const std::string p="e."+std::to_string(il)+".";
    const int n = anchor->ne[2];
    auto * af=flat(g,anchor);
    auto * ns=ggml_mul(g,flat(g,ggml_rms_norm(g,prev,1e-6f)),require(p+"ns",W));
    auto * na=ggml_mul(g,flat(g,ggml_rms_norm(g,anchor,1e-6f)),require(p+"na",W));
    auto * cat=ggml_concat(g,ns,na,0);
    auto * delta=ggml_mul_mat(g,require(p+"b",128,W),ggml_mul_mat(g,require(p+"a",2*W,128),cat));
    ggml_tensor * sh;
    ggml_tensor * dlt;
    if (version == 1) {
        // QFN-C (v3): s_hat = ns * rms(anchor); delta is used unscaled.
        sh  = flat(g,ggml_mul(g,ggml_reshape_3d(g,ns,H,HC,n),stream_rms(g,anchor)));
        dlt = delta;
    } else {
        // Qwen4-35B (v4): s_hat = rms_match(ns, anchor); delta_scaled = rms_match(delta, anchor).
        sh  = flat(g,rms_match(g,ggml_reshape_3d(g,ns,H,HC,n),anchor));
        dlt = flat(g,rms_match(g,ggml_reshape_3d(g,delta,H,HC,n),anchor));
    }
    auto * state=ggml_add(g,af,ggml_mul(g,ggml_sub(g,sh,af),require(p+"gs",W)));
    return ggml_reshape_3d(g,ggml_add(g,state,ggml_mul(g,dlt,require(p+"gm",W))),H,HC,n);
}

ggml_tensor * qfn_loop_adapter::mix(ggml_context * g, int il, ggml_tensor * x, ggml_tensor * prev) const {
    const std::string p="m."+std::to_string(il)+".";
    const int n = x->ne[2];
    auto * xf=flat(g,x);
    auto * u=ggml_mul(g,flat(g,ggml_rms_norm(g,prev,1e-6f)),require(p+"n",W));
    auto * delta=ggml_mul_mat(g,require(p+"b",128,W),ggml_mul_mat(g,require(p+"a",W,128),u));
    ggml_tensor * carried;
    ggml_tensor * dlt;
    if (version == 1) {
        // QFN-C (v3): carried = x*(1+delta_kappa); delta is used unscaled.
        carried = ggml_add(g,xf,ggml_mul(g,xf,require(p+"dk",W)));
        dlt = delta;
    } else {
        // Qwen4-35B (v4): carried = x*one_plus_dkappa (gate pre-folded);
        // delta_scaled = rms_match(delta, x).
        carried = ggml_mul(g,xf,require(p+"dk",W));
        dlt = flat(g,rms_match(g,ggml_reshape_3d(g,delta,H,HC,n),x));
    }
    return ggml_reshape_3d(g,ggml_add(g,carried,ggml_mul(g,dlt,require(p+"g",W))),H,HC,n);
}