#include "llama.h"
#include "ggml-backend.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>

int main(int argc, char ** argv) {
    if (argc != 4) return 2;
    llama_backend_init();
    ggml_backend_load_all();
    llama_model_params model_params = llama_model_default_params();
    model_params.no_alloc = true;
    model_params.load_mode = LLAMA_LOAD_MODE_NONE;
    model_params.lazy_mode = LLAMA_LAZY_MODE_OFF;
    model_params.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(argv[1],model_params);
    if (!model) return 3;
    const int expected = std::atoi(argv[2]);
    char ns[80]{};
    if (llama_model_n_layer(model) != expected || llama_model_meta_val_str(model,"qfn.loop.cache_namespace",ns,sizeof(ns))!=64) return 4;
    llama_context_params cp=llama_context_default_params();
    cp.n_ctx = std::atoi(argv[3]);
    cp.n_batch = 1024;
    cp.n_ubatch = 1024;
    cp.n_seq_max = 1;
    cp.type_k = GGML_TYPE_Q4_0;
    cp.type_v = GGML_TYPE_Q4_0;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    auto * ctx=llama_init_from_model(model,cp);
    if (!ctx) return 5;
    std::printf("metadata-only reserve: layers=%d context=%d cache_namespace=%s\n",llama_model_n_layer(model),(int)llama_n_ctx(ctx),ns);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
