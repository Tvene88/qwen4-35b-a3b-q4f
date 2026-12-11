#include "qfn-loop.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <vector>

// A separately generated CPU/PyTorch reference fixture exercises the actual GGML
// operations used during decode and batched prefill, for every trained mixer.
int main(int argc, char ** argv) {
    if (argc != 3) return 2;
    ggml_backend_ptr cpu(ggml_backend_cpu_init());
    qfn_loop_adapter loop(argv[1],ggml_backend_get_device(cpu.get()),48);
    std::ifstream f(argv[2], std::ios::binary);
    constexpr int n = 3;
    constexpr int count = 4*2560*n;
    auto read=[&]() {
        std::vector<float> a(count);
        if(!f.read((char*)a.data(),count*sizeof(float))) throw std::runtime_error("fixture truncated");
        return a;
    };
    auto a=read(), b=read();
    float worst=0;
    int tested=0;
    for(int pass=1;pass<loop.passes;++pass) {
        for(int step=-1;step<16;++step) {
            ggml_context_ptr ctx(ggml_init({32*1024*1024,nullptr,false}));
            auto * x=ggml_new_tensor_3d(ctx.get(),GGML_TYPE_F32,2560,4,n);
            auto * prev=ggml_dup_tensor(ctx.get(),x);
            memcpy(x->data,a.data(),count*sizeof(float)); memcpy(prev->data,b.data(),count*sizeof(float));
            const int start=16+16*pass;
            ggml_tensor * out = step<0 ? loop.entry(ctx.get(),start,x,prev) : loop.mix(ctx.get(),start+step,x,prev);
            auto * graph=ggml_new_graph(ctx.get());
            ggml_build_forward_expand(graph,out);
            if(ggml_graph_compute_with_ctx(ctx.get(),graph,4)!=GGML_STATUS_SUCCESS) return 3;
            auto ref=read();
            for(int i=0;i<count;++i) {
                float error=std::fabs(((float*)out->data)[i]-ref[i]);
                worst=std::max(worst,error);
                if(!std::isfinite(error) || error > 2e-5f + std::fabs(ref[i])*2e-5f) {
                    std::fprintf(stderr,"T%d pass %d step %d cell %d: got %g expected %g\n",loop.passes,pass,step,i,((float*)out->data)[i],ref[i]);
                    return 4;
                }
            }
            ++tested;
        }
    }
    if(f.peek()!=std::ifstream::traits_type::eof()) return 5;
    std::printf("T=%d compared %d trained workspace/mixer graphs, %d FP32 values; max absolute error %.9g\n",loop.passes,tested,tested*count,worst);
}
