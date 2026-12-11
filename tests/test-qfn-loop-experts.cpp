#include "qfn-loop.h"
#include "ggml-cpu.h"
#include "ggml-cuda.h"
#include <algorithm>
#include <cstdio>
#include <set>
#include <vector>

namespace {
constexpr int dim = 64;
constexpr int n_experts = 8;

struct transfers {
    std::vector<std::set<int>> rows;
};

// The llama_context scheduler callback transfers the rows requested by the
// first MUL_MAT_ID in the split. Poison all other rows so accidental reuse is
// deterministic instead of depending on the contents of an earlier CUDA buffer.
bool sparse_copy(ggml_backend_t backend, const ggml_tensor * host, ggml_tensor * gpu, ggml_cgraph * graph, void * opaque) {
    if (!ggml_graph_n_nodes(graph)) return false;
    auto * op = ggml_graph_node(graph,0);
    std::printf("copy callback backend=%s op=%s dst_matches=%d host=%s\n",ggml_backend_name(backend),ggml_op_name(op->op),op->src[0]==gpu,ggml_get_name(host));
    if (op->op != GGML_OP_MUL_MAT_ID || op->src[0] != gpu) return false;
    auto & observed = *static_cast<transfers *>(opaque);
    auto * ids = op->src[2];
    std::vector<int> input(ggml_nelements(ids));
    ggml_backend_synchronize(backend);
    ggml_backend_tensor_get(ids,input.data(),0,ggml_nbytes(ids));
    auto & set = observed.rows.emplace_back(input.begin(),input.end());
    std::vector<float> poison(ggml_nelements(gpu),-7.f);
    ggml_backend_tensor_set(gpu,poison.data(),0,ggml_nbytes(gpu));
    for (int e : set) {
        const size_t off = host->nb[2]*e;
        ggml_backend_tensor_set(gpu,static_cast<const char *>(host->data)+off,off,host->nb[2]);
    }
    return true;
}

bool check(ggml_backend_t gpu, ggml_backend_t cpu, int batch, bool distinct) {
    ggml_context_ptr weights(ggml_init({8*ggml_tensor_overhead(),nullptr,true}));
    auto * original = ggml_new_tensor_3d(weights.get(),GGML_TYPE_F32,dim,dim,n_experts);
    ggml_backend_buffer_ptr wb(ggml_backend_alloc_ctx_tensors(weights.get(),cpu));
    ggml_backend_buffer_set_usage(wb.get(),GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    ggml_set_name(original,"physical-experts");
    std::vector<float> matrices(dim*dim*n_experts,0.f);
    for (int e=0;e<n_experts;++e) for (int i=0;i<dim;++i) matrices[(e*dim+i)*dim+i]=float(e+1);
    ggml_backend_tensor_set(original,matrices.data(),0,ggml_nbytes(original));
    std::deque<ggml_tensor> visits;
    auto * second = distinct ? qfn_loop_adapter::visit_descriptor(visits,original) : original;
    if (original->data != second->data || original->buffer != second->buffer) return false;

    ggml_context_ptr data(ggml_init({16*ggml_tensor_overhead(),nullptr,true}));
    auto * x = ggml_new_tensor_3d(data.get(),GGML_TYPE_F32,dim,1,batch);
    auto * ids1 = ggml_new_tensor_2d(data.get(),GGML_TYPE_I32,1,batch);
    auto * ids2 = ggml_dup_tensor(data.get(),ids1);
    ggml_backend_buffer_ptr db(ggml_backend_alloc_ctx_tensors(data.get(),gpu));
    std::vector<float> x_vals(dim*batch);
    std::vector<int> a(batch), b(batch);
    for (int t=0;t<batch;++t) {
        a[t] = t%4; b[t] = 7-t%4;
        for (int i=0;i<dim;++i) x_vals[t*dim+i] = float(1 + (t+i)%31);
    }
    ggml_backend_tensor_set(x,x_vals.data(),0,ggml_nbytes(x));
    ggml_backend_tensor_set(ids1,a.data(),0,ggml_nbytes(ids1));
    ggml_backend_tensor_set(ids2,b.data(),0,ggml_nbytes(ids2));

    ggml_context_ptr ctx(ggml_init({ggml_graph_overhead()+64*ggml_tensor_overhead(),nullptr,true}));
    auto * y1=ggml_mul_mat_id(ctx.get(),original,x,ids1);
    auto * y2=ggml_mul_mat_id(ctx.get(),second,y1,ids2);
    auto * graph=ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph,y2);
    ggml_backend_t devices[]={gpu,cpu};
    auto * sched=ggml_backend_sched_new(devices,nullptr,2,GGML_DEFAULT_GRAPH_SIZE,false,true);
    ggml_backend_sched_set_tensor_backend(sched,y1,gpu);
    ggml_backend_sched_set_tensor_backend(sched,y2,gpu);
    transfers observed;
    ggml_backend_sched_set_copy_callback(sched,sparse_copy,&observed);
    // Explicit allocation preserves user-assigned CUDA placement in the single-token graph.
    // The automatic compute path resets a scheduler that has placements but no allocated graph.
    if (!ggml_backend_sched_alloc_graph(sched,graph)) return false;
    if (ggml_backend_sched_graph_compute(sched,graph)!=GGML_STATUS_SUCCESS) return false;
    std::vector<float> actual(x_vals.size());
    ggml_backend_tensor_get(y2,actual.data(),0,ggml_nbytes(y2));
    std::printf("scheduler splits=%d y1=%s y2=%s hostbuf=%s usage=%d hostweight=%d\n",ggml_backend_sched_get_n_splits(sched),ggml_backend_name(ggml_backend_sched_get_tensor_backend(sched,y1)),ggml_backend_name(ggml_backend_sched_get_tensor_backend(sched,y2)),ggml_backend_buffer_name(original->buffer),(int)ggml_backend_buffer_get_usage(original->buffer),(int)ggml_backend_buffer_is_host(original->buffer));
    ggml_backend_sched_free(sched);

    bool exact=true;
    for (int t=0;t<batch;++t) for (int i=0;i<dim;++i)
        exact &= actual[t*dim+i] == x_vals[t*dim+i]*(a[t]+1)*(b[t]+1);
    const std::vector<std::set<int>> expected={{a.begin(),a.end()},{b.begin(),b.end()}};
    std::printf("batch=%d shared_descriptor=%d sparse_transfers=%zu exact_output=%d\n",
            batch,!distinct,observed.rows.size(),exact);
    if (distinct) return observed.rows == expected && exact;
    return observed.rows.size()==1 && !exact;
}
}

int main() {
    ggml_backend_ptr gpu(ggml_backend_cuda_init(0)), cpu(ggml_backend_cpu_init());
    if (!gpu || !cpu) return 2;
    bool passed=true;
    for (int batch : {1,40}) for (bool distinct : {false,true})
        passed &= check(gpu.get(),cpu.get(),batch,distinct);
    if (!passed) return 3;
    std::puts("PASS repeated sparse CUDA transfers and independent full-weight references");
    return 0;
}
