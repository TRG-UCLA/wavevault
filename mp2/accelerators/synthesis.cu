// SPDX-License-Identifier: GPL-3.0-only
// Adapted from the Hercules GPU WaveVault postprocessor for MP2, 2026-12-25.
// Replay operators, including the BKT memory update, are unchanged.
#include "wavevault_cuda.cu"
#include <cublas_v2.h>
#include <algorithm>
namespace {
constexpr int samples = 45000, span = 45600, coeffs = 2280, pad = 300;
void blas(cublasStatus_t status) {
    if (status != CUBLAS_STATUS_SUCCESS) throw status;
}
struct Pipeline {
    cudaStream_t producer = nullptr;
    cudaEvent_t ready[2] = {}, free_slot[2] = {};
    cublasHandle_t handle = nullptr;
    Buffer<double> z, params, wheel, basis, out[2];
    ~Pipeline() {
        if(producer) cudaStreamSynchronize(producer);
        if(handle) cublasDestroy(handle);
        for(int i=0;i<2;i++){
            if(ready[i]) cudaEventDestroy(ready[i]);
            if(free_slot[i]) cudaEventDestroy(free_slot[i]);
        }
        if(producer) cudaStreamDestroy(producer);
    }
    void setup(int w,int frames,const double* spectrum,const double* trend,const double* table){
        check(cudaStreamCreateWithFlags(&producer,cudaStreamNonBlocking));
        blas(cublasCreate(&handle));
        blas(cublasSetStream(handle,producer));
        for(int i=0;i<2;i++){
            check(cudaEventCreateWithFlags(&ready[i],cudaEventDisableTiming));
            check(cudaEventCreateWithFlags(&free_slot[i],cudaEventDisableTiming));
            out[i].allocate(size_t(w)*frames);
        }
        z.allocate(size_t(w)*coeffs,spectrum);
        params.allocate(size_t(w)*3,trend);
        wheel.allocate(2*span,table);
        basis.allocate(size_t(frames)*coeffs);
        check(cudaStreamSynchronize(nullptr));
    }
};
// Real inverse Fourier sum. The DC weight is one and all positive
// frequencies have weight two. The zero Nyquist bin is omitted.
__global__ void make_basis(int first,int count,const double* table,double* basis) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=count*coeffs)return;
    int f=(i%coeffs)/2,t=pad+first+i/coeffs;
    basis[i]= f==0 ? ((i&1)?0.:1.) : table[2*((f*t)%span)+(i&1)];
}
__global__ void finish_block(int first,int n,int w,const double* params,double* motion,int* invalid){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    int t=first+i/w;
    const double* p=params+3*(i%w);
    double value=(motion[i]+p[0])+(p[1]-p[0])*(double(t)*(1.0/(samples-1)));
    if (t<p[2]){
        double b=fmax(0.,fmin(1.,2.*t/(p[2]-1.)-1.));
        value*=b*b*b*(10.+b*(-15.+6.*b));
    }
    if(!isfinite(value)) atomicExch(invalid,1);
    motion[i]=value;
}
void produce(Pipeline& p, Query& q,int start,int count,int slot){
    const double one=1.,zero=0.;
    if(start>0) check(cudaStreamWaitEvent(p.producer,p.free_slot[slot],0));
    make_basis<<<blocks(count*coeffs),threads,0,p.producer>>>(start,count,p.wheel.ptr,p.basis.ptr);
    blas(cublasDgemm(p.handle,CUBLAS_OP_T,CUBLAS_OP_N,q.nw,count,coeffs,&one,p.z.ptr,
                    coeffs,p.basis.ptr,coeffs,&zero,p.out[slot].ptr,q.nw));
    finish_block<<<blocks(count*q.nw),threads,0,p.producer>>>(
        start,count*q.nw,q.nw,p.params.ptr,p.out[slot].ptr,q.invalid.ptr);
    check(cudaGetLastError());
    check(cudaEventRecord(p.ready[slot],p.producer));
}
} // namespace
extern "C" const char* mp2_stream(void* ptr,int w,int points,const double* spectrum,
                                   const double* trend,const double* table,double* dst){
    if(!ptr||!spectrum||!trend||!table||!dst)return "missing array";
    auto& q=*static_cast<Query*>(ptr);
    if(q.nw!=w||q.points!=points||q.steps!=samples||q.remaining!=samples||q.capacity<1)
        return "incompatible MP2 replay shape or state";
    Pipeline p;
    try{
        int batch=std::min(q.capacity,192);
        p.setup(w,batch,spectrum,trend,table);
        int slot=0;
        produce(p,q,0,batch,slot);
        for(int start=0;start<samples;start+=batch,slot^=1){
            int count=std::min(batch,samples-start);
            check(cudaStreamWaitEvent(q.stream,p.ready[slot],0));
            if(start+count<samples)
                produce(p,q,start+count,std::min(batch,samples-start-count),slot^1);
            double* v=p.out[slot].ptr;
            for(int j=0;j<count;j++) q.step(v+size_t(j)*w,q.output.ptr+size_t(j)*points);
            check(cudaGetLastError());
            check(cudaEventRecord(p.free_slot[slot],q.stream));
            check(cudaMemcpyAsync(dst+size_t(start)*points,q.output.ptr,size_t(count)*points*sizeof(double),
                                  cudaMemcpyDeviceToHost,q.stream));
        }
        int invalid=0;
        check(cudaMemcpyAsync(&invalid,q.invalid.ptr,sizeof(int),cudaMemcpyDeviceToHost,q.stream));
        check(cudaStreamSynchronize(q.stream));
        if(invalid||q.remaining)return "nonfinite or incomplete MP2 stream";
        return nullptr;
    }catch(cudaError_t e){cudaStreamSynchronize(q.stream);return cudaGetErrorString(e);}
     catch(cublasStatus_t){cudaStreamSynchronize(q.stream);return "cuBLAS setup or synthesis failed";}
     catch(...){cudaStreamSynchronize(q.stream);return "unexpected GPU stream failure";}
}
