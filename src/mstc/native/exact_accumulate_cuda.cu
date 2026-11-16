// Exact sequential per-element multiply then add, matching aten outer + add_.
// Parallelize independent weight elements, never the reduction over rows.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>

template<typename scalar_t> __device__ scalar_t multiply_rn(scalar_t a,scalar_t b);
template<> __device__ float multiply_rn(float a,float b) {return __fmul_rn(a,b);}
template<> __device__ double multiply_rn(double a,double b) {return __dmul_rn(a,b);}
template<typename scalar_t> __device__ scalar_t add_rn(scalar_t a,scalar_t b);
template<> __device__ float add_rn(float a,float b) {return __fadd_rn(a,b);}
template<> __device__ double add_rn(double a,double b) {return __dadd_rn(a,b);}

template<typename scalar_t>
__global__ void weight_accumulate(const scalar_t* gradients,const scalar_t* features,scalar_t* weights,
    int64_t rows,int64_t outputs,int64_t inputs,int64_t gs0,int64_t gs1,int64_t xs0,int64_t xs1) {
    const int64_t index=static_cast<int64_t>(blockIdx.x)*blockDim.x+threadIdx.x;
    if (index>=outputs*inputs)return;
    const int64_t out=index/inputs,in=index%inputs;
    scalar_t acc=weights[index];
    for (int64_t row=rows;row-- >0;)
        acc=add_rn(acc,multiply_rn(gradients[row*gs0+out*gs1],features[row*xs0+in*xs1]));
    weights[index]=acc;
}
template<typename scalar_t>
__global__ void bias_accumulate(const scalar_t* gradients,scalar_t* bias,int64_t rows,int64_t outputs,int64_t gs0,int64_t gs1) {
    const int64_t index=static_cast<int64_t>(blockIdx.x)*blockDim.x+threadIdx.x;
    if (index>=outputs)return;
    scalar_t acc=bias[index];
    for (int64_t row=rows;row-- >0;)acc=add_rn(acc,gradients[row*gs0+index*gs1]);
    bias[index]=acc;
}

void accumulate_rows_cuda(const at::Tensor& gradients,const at::Tensor& features,at::Tensor weight_gradient,
                          const c10::optional<at::Tensor>& bias_gradient) {
    TORCH_CHECK(gradients.is_cuda() && features.is_cuda() && weight_gradient.is_cuda(),"CUDA tensors required");
    TORCH_CHECK(gradients.device()==features.device() && gradients.device()==weight_gradient.device(),"device mismatch");
    TORCH_CHECK(gradients.dim()==2 && features.dim()==2 && weight_gradient.dim()==2 &&
                gradients.size(0)==features.size(0) && gradients.size(1)==weight_gradient.size(0) &&
                features.size(1)==weight_gradient.size(1),"invalid exact accumulation shape");
    TORCH_CHECK(gradients.scalar_type()==features.scalar_type() && gradients.scalar_type()==weight_gradient.scalar_type(),"dtype mismatch");
    TORCH_CHECK(weight_gradient.is_contiguous(),"contiguous weight gradient required");
    if (bias_gradient.has_value()) {
        const auto& bias=*bias_gradient;
        TORCH_CHECK(bias.is_cuda() && bias.device()==gradients.device() && bias.scalar_type()==gradients.scalar_type() &&
                    bias.dim()==1 && bias.size(0)==gradients.size(1) && bias.is_contiguous(),"invalid bias gradient");
    }
    const int64_t rows=gradients.size(0),outputs=gradients.size(1),inputs=features.size(1);
    if (!rows)return;
    const c10::cuda::CUDAGuard guard(gradients.device());
    const auto stream=at::cuda::getCurrentCUDAStream();
    AT_DISPATCH_FLOATING_TYPES(gradients.scalar_type(),"exact_sequential_accumulate",[&] {
        if (outputs*inputs)weight_accumulate<scalar_t><<<(outputs*inputs+255)/256,256,0,stream>>>(
            gradients.data_ptr<scalar_t>(),features.data_ptr<scalar_t>(),weight_gradient.data_ptr<scalar_t>(),
            rows,outputs,inputs,gradients.stride(0),gradients.stride(1),features.stride(0),features.stride(1));
        if (bias_gradient.has_value() && outputs)bias_accumulate<scalar_t><<<(outputs+255)/256,256,0,stream>>>(
            gradients.data_ptr<scalar_t>(),bias_gradient->data_ptr<scalar_t>(),rows,outputs,gradients.stride(0),gradients.stride(1));
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME,m) {
    m.def("accumulate_rows",&accumulate_rows_cuda,pybind11::call_guard<pybind11::gil_scoped_release>());
}
