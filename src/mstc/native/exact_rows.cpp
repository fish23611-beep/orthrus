// Preserve ATen calls, row shapes and accumulation order of FusedSheetProjection.
// No fused arithmetic, changed precision, new CUDA kernels, or representation cache.
#include <torch/extension.h>

at::Tensor project_rows(const at::Tensor& x, const at::Tensor& weight,
                        const c10::optional<at::Tensor>& bias) {
    at::NoGradGuard guard;
    TORCH_CHECK(x.dim() == 2 && weight.dim() == 2 && x.size(1) == weight.size(1),
                "invalid row projection shape");
    auto output = at::empty({x.size(0), weight.size(0)}, x.options());
    for (int64_t row = 0; row < x.size(0); ++row)
        output.select(0, row).copy_(at::linear(x.select(0, row), weight, bias));
    return output;
}

void accumulate_rows(const at::Tensor& gradients, const at::Tensor& features,
                     at::Tensor weight_gradient,
                     const c10::optional<at::Tensor>& bias_gradient) {
    at::NoGradGuard guard;
    TORCH_CHECK(gradients.dim() == 2 && features.dim() == 2 &&
                gradients.size(0) == features.size(0), "invalid gradient rows");
    for (int64_t row = gradients.size(0); row-- > 0;) {
        auto grad = gradients.select(0, row);
        weight_gradient.add_(at::outer(grad, features.select(0, row)));
        if (bias_gradient.has_value()) bias_gradient->add_(grad);
    }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("project_rows", &project_rows, pybind11::call_guard<pybind11::gil_scoped_release>());
    m.def("accumulate_rows", &accumulate_rows, pybind11::call_guard<pybind11::gil_scoped_release>());
}
