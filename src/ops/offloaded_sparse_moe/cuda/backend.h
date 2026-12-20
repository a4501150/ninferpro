#pragma once

// Host dispatch boundary between the format-agnostic offloaded_sparse_moe core (moe_layer.cu) and
// the four self-contained per-format CUDA backend translation units:
//   - cuda/nvfp4_expert.cu (ExpertBankKind::kNvfp4)
//   - cuda/ggml_expert.cu  (ExpertBankKind::kGgml)
//   - cuda/fp8_expert.cu   (ExpertBankKind::kFp8Block)
//   - cuda/exl3_expert.cu  (ExpertBankKind::kExl3)

#include "ops/offloaded_sparse_moe/cuda/pass_common.cuh"

namespace infernix::ops::offloaded_moe::backend {

// NVFP4 backend (W4A4 narrow, W4A16 dp4a rows, W4A16 narrow MMA).
void nvfp4_prepare_x(const Tensor& x, const MoeExpertSource& source, std::int32_t max_jobs,
                     const wide::ExpertsWorkspace& layout, cudaStream_t stream);
void nvfp4_launch_pass(const PassArgs& args);

// GGUF (ggml) backend (IQ / K-quant / Q8_0 narrow, exact wide tiles, BF16 prefill tiles).
void ggml_prepare_x(const Tensor& x, const MoeExpertSource& source,
                    const wide::ExpertsWorkspace& layout, cudaStream_t stream);
void ggml_plan_wide(const MoeDispatch& dispatch, int max_jobs,
                    const wide::ExpertsWorkspace& layout, cudaStream_t stream);
void ggml_launch_pass(const PassArgs& args);

// Block-FP8 backend (fp8_expert_b128_v1 narrow + wide exact tiles).
void fp8_prepare_x(const Tensor& x, const MoeExpertSource& source,
                   const wide::ExpertsWorkspace& layout, cudaStream_t stream);
void fp8_plan_wide(const MoeDispatch& dispatch, int max_jobs,
                   const wide::ExpertsWorkspace& layout, cudaStream_t stream);
void fp8_launch_pass(const PassArgs& args);

// EXL3 trellis backend (mul1 2.5/3/5/6 bpw: canonical CPU-bit-exact narrow + SM120a TC wide).
void exl3_launch_pass(const PassArgs& args);

} // namespace infernix::ops::offloaded_moe::backend
