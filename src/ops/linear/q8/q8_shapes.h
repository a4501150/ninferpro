#pragma once

#include "ops/linear/q8/q8_geometry.h"
#include "ops/linear/common/shape_set.h"
#include "infernix/ops/linear.h"
#include "ops/linear/q8/q8_launch.h"

namespace infernix::ops::detail {

using Q8N2048K4096  = Q8LinearGeometry<2048, 4096>;
using Q8N2560K12800 = Q8LinearGeometry<2560, 12800>;

// The dispatcher admits N/K and positive T; each shape owns its complete T selection.
[[nodiscard]] Q8Launch select_q8_n1024_k2048(std::int32_t tokens);
[[nodiscard]] Q8Launch select_q8_n2048_k4096(std::int32_t tokens);
[[nodiscard]] Q8Launch select_q8_n2048_k4608(std::int32_t tokens);
[[nodiscard]] Q8Launch select_q8_n2560_k6144(std::int32_t tokens);
[[nodiscard]] Q8Launch select_q8_n4608_k4608(std::int32_t tokens);
[[nodiscard]] Q8Launch select_q8_n6144_k2560(std::int32_t tokens);
[[nodiscard]] Q8Launch select_q8_n10240_k2560(std::int32_t tokens);
[[nodiscard]] Q8Launch select_q8_n12288_k2048(std::int32_t tokens);
[[nodiscard]] Q8Launch select_q8_n12288_k2048_fast(std::int32_t tokens);
[[nodiscard]] Q8Launch select_q8_n12288_k2560(std::int32_t tokens);
[[nodiscard]] Q8Launch select_q8_n16384_k2560(std::int32_t tokens);
[[nodiscard]] Q8Launch select_q8_n4096_k2048(std::int32_t tokens);
[[nodiscard]] Q8Launch select_q8_n4096_k4096(std::int32_t tokens);
[[nodiscard]] Q8Launch select_q8_n4096_k8192(std::int32_t tokens);
[[nodiscard]] Q8Launch select_q8_n4096_k12288(std::int32_t tokens);
[[nodiscard]] Q8Launch select_q8_n4096_k16384(std::int32_t tokens);
[[nodiscard]] Q8Launch select_q8_n16384_k1536(std::int32_t tokens);
[[nodiscard]] Q8Launch select_q8_n24576_k4096(std::int32_t tokens);
// Qwen3.8-Flash-Next's dense Q8 classes (register-streamed route up to 64 columns).
[[nodiscard]] Q8Launch select_q8_n16384_k2560(std::int32_t tokens);
[[nodiscard]] Q8Launch select_q8_n12800_k2560(std::int32_t tokens);
[[nodiscard]] Q8Launch select_q8_n13952_k2560(std::int32_t tokens);
[[nodiscard]] Q8Launch select_q8_n2560_k2560(std::int32_t tokens);
[[nodiscard]] Q8Launch select_q8_n1280_k2560(std::int32_t tokens);
[[nodiscard]] Q8Launch select_q8_n2560_k6144(std::int32_t tokens);
// The q8-sliced-k fast path (LinearRoutes::Q8SlicedK): NInfer's GEMV, sliced-K and grouped sliced-K
// routes for the same two problems, whose accumulation order differs from the exact routes', and
// the DFlash2 feature projection's sliced-K routes (RTX PRO 6000 tuning, same flag).
[[nodiscard]] Q8Launch select_q8_n16384_k2560_fast(std::int32_t tokens);
[[nodiscard]] Q8Launch select_q8_n2560_k6144_fast(std::int32_t tokens);
[[nodiscard]] Q8Launch select_q8_n324_k10240_fast(std::int32_t tokens);
[[nodiscard]] Q8Launch select_q8_n320_k10240_fast(std::int32_t tokens);
// The feature projection of Qwen3.8-Flash-Next's DFlash2 drafter (five target taps of 2560): the
// exact selector keeps the runtime-shape routes, the fast one the tuned sliced-K tiles.
[[nodiscard]] Q8Launch select_q8_n2560_k12800(std::int32_t tokens);
[[nodiscard]] Q8Launch select_q8_n2560_k12800_fast(std::int32_t tokens);
// The [16384,2560] GDN projection on the same routes, rows [0,10240) written to qkv [10240,T] and
// rows [10240,16384) to z [6144,T] (gdn_input_proj).
void launch_q8_n16384_k2560_split(const Tensor& x, const Weight& weight, Tensor& qkv, Tensor& z,
                                  LinearRoutes routes, cudaStream_t stream);
// The same projection over x [2560,B] (B = 1..8 sequences of one position each) with the GDN causal
// convolution in its epilogue (gdn_input_proj_conv_snapshot's routes form): the decode routes of
// the selected table, each row's FP32 projection consumed as the current tap.
void launch_q8_n16384_k2560_conv_snapshot(const Tensor& x, const Weight& weight,
                                          const Tensor& conv_weight, Tensor& conv_states,
                                          const Tensor& initial_state_slots,
                                          const Tensor& snapshot_base_slots, Tensor& query,
                                          Tensor& key, Tensor& value, Tensor& z, LinearRoutes routes,
                                          cudaStream_t stream);
// Qwen4-35B-A3B [12288,2048] GDN projection: rows [0,8192) -> qkv [8192,T], [8192,12288) -> z [4096,T],
// and the fused W=1 B=1..8 causal convolution epilogue.
void launch_q8_n12288_k2048_split(const Tensor& x, const Weight& weight, Tensor& qkv, Tensor& z,
                                  LinearRoutes routes, cudaStream_t stream);
void launch_q8_n12288_k2048_conv_snapshot(const Tensor& x, const Weight& weight,
                                          const Tensor& conv_weight, Tensor& conv_states,
                                          const Tensor& initial_state_slots,
                                          const Tensor& snapshot_base_slots, Tensor& query,
                                          Tensor& key, Tensor& value, Tensor& z, LinearRoutes routes,
                                          cudaStream_t stream);
[[nodiscard]] Q8Launch select_q8_n324_k10240(std::int32_t tokens);
[[nodiscard]] Q8Launch select_q8_n320_k10240(std::int32_t tokens);
[[nodiscard]] Q8Launch select_q8_n10240_k320(std::int32_t tokens);
[[nodiscard]] Q8Launch select_q8_n2560_k640(std::int32_t tokens);
// The final mixer down shares the hyper-connection down's K and its tables (n320_k10240.cu
// defines the selectors; n324_k10240.cu defines the shared fast table for both shapes).

struct Q8ShapeEntry {
    std::int32_t n;
    std::int32_t k;
    Q8Launch (*select)(std::int32_t);
    // The shape's Q8SlicedK routes, or null where it has none.
    Q8Launch (*fast)(std::int32_t) = nullptr;
    // The shape's LinearRoutes::Q8HcSlicedK routes, or null where it has none.
    Q8Launch (*hc_fast)(std::int32_t) = nullptr;
};

// The tuned shape tables, owned by the model families (src/models/<family>/shapes/) and listed
// by src/models/shapes.cpp. The dispatch references this registry, which forces the linker to
// extract the registry's translation unit and, through it, every table and shape file it
// references from the archive.
extern const LinearShapeSet<Q8ShapeEntry> q8_linear_shape_sets[];
extern const std::size_t q8_linear_shape_set_count;

} // namespace infernix::ops::detail
