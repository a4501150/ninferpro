#pragma once

#include "core/tensor.h"

#include <cuda_runtime.h>

namespace infernix::ops {

// In-place block quantize + dequantize simulation of BF16 [D, T] activations: for each column t,
// the D rows are split into blocks of `block_size` elements; each block's values are rounded to
// the codec with its own scale and written back as BF16(code * scale). D must be divisible by
// block_size and block_size divides the per-head/group boundaries the caller relies on.
enum class SimQuantCodec : int { Fp8E4m3 = 0, Fp4E2m1 = 1 };
enum class SimScaleFormat : int { E8M0 = 0, E4M3 = 1 };

void activation_quant_inplace(const Tensor& x, int block_size, SimQuantCodec codec,
                              SimScaleFormat scale_format, cudaStream_t stream);

} // namespace infernix::ops
