// The Qwen4 (Qwen3.8-Flash-Next, recipe A) family's tuned BF16 linear shapes: one row per shape
// file in this directory. src/models/shapes.cpp registers this table with the dispatch, which
// forces the linker to extract this translation unit and, through its rows, every shape file below.
#include "models/qwen4/shapes/shapes.h"

namespace infernix::models::qwen4 {

using namespace ops::detail;

const Bf16ShapeEntry bf16_shapes[] = {
    {48, 2560, select_bf16_n48_k2560},
    {96, 2560, select_bf16_n96_k2560},
    {640, 2560, select_bf16_n640_k2560, select_bf16_n640_k2560_index_mma,
     launch_bf16_n640_k2560_index_mma_rows},
    {1664, 2560, select_bf16_n1664_k2560},
    {324, 10240, select_bf16_n324_k10240},
    {320, 10240, select_bf16_n320_k10240},
    {10240, 320, select_bf16_n10240_k320},
    {12800, 2560, select_bf16_n12800_k2560},
    {248320, 2560, select_bf16_n248320_k2560},
    {13952, 2560, select_bf16_n13952_k2560},
    {2560, 6144, select_bf16_n2560_k6144},
    {2560, 2560, select_bf16_n2560_k2560},
    {16384, 2560, select_bf16_n16384_k2560},
    {1280, 2560, select_bf16_n1280_k2560},
    {2560, 640, select_bf16_n2560_k640},
    {2560, 4608, select_bf16_n2560_k4608},
    // Vision tower shapes shared across Qwen4-VL checkpoints.
    {1152, 1536, select_bf16_n1152_k1536},
    {3456, 1152, select_bf16_n3456_k1152},
    {1152, 1152, select_bf16_n1152_k1152},
    {4304, 1152, select_bf16_n4304_k1152},
    {1152, 4304, select_bf16_n1152_k4304},
    {4608, 4608, select_bf16_n4608_k4608},
};
const std::size_t bf16_shapes_count = sizeof(bf16_shapes) / sizeof(bf16_shapes[0]);

} // namespace infernix::models::qwen4
