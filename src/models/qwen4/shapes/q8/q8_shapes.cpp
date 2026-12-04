// The Qwen4 (Qwen3.8-Flash-Next, recipe B) family's tuned q8 linear shapes: one row per shape
// file in this directory. src/models/shapes.cpp registers this table with the dispatch, which
// forces the linker to extract this translation unit and, through its rows, every shape file below.
#include "models/qwen4/shapes/shapes.h"

namespace infernix::models::qwen4 {

using namespace ops::detail;

const Q8ShapeEntry q8_shapes[] = {
    {16384, 2560, select_q8_n16384_k2560, select_q8_n16384_k2560_fast},
    {12288, 2048, select_q8_n12288_k2048, select_q8_n12288_k2048_fast},
    {12800, 2560, select_q8_n12800_k2560},
    {13952, 2560, select_q8_n13952_k2560},
    {2560, 2560, select_q8_n2560_k2560},
    {1280, 2560, select_q8_n1280_k2560},
    {2560, 6144, select_q8_n2560_k6144, select_q8_n2560_k6144_fast},
    {324, 10240, select_q8_n324_k10240, nullptr, select_q8_n324_k10240_fast},
    {320, 10240, select_q8_n320_k10240, nullptr, select_q8_n320_k10240_fast},
    {10240, 320, select_q8_n10240_k320},
    {2560, 640, select_q8_n2560_k640},
    // The DFlash2 drafter's feature projection: the exact selector keeps the runtime-shape
    // routes; the fast one carries the q8-sliced-k flag's tuned sliced-K tiles.
    {2560, 12800, select_q8_n2560_k12800, select_q8_n2560_k12800_fast},
    // Qwen4-35B-A3B (H=2048) and Vision tower Q8 shapes.
    {1024, 2048, select_q8_n1024_k2048},
    {2048, 4096, select_q8_n2048_k4096},
    {2048, 4608, select_q8_n2048_k4608},
    {4608, 4608, select_q8_n4608_k4608},
    // NInfer's tunings for its own 2560-wide groupings.
    {6144, 2560, select_q8_n6144_k2560},
    {10240, 2560, select_q8_n10240_k2560},
    {12288, 2560, select_q8_n12288_k2560},
};
const std::size_t q8_shapes_count = sizeof(q8_shapes) / sizeof(q8_shapes[0]);

} // namespace infernix::models::qwen4
