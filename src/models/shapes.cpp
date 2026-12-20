// Registers every model family's tuned linear shape tables with the linear dispatch. The
// dispatch references these registries, so linking it extracts this translation unit and, through
// it, each family's tables and shape files from the archive.
#include "models/glm5_next/shapes/shapes.h"
#include "models/deepseek_v41/shapes/shapes.h"
#include "models/qwen4/shapes/shapes.h"
#include "ops/linear/nvfp4/nvfp4_shapes.h"
#include "ops/linear/q4/q4_shapes.h"
#include "ops/linear/q5/q5_shapes.h"
#include "ops/linear/q6/q6_shapes.h"

#include <iterator>

namespace infernix::ops::detail {

const LinearShapeSet<Bf16ShapeEntry> bf16_linear_shape_sets[] = {
    {models::qwen4::bf16_shapes, &models::qwen4::bf16_shapes_count},
    {models::glm5_next::bf16_shapes, &models::glm5_next::bf16_shapes_count},
};
const std::size_t bf16_linear_shape_set_count = std::size(bf16_linear_shape_sets);

const LinearShapeSet<const Fp8LinearShape*> fp8_linear_shape_sets[] = {
    {models::qwen4::fp8_shapes, &models::qwen4::fp8_shapes_count},
};
const std::size_t fp8_linear_shape_set_count = std::size(fp8_linear_shape_sets);

const LinearShapeSet<const Nvfp4LinearShape*> nvfp4_linear_shape_sets[] = {{nullptr, nullptr}};
const std::size_t nvfp4_linear_shape_set_count                          = 0;

const LinearShapeSet<Q4ShapeEntry> q4_linear_shape_sets[] = {{nullptr, nullptr}};
const std::size_t q4_linear_shape_set_count               = 0;

const LinearShapeSet<Q5ShapeEntry> q5_linear_shape_sets[] = {{nullptr, nullptr}};
const std::size_t q5_linear_shape_set_count               = 0;

const LinearShapeSet<Q6ShapeEntry> q6_linear_shape_sets[] = {{nullptr, nullptr}};
const std::size_t q6_linear_shape_set_count               = 0;

const LinearShapeSet<Q8ShapeEntry> q8_linear_shape_sets[] = {
    {models::qwen4::q8_shapes, &models::qwen4::q8_shapes_count},
    {models::glm5_next::q8_shapes, &models::glm5_next::q8_shapes_count},
};
const std::size_t q8_linear_shape_set_count = std::size(q8_linear_shape_sets);

const LinearShapeSet<LinearGroupCompositionEntry> linear_group_composition_sets[] = {
    {models::qwen4::linear_group_compositions, &models::qwen4::linear_group_compositions_count},
};
const std::size_t linear_group_composition_set_count = std::size(linear_group_composition_sets);

} // namespace infernix::ops::detail
