#include "ops/linear/linear_test_common.h"
#include "ops/op_tester.h"

#include <cuda_runtime.h>

#include <array>
#include <cstdint>
#include <exception>
#include <iostream>
#include <span>
#include <utility>
#include <vector>

namespace {
using namespace infernix::test::linear;

struct Geometry {
    std::int32_t n;
    std::int32_t k;
    std::uint32_t seed;
};

constexpr std::array kGeometries{
    Geometry{1024, 2048, 257U},  Geometry{1024, 5120, 223U},  Geometry{2048, 4096, 251U},
    Geometry{2048, 4608, 271U},  Geometry{2048, 16384, 283U}, Geometry{4608, 4608, 277U},
    Geometry{5120, 4608, 281U},  Geometry{5120, 6144, 239U},  Geometry{5120, 10240, 211U},
    Geometry{5120, 17408, 241U}, Geometry{5120, 25600, 293U}, Geometry{6144, 5120, 227U},
    Geometry{9216, 2048, 263U},  Geometry{12288, 2048, 269U}, Geometry{14336, 5120, 229U},
    Geometry{17408, 5120, 243U}, Geometry{34816, 5120, 233U}, Geometry{248320, 5120, 197U},
    // Qwen3.8-Flash-Next's dense Q8 classes on the register-streamed route: hyper-connection
    // down (+inject), final mixer down, hyper-connection up (K 320, padded to 384), GDN projection,
    // GDN and QSA output, shared expert gate/up and down, PLE projection, the MTP attention group
    // and the MTP embedding/hidden projections.
    Geometry{324, 10240, 301U},  Geometry{320, 10240, 307U},  Geometry{10240, 320, 311U},
    Geometry{16384, 2560, 313U}, Geometry{2560, 6144, 317U},  Geometry{1280, 2560, 337U},
    Geometry{2560, 640, 347U},   Geometry{12800, 2560, 349U}, Geometry{13952, 2560, 353U},
    Geometry{2560, 2560, 359U},
    // Shapes NInfer tunes for its own 2560-wide groupings (not Flash-Next recipe B packings).
    Geometry{6144, 2560, 367U},  Geometry{10240, 2560, 373U}, Geometry{12288, 2560, 379U},
    // GLM-5.3-Flash's dense Q8 problems (src/models/glm5_next/shapes/q8): KDA qkv and the dense
    // MLP's gate and up, KDA output, MLA query up and output, dense MLP down, shared expert gate and
    // up, shared expert down.
    Geometry{24576, 4096, 383U}, Geometry{4096, 8192, 389U}, Geometry{16384, 1536, 397U},
    Geometry{4096, 16384, 401U}, Geometry{4096, 12288, 409U}, Geometry{4096, 4096, 419U},
    Geometry{4096, 2048, 421U},
    // An unregistered geometry on the runtime-shape route (predicated SIMT, then MMA tiles).
    Geometry{2560, 4096, 331U}};

// The last T of each route of a GLM-5.3-Flash selector (the `tokens <= N` seams).
std::vector<int> glm_seams(std::int32_t n, std::int32_t k) {
    if (n == 24576 && k == 4096) return {8, 16, 24, 32, 64, 79, 80, 96, 128, 192};
    if (n == 4096 && k == 8192) return {16, 24, 32, 40, 64, 80, 96, 117, 128, 256, 384, 512, 768};
    if (n == 16384 && k == 1536) return {8, 16, 24, 32, 48, 63, 64, 96, 128, 192};
    if (n == 4096 && k == 16384) return {16, 24, 32, 40, 64, 80, 109, 128, 256, 384, 512, 768};
    if (n == 4096 && k == 12288) return {2, 16, 24, 32, 40, 64, 80, 106, 128, 256, 384, 512, 768};
    if (n == 4096 && k == 4096) return {9, 16, 24, 32, 40, 52, 64, 80, 102, 128, 256, 384, 512, 768};
    if (n == 4096 && k == 2048) return {5, 7, 8, 22, 32, 40, 51, 64, 80, 102, 128, 256, 384, 512, 768};
    return {};
}

int q8_a16_conformance() {
    int failures = 0;
    for (const auto& shape : kGeometries) {
        std::vector<Invocation> calls;
        // Cover live-column tails and the transitions from K-split to tiled contractions.
        for (int t : {1,  2,  3,  4,  5,  7,  8,  9,  15,  16,  17,  23,  24,  25,
                      31, 32, 33, 39, 40, 41, 44, 47, 48,  49,  55,  56,  57,  63,
                      64, 65, 79, 80, 81, 95, 96, 97, 127, 128, 129, 256, 1024}) {
            calls.push_back({t});
        }
        if (shape.n == 2048 && shape.k == 4096) {
            for (int t : {895, 896, 897}) calls.push_back({t});
        }
        if (shape.n == 6144 && shape.k == 5120) {
            for (int t : {191, 192, 193}) calls.push_back({t});
        }
        if (shape.k == 4608) {
            for (int t : {6, 11, 12, 13, 14, 19, 20, 21, 27, 28, 29}) calls.push_back({t});
            if (shape.n == 2048) {
                for (int t : {870, 871, 872}) calls.push_back({t});
            }
            if (shape.n == 4608) {
                for (int t : {255, 257}) calls.push_back({t});
            }
        }
        if (const auto seams = glm_seams(shape.n, shape.k); !seams.empty()) {
            for (int t : seams) {
                calls.push_back({t});
                calls.push_back({t + 1});
            }
            calls.push_back({4096});
        }
        if (shape.n == 9216 && shape.k == 2048) {
            for (int t : {12, 13, 14}) calls.push_back({t});
        }
        if (((shape.n == 324 || shape.n == 320) && shape.k == 10240) ||
            (shape.n == 10240 && shape.k == 320) || (shape.n == 12800 && shape.k == 2560)) {
            // The column-invariant route (the MMA tiles at every T).
            for (int t : {1, 3, 8, 9, 64, 65, 97, 129, 1025}) {
                calls.push_back({t, CallForm::Policy, infernix::ops::LinearPolicy::A16ColumnInvariant});
            }
        }
        if (shape.n == 248320) {
            calls.push_back({34});
            // The column-invariant route: one 8-K-warp family at every T, sliced beyond 32.
            for (int t : {1, 2, 5, 8, 9, 16, 17, 33, 40, 65, 129}) {
                calls.push_back(
                    {t, CallForm::Policy, infernix::ops::LinearPolicy::A16ColumnInvariant});
            }
        }
        if (shape.n == 2048 && shape.k == 16384) {
            for (int t : {383,  384,  385,  479,  480,  481,  639,  640,  641,  703,
                          704,  705,  959,  960,  961,  1343, 1344, 1345, 1679, 1680,
                          1681, 2015, 2016, 2017, 2111, 2112, 2113, 4096}) {
                calls.push_back({t});
            }
        }
        for (int t : {1, 8, 16, 32, 48, 64, 65, 128}) {
            calls.push_back({t, CallForm::Policy, infernix::ops::LinearPolicy::A16Only, true});
        }
        for (int t : {1, 16, 64, 128}) calls.push_back({t, CallForm::A16Convenience});
        calls.push_back({17, CallForm::Policy, infernix::ops::LinearPolicy::AllowA8});
        calls.push_back({64, CallForm::Policy, infernix::ops::LinearPolicy::AllowA4});
        // The q8-sliced-k fast routes (LinearRoutes::Q8SlicedK) meet the same criterion on every route and
        // at each seam of each fast table (the two dense problems and the DFlash2 feature projection), as
        // do the hc-sliced-k routes (LinearRoutes::Q8HcSlicedK) of the hyper-connection mix; other
        // shapes run their exact route under Fast.
        const bool fast_shape = (shape.n == 16384 && shape.k == 2560) || (shape.n == 2560 && shape.k == 6144);
        const bool feature_shape = shape.n == 2560 && shape.k == 12800;
        const bool down_shape = (shape.n == 324 || shape.n == 320) && shape.k == 10240;
        for (int t : fast_shape ? std::vector<int>{1,  2,  3,  5,  7,  8,  9,  15, 16, 17, 23,  24,  25,  31,
                                                   32, 33, 39, 40, 41, 47, 48, 49, 50, 51, 62,  63,  64,  65,
                                                   95, 96, 97, 127, 128, 129, 256, 511, 512, 513, 4096}
                     : feature_shape
                         ? std::vector<int>{1,  2,  3,  5,  7,  8,  9,  15,  16,  17,  23,  24,  25,  31,
                                            32, 33, 39, 40, 41, 47,  48,  49,  63,  64,  65,  95,  96,  97,
                                            127, 128, 129, 255, 256, 257, 383, 384, 385, 511, 512, 513,
                                            1024, 2048}
                     : down_shape ? std::vector<int>{5, 6, 8, 9, 16, 17, 256, 257, 512, 513, 1024, 1025, 2048, 2049}
                                  : std::vector<int>{1, 8, 64}) {
            calls.push_back({t, CallForm::Policy, infernix::ops::LinearPolicy::A16Only, false,
                             down_shape ? infernix::ops::LinearRoutes::Q8HcSlicedK
                                        : infernix::ops::LinearRoutes::Q8SlicedK});
        }
        for (int t : {1, 5, 40}) {
            calls.push_back({t, CallForm::Policy, infernix::ops::LinearPolicy::A16Only, true,
                             infernix::ops::LinearRoutes::Q8SlicedK});
        }
        failures += run_shape("Q8_A16", ActivationCompute::A16, make_q8_g32_fp16_weight,
                              {shape.n, shape.k, shape.seed, Comparison::Sampled, true, calls});
    }
    return failures;
}

// Speculative verification relies on this for one row (design §11.1): an output column is
// bit-identical whether it is computed alone or beside other columns, up to 8 columns on every route
// (the register-streamed and SIMT routes reduce a column identically, so a shape may mix them by
// width), and as far as each Flash-Next shape keeps the register-streamed route beyond 8 (passes,
// token slices and K-split warps): 64 for the hyper-connection and final-mixer downs, 48 for the
// shared expert gate/up, 16 for its down.
int q8_a16_column_invariance() {
    int failures = 0;
    for (const auto& [shape, kColumns] :
         {std::pair{Geometry{324, 10240, 401U}, 64},  std::pair{Geometry{320, 10240, 403U}, 64},
          std::pair{Geometry{10240, 320, 419U}, 8},   std::pair{Geometry{16384, 2560, 421U}, 8},
          std::pair{Geometry{2560, 6144, 431U}, 8},   std::pair{Geometry{1280, 2560, 433U}, 48},
          std::pair{Geometry{2560, 640, 439U}, 16},   std::pair{Geometry{12800, 2560, 443U}, 8},
          std::pair{Geometry{13952, 2560, 449U}, 8},  std::pair{Geometry{2560, 2560, 457U}, 8},
          std::pair{Geometry{2560, 4096, 409U}, 8}}) {
        const auto host = make_q8_g32_fp16_weight(shape.n, shape.k, shape.seed);
        std::vector<std::uint16_t> activation(static_cast<std::size_t>(shape.k) * kColumns);
        std::uint32_t state = shape.seed;
        for (auto& bits : activation) {
            state = state * 1664525U + 1013904223U;
            bits  = infernix::test::f32_to_bf16(
                static_cast<float>(static_cast<std::int32_t>(state >> 8) - (1 << 23)) /
                static_cast<float>(1 << 23));
        }
        const std::size_t out_bytes = static_cast<std::size_t>(shape.n) * kColumns * 2;
        void *weight = nullptr, *x = nullptr, *y = nullptr;
        infernix::test::cuda_check(cudaMalloc(&weight, host.payload.size()), "weight");
        infernix::test::cuda_check(cudaMalloc(&x, activation.size() * 2), "activation");
        infernix::test::cuda_check(cudaMalloc(&y, out_bytes), "output");
        infernix::test::cuda_check(
            cudaMemcpy(weight, host.payload.data(), host.payload.size(), cudaMemcpyHostToDevice),
            "upload weight");
        infernix::test::cuda_check(
            cudaMemcpy(x, activation.data(), activation.size() * 2, cudaMemcpyHostToDevice),
            "upload activation");
        const infernix::Weight w = host.device_weight(weight);
        std::vector<std::uint16_t> alone(static_cast<std::size_t>(shape.n) * kColumns);
        for (int column = 0; column < kColumns; ++column) {
            infernix::Tensor input(static_cast<std::uint16_t*>(x) +
                                     static_cast<std::size_t>(column) * shape.k,
                                 infernix::DType::BF16, {shape.k, 1});
            infernix::Tensor output(y, infernix::DType::BF16, {shape.n, 1});
            infernix::ops::linear(input, w, output, nullptr);
            infernix::test::cuda_check(
                cudaMemcpy(alone.data() + static_cast<std::size_t>(column) * shape.n, y,
                           static_cast<std::size_t>(shape.n) * 2, cudaMemcpyDeviceToHost),
                "read single column");
        }
        for (int t = 2; t <= kColumns; ++t) {
            infernix::Tensor input(x, infernix::DType::BF16, {shape.k, t});
            infernix::Tensor output(y, infernix::DType::BF16, {shape.n, t});
            infernix::ops::linear(input, w, output, nullptr);
            std::vector<std::uint16_t> together(static_cast<std::size_t>(shape.n) * t);
            infernix::test::cuda_check(
                cudaMemcpy(together.data(), y, together.size() * 2, cudaMemcpyDeviceToHost),
                "read columns");
            std::size_t differing = 0;
            for (std::size_t i = 0; i < together.size(); ++i) differing += together[i] != alone[i];
            if (differing != 0) {
                std::cerr << "Q8_A16 [" << shape.n << "," << shape.k << "] T=" << t << ": "
                          << differing << " outputs differ from the columns computed alone\n";
                ++failures;
            }
        }
        cudaFree(weight);
        cudaFree(x);
        cudaFree(y);
    }
    return failures;
}

// The exact route's column-invariant projections (A16ColumnInvariant): every column of a call of any
// width, starting at any column, has its bits computed alone (the MMA tiles at every T).
int q8_a16_invariant_route() {
    int failures = 0;
    const std::array<std::int32_t, 15> widths{2, 3, 4, 8, 9, 16, 33, 63, 64, 65, 96, 97, 193, 1025, 2049};
    const std::array<std::int32_t, 3> offsets{0, 1, 37};
    for (const Geometry shape : {Geometry{324, 10240, 461U}, Geometry{320, 10240, 463U}, Geometry{10240, 320, 467U},
                                 Geometry{12800, 2560, 479U}}) {
        const auto host = make_q8_g32_fp16_weight(shape.n, shape.k, shape.seed);
        failures += verify_column_invariance("Q8_A16 invariant", host,
                                             infernix::ops::LinearPolicy::A16ColumnInvariant, widths, offsets,
                                             shape.seed ^ 0x5A5AU);
    }
    return failures;
}
// Direct Q8 sliced-K linear_rows must match ops::linear() bit-for-bit across split parts and widths.
int q8_a16_linear_rows() {
    struct Case {
        std::int32_t n;
        std::int32_t k;
        std::uint32_t seed;
        std::vector<std::int32_t> splits;
    };
    const std::vector<Case> cases{
        {4096, 4096, 503U, {2048, 2048}},
        {24576, 4096, 509U, {8192, 8192, 8192}},
        {4096, 8192, 521U, {1024, 2048, 1024}},
    };
    int failures = 0;
    for (const auto& c : cases) {
        const auto host          = make_q8_g32_fp16_weight(c.n, c.k, c.seed);
        constexpr int kMaxTokens = 17;
        std::vector<std::uint16_t> activation(static_cast<std::size_t>(c.k) * kMaxTokens);
        std::uint32_t state = c.seed;
        for (auto& bits : activation) {
            state = state * 1664525U + 1013904223U;
            bits  = infernix::test::f32_to_bf16(
                static_cast<float>(static_cast<std::int32_t>(state >> 8) - (1 << 23)) /
                static_cast<float>(1 << 23));
        }
        const std::size_t out_bytes = static_cast<std::size_t>(c.n) * kMaxTokens * 2;
        void *weight = nullptr, *x = nullptr, *y_ref = nullptr, *y_parts = nullptr;
        const std::size_t ws_bytes = out_bytes + (1ULL << 20);
        infernix::test::cuda_check(cudaMalloc(&weight, host.payload.size()), "weight");
        infernix::test::cuda_check(cudaMalloc(&x, activation.size() * 2), "activation");
        infernix::test::cuda_check(cudaMalloc(&y_ref, out_bytes), "y_ref");
        infernix::test::cuda_check(cudaMalloc(&y_parts, out_bytes + 4096), "y_parts");
        infernix::test::cuda_check(
            cudaMemcpy(weight, host.payload.data(), host.payload.size(), cudaMemcpyHostToDevice),
            "upload weight");
        infernix::test::cuda_check(
            cudaMemcpy(x, activation.data(), activation.size() * 2, cudaMemcpyHostToDevice),
            "upload activation");
        const infernix::Weight w = host.device_weight(weight);
        infernix::WorkspaceArena arena(ws_bytes);
        for (int t : {1, 2, 4, 8, 9, 16, 17}) {
            infernix::Tensor input(x, infernix::DType::BF16, {c.k, t});
            infernix::Tensor ref(y_ref, infernix::DType::BF16, {c.n, t});
            arena.reset();
            infernix::ops::linear(input, w, ref, infernix::ops::LinearPolicy::A16Only, arena, nullptr);

            std::vector<infernix::Tensor> part_tensors;
            std::vector<infernix::Tensor*> part_ptrs;
            part_tensors.reserve(c.splits.size());
            part_ptrs.reserve(c.splits.size());
            std::size_t byte_off = 0;
            for (const std::int32_t r : c.splits) {
                part_tensors.push_back(infernix::Tensor(static_cast<std::uint8_t*>(y_parts) + byte_off,
                                                        infernix::DType::BF16, {r, t}));
                byte_off += ((static_cast<std::size_t>(r) * t * 2 + 255) / 256) * 256;
            }
            for (auto& pt : part_tensors) { part_ptrs.push_back(&pt); }
            arena.reset();
            infernix::ops::linear_rows(input, w, part_ptrs, infernix::ops::LinearPolicy::A16Only, arena, nullptr);

            std::vector<std::uint16_t> h_ref(static_cast<std::size_t>(c.n) * t);
            infernix::test::cuda_check(cudaMemcpy(h_ref.data(), y_ref, h_ref.size() * 2, cudaMemcpyDeviceToHost),
                                       "read ref");
            std::int32_t row_off = 0;
            for (std::size_t p = 0; p < c.splits.size(); ++p) {
                const std::int32_t r = c.splits[p];
                std::vector<std::uint16_t> h_part(static_cast<std::size_t>(r) * t);
                infernix::test::cuda_check(
                    cudaMemcpy(h_part.data(), part_tensors[p].data, h_part.size() * 2, cudaMemcpyDeviceToHost),
                    "read part");
                std::size_t diff = 0;
                for (int col = 0; col < t; ++col) {
                    for (int row = 0; row < r; ++row) {
                        const auto got = h_part[static_cast<std::size_t>(col) * r + row];
                        const auto exp = h_ref[static_cast<std::size_t>(col) * c.n + row_off + row];
                        diff += got != exp;
                    }
                }
                if (diff != 0) {
                    std::cerr << "Q8_A16 linear_rows [" << c.n << "," << c.k << "] T=" << t << " part=" << p
                              << ": " << diff << " outputs differ\n";
                    ++failures;
                }
                row_off += r;
            }
        }
        cudaFree(weight);
        cudaFree(x);
        cudaFree(y_ref);
        cudaFree(y_parts);
    }
    return failures;
}
} // namespace

int main() {
    if (!infernix::test::linear::cuda_available()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    try {
        const int failures =
            q8_a16_conformance() + q8_a16_column_invariance() + q8_a16_invariant_route() + q8_a16_linear_rows();
        std::cout << (failures == 0 ? "OK" : "FAIL") << " Q8_A16 Linear\n";
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "Q8_A16 Linear: " << error.what() << '\n';
        return 1;
    }
}
