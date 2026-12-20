// Device plan and Program construction: every fixed device allocation is computed once from
// options and config in plan_device(), and ProgramImpl allocates that exact byte total while the
// expert residency takes the remaining VRAM.

#include "models/deepseek_v41/program/program_impl.h"

#include "core/exl3_format.h"
#include "core/weight_view.h"
#include "infernix/ops/speculative_round.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>

namespace infernix::models::deepseek_v41::detail {
namespace {

constexpr std::int32_t kStagingSlots = 32;

} // namespace

DeviceLayout ProgramImpl::plan_device(const ProgramOptions& o, const Config& config,
                                      std::int32_t public_tokens) {
    const TextConfig& c = config.text;
    if (o.max_concurrency == 0 || o.max_concurrency > kMaximumConcurrency) {
        throw std::invalid_argument("DeepSeek-V4.1: max_concurrency must be in [1, " +
                                    std::to_string(kMaximumConcurrency) + "]");
    }
    if (o.max_context == 0 || o.max_context > c.max_position_embeddings) {
        throw std::invalid_argument("DeepSeek-V4.1: max_context must be in [1, " +
                                    std::to_string(c.max_position_embeddings) + "]");
    }
    if (o.prefill_chunk == 0) {
        throw std::invalid_argument("DeepSeek-V4.1: prefill_chunk must be positive");
    }
    if (public_tokens <= 0 || static_cast<std::uint32_t>(public_tokens) > c.vocab_size) {
        throw std::invalid_argument("DeepSeek-V4.1: the public token domain exceeds the vocabulary");
    }
    const std::uint32_t kv_cap =
        o.kv_capacity_tokens != 0 ? o.kv_capacity_tokens : o.max_context;
    if (kv_cap < o.max_context) {
        throw std::invalid_argument(
            "DeepSeek-V4.1: the KV capacity cannot hold one max_context request");
    }

    DeviceLayout d;
    d.lanes        = static_cast<std::int32_t>(o.max_concurrency);
    d.token_domain = public_tokens;
    d.chunk        = static_cast<std::int32_t>(std::min(o.prefill_chunk, o.max_context));
    if (o.draft_tokens != 0 && !o.causal_scoring) {
        if (!config.dspark) {
            throw std::invalid_argument(
                "DeepSeek-V4.1: draft_tokens requires a loaded DSpark companion artifact");
        }
        if (o.draft_tokens > config.dspark->block_size) {
            throw std::invalid_argument("DeepSeek-V4.1: draft_tokens exceeds DSpark block_size");
        }
        d.draft        = static_cast<std::int32_t>(o.draft_tokens);
        d.width        = d.draft + 1;
        d.dspark_block = dim(config.dspark->block_size);
    }
    std::int32_t spec_cols = 0;
    for (std::int32_t b = 1; b <= d.lanes; ++b) {
        const std::int32_t k = max_spec_drafts(b, d.draft);
        if (k > 0) { spec_cols = std::max(spec_cols, b * (k + 1)); }
    }
    d.spec_columns  = spec_cols;
    d.round_columns = std::max(d.lanes, d.spec_columns);
    d.columns       = std::max({d.chunk, d.round_columns, o.causal_scoring ? kScoreTileColumns : 1});
    d.pages_per_row = static_cast<std::int32_t>((o.max_context + kPagedKVPageSize - 1U) /
                                                kPagedKVPageSize);
    d.kv_pages      = (kv_cap + kPagedKVPageSize - 1U) / kPagedKVPageSize;
    const auto lanes   = static_cast<std::size_t>(d.lanes);
    const auto columns = static_cast<std::size_t>(d.columns);

    // Per-lane non-paged state: 40 sliding-window rings + ratio>1 compressor pooling states.
    const std::size_t one_window_layer = align(2ULL * c.head_dim * c.window_size * lanes);
    d.window_ring_bytes                = c.num_hidden_layers * one_window_layer;
    d.compressor_state_bytes           = 0;
    for (const std::uint32_t l : c.kv_source_layers) {
        if (c.compress_ratios[l] > 1) {
            const std::size_t one_state =
                align(sizeof(float) * c.head_dim * c.compress_ratios[l] * lanes);
            d.compressor_state_bytes += 2U * one_state; // kv + score
        }
    }

    // Unified native-FP4 paged KV pool and block tables.
    d.kv_geometry = prefix::kv_page_geometry(c);
    {
        LayoutBuilder builder;
        d.pool   = plan_device_kv_page_pool(
            builder, {.page_group_count = d.kv_pages, .geometry = d.kv_geometry.geometry});
        d.tables = plan_kv_execution_tables(
            builder, {.logical_page_capacity = static_cast<std::uint32_t>(d.pages_per_row),
                      .table_rows            = d.lanes});
        d.kv = builder.finish(256);
    }

    // Per-call io (staged in pinned host memory, uploaded in one copy).
    std::size_t at  = 0;
    const auto take = [&](std::size_t bytes) {
        const std::size_t begin = at;
        at += align(bytes);
        return begin;
    };
    d.io.ids       = take(4U * columns);
    d.io.positions = take(4U * columns);
    d.io.rows      = take(4U * lanes);
    d.io.columns   = take(4U * columns);
    d.io.bytes     = at;

    if (config.engram.present) {
        d.engram_layers = static_cast<std::uint32_t>(config.engram.layer_ids.size());
        const std::size_t n_hash =
            static_cast<std::size_t>(config.engram.max_ngram_size - 1U) * config.engram.n_heads;
        const std::size_t row_bytes =
            static_cast<std::size_t>(config.engram.head_dim) +
            static_cast<std::size_t>(config.engram.head_dim) / config.engram.block_size;
        d.engram_col_bytes    = n_hash * row_bytes;
        d.engram_layer_stride = align(d.engram_col_bytes * columns);
        d.engram_io           = d.engram_layers * d.engram_layer_stride;
    }

    const auto vocab = static_cast<std::size_t>(c.vocab_size);
    d.logits         = align(2U * vocab * static_cast<std::size_t>(d.round_columns));
    d.token_counts   = align(4U * static_cast<std::size_t>(d.token_domain) * lanes);
    d.constraint     = align(common::constraint_packed_bytes(d.lanes, 1));
    d.grammar        = align(common::grammar_mask_bytes(d.token_domain, d.lanes, d.width));
    std::size_t sampling = ops::sampling_workspace_capacity_bytes(d.token_domain, 1, d.lanes);
    std::size_t dspark_work = 0;
    if (d.draft > 0) {
        const auto& dc = *config.dspark;
        sampling       = std::max({
            sampling,
            ops::speculative_accept_greedy_drafts_workspace_capacity_bytes(
                d.token_domain, 1, d.draft, 1, d.lanes),
            ops::speculative_accept_sparse_drafts_workspace_capacity_bytes(
                d.token_domain, ops::SpeculativeAcceptExecutionEnvelope{}, 1, d.draft, 1, d.lanes),
        });
        const std::int32_t feat_cols =
            std::max<std::int32_t>(dim(dc.window_size), d.round_columns);
        d.dspark_ring_bytes =
            dc.num_hidden_layers * align(2ULL * c.head_dim * dc.window_size * lanes);
        d.dspark_identity_bytes = align(4ULL * dc.experts);
        d.features =
            align(2ULL * dc.feature_width() * static_cast<std::size_t>(feat_cols));
        std::size_t vr =
            c.num_hidden_layers * align(2ULL * c.head_dim * static_cast<std::size_t>(d.spec_columns));
        for (const std::uint32_t l : c.kv_source_layers) {
            if (c.compress_ratios[l] > 1) {
                vr += 2U * align(4ULL * c.head_dim * static_cast<std::size_t>(d.spec_columns));
            }
        }
        d.verify_records = vr;

        const std::size_t blk = static_cast<std::size_t>(d.dspark_block);
        const std::size_t dr  = static_cast<std::size_t>(d.draft);
        const std::size_t vw  = static_cast<std::size_t>(d.width);
        const std::size_t C   = static_cast<std::size_t>(ops::kSparseSpeculativeCandidates);
        auto& dio             = d.dspark_io;
        std::size_t w         = 0;
        const auto take_w     = [&](std::size_t count) {
            const std::size_t begin = w;
            w += count;
            return begin;
        };
        dio.anchors           = take_w(lanes);
        dio.frontiers         = take_w(lanes);
        dio.valid             = take_w(lanes);
        dio.table_rows        = take_w(lanes);
        dio.ids               = take_w(blk * lanes);
        dio.positions         = take_w(blk * lanes);
        dio.drafts            = take_w(blk * lanes);
        dio.confidence        = take_w(blk * lanes);
        dio.candidates        = take_w(C * blk * lanes);
        dio.q                 = take_w(C * blk * lanes);
        dio.verify_drafts     = take_w(dr * lanes);
        dio.verify_candidates = take_w(C * dr * lanes);
        dio.verify_q          = take_w(C * dr * lanes);
        dio.context_count     = take_w(1);
        dio.ones              = take_w(lanes);
        dio.target            = take_w(vw * lanes);
        dio.extents           = take_w(lanes);
        dio.lengths           = take_w(lanes);
        dio.round_anchors     = take_w(lanes);
        dio.licensed          = take_w(vw * lanes);
        dio.counts            = take_w(lanes);
        dio.accepted          = take_w(lanes);
        dio.commit            = take_w(lanes);
        dio.words             = w;

        const std::int32_t propose_lanes =
            std::max<std::int32_t>(1, std::min(d.lanes, kForkColumns / 2));
        dspark_work = execution::DSpark::workspace_bytes(config, propose_lanes, feat_cols);
    }
    d.work = std::max(
        execution::Forward::workspace_bytes(config, d.columns, dim(o.max_context)) + sampling,
        dspark_work);

    if (o.prefix_cache) {
        if (o.prefill_chunk % kPagedKVPageSize != 0) {
            throw std::invalid_argument(
                "DeepSeek-V4.1: the prefix cache snapshots only chunk-grid state "
                "(--prefill-chunk must be a multiple of 64)");
        }
        const std::uint32_t dspark_layers =
            d.draft > 0 ? config.dspark->num_hidden_layers : 0U;
        const prefix::StateImageLayout image = prefix::plan_state_image(
            prefix::state_image_spec(c, 2ULL * c.hidden_size, dspark_layers));
        d.prefix_staging = std::min<std::size_t>(lanes, 2U) * image.image_bytes;
        const common::prefix::TieredHostLayout host_layout =
            common::prefix::plan_tiered_host_layout(d.kv_geometry.geometry, image.image_bytes,
                                                    o.prefix_host_bytes);
        d.bytes.prefix_slab_bytes  = host_layout.slab_bytes;
        d.bytes.prefix_image_bytes = image.image_bytes;
        d.prefix_disk_staging =
            common::prefix::plan_disk_staging_bytes(host_layout, o.prefix_disk_bytes);
        d.head_saved = align(2ULL * c.hidden_size);
    }

    if (o.causal_scoring) {
        d.score_hidden = align(2ULL * c.hidden_size * o.max_context);
        d.score_logits = align(2ULL * vocab * kScoreTileColumns);
        d.score_io     = align(4ULL * kScoreIoWords);
    }

    std::uint64_t record_stride = c.expert_frame_stride;
    if (record_stride == 0) {
        record_stride = exl3::expert_geometry(QType::EXL3_MUL1_2_5, c.experts, c.hidden_size,
                                              c.moe_intermediate)
                            .record_stride;
    }
    d.record_stride = record_stride;
    d.frame_bytes   = c.expert_frame_bytes != 0 ? c.expert_frame_bytes : record_stride;
    d.max_frames    = offload::ExpertResidency::max_frames(bank_geometry(c));
    const std::int32_t round_columns = std::min(d.round_columns, kForkColumns);
    d.staging_slots =
        std::max(kStagingSlots, static_cast<std::int32_t>(c.top_k) * round_columns);
    d.staging       = static_cast<std::size_t>(d.staging_slots) * record_stride;

    auto& b                = d.bytes;
    b.kv                   = d.kv;
    b.workspace            = d.work;
    b.staging              = d.staging;
    b.state                = d.window_ring_bytes + d.compressor_state_bytes;
    b.draft                = d.draft > 0
                                 ? (d.dspark_ring_bytes + d.dspark_identity_bytes + d.features +
                                    d.verify_records + align(4ULL * d.dspark_io.words))
                                 : 0U;
    b.prefix               = d.prefix_staging + d.prefix_disk_staging + d.head_saved * lanes;
    b.io                   = d.io.bytes + d.engram_io + d.logits + align(4U * lanes) * 2U +
                             align(sizeof(ops::SamplingConfig) * lanes) + d.token_counts +
                             d.constraint + d.grammar + d.score_hidden + d.score_logits +
                             d.score_io;
    b.residency            = offload::ExpertResidency::table_bytes(bank_geometry(c), d.columns);
    b.expert_record_stride = record_stride;
    b.expert_frame_bytes   = d.frame_bytes;
    b.max_frames           = d.max_frames;
    if (o.decode_graphs) {
        std::uint32_t spec_graphs = 0;
        for (std::int32_t batch = 1; batch <= d.lanes; ++batch) {
            const auto k = static_cast<std::uint32_t>(max_spec_drafts(batch, d.draft));
            if (k > 0) { spec_graphs += 1U + 2U * k; }
        }
        b.graph_bound = o.max_concurrency + spec_graphs;
    } else {
        b.graph_bound = 0U;
    }
    return d;
}

void ProgramImpl::allocate(DeviceBuffer& buffer, std::size_t bytes, std::uint64_t& tally) {
    if (bytes == 0) { return; }
    buffer = DeviceBuffer(bytes);
    tally += bytes;
}

ProgramImpl::ProgramImpl(const execution::Parameters& parameters, DeviceContext& device,
                         ProgramOptions options)
    : parameters_(parameters), config_(parameters.model.config()), c_(config_.text),
      device_(device), options_(std::move(options)) {
    const auto public_tokens =
        static_cast<std::int32_t>(parameters_.model.resources().public_token_count);
    plan_                = plan_device(options_, config_, public_tokens);
    token_domain_        = plan_.token_domain;
    vocab_               = dim(c_.vocab_size);
    hidden_              = dim(c_.hidden_size);
    chunk_               = plan_.chunk;
    columns_             = plan_.columns;
    beside_decode_chunk_ = options_.prefill_chunk_beside_decode;
    lanes_.resize(options_.max_concurrency);
    const auto lanes = static_cast<std::size_t>(plan_.lanes);

    if (config_.engram.present) {
        if (options_.engram_volume.empty()) {
            throw std::invalid_argument(
                "DeepSeek-V4.1: Engram tables require an Engram volume path (--ngram-volume)");
        }
        engram_ = std::make_unique<EngramVolume>(EngramVolume::open(options_.engram_volume, config_));
        engram_ids_.reserve(static_cast<std::size_t>(columns_) * parameters_.engram_meta.n_hash_cols);
    }

    std::uint64_t allocated = 0;
    allocate(window_rings_, plan_.window_ring_bytes, allocated);
    window_rings_.fill(0);
    allocate(compressor_states_, plan_.compressor_state_bytes, allocated);
    compressor_states_.fill(0);
    allocate(kv_backing_, plan_.kv, allocated);
    kv_backing_.fill(0);
    const DeviceSpan kv_span{kv_backing_.p, kv_backing_.bytes};
    pool_   = std::make_unique<DeviceKVPagePool>(kv_span, plan_.pool);
    tables_ = std::make_unique<KVExecutionTablePool>(kv_span, plan_.tables, *pool_);

    if (plan_.head_saved != 0) { allocate(head_saved_, plan_.head_saved * lanes, allocated); }
    allocate(io_device_, plan_.io.bytes, allocated);
    io_host_ = PinnedHostBuffer(plan_.io.bytes);
    allocate(engram_device_, plan_.engram_io, allocated);
    if (plan_.engram_io != 0) { engram_host_ = PinnedHostBuffer(plan_.engram_io); }
    allocate(logits_, plan_.logits, allocated);
    allocate(sampled_, align(4U * lanes), allocated);
    allocate(sample_pos_, align(4U * lanes), allocated);
    allocate(configs_, align(sizeof(ops::SamplingConfig) * lanes), allocated);
    allocate(token_counts_, plan_.token_counts, allocated);
    token_counts_.fill(0);
    host_sampled_ = PinnedHostBuffer(4U * lanes);
    host_configs_ = PinnedHostBuffer(sizeof(ops::SamplingConfig) * lanes);
    allocate(constraint_, plan_.constraint, allocated);
    allocate(grammar_masks_, plan_.grammar, allocated);
    grammar_host_ = PinnedHostBuffer(std::max<std::size_t>(plan_.grammar, 4U));
    constraint_table_.reset(lanes, lanes);
    if (options_.causal_scoring) {
        allocate(score_hidden_, plan_.score_hidden, allocated);
        allocate(score_logits_, plan_.score_logits, allocated);
        allocate(score_io_, plan_.score_io, allocated);
        score_host_ = PinnedHostBuffer(plan_.score_io);
    }
    std::memset(nonfinite_flags_.data(), 0, nonfinite_flags_.size());
    std::memset(device_error_.data(), 0, device_error_.size());

    // Build ForwardKV views over window_rings_, compressor_states_, and DeviceKVPagePool.
    execution::ForwardKV kv;
    kv.block_tables = tables_->matrix();
    {
        auto* base                  = static_cast<std::byte*>(window_rings_.p);
        const std::size_t per_layer = align(2ULL * c_.head_dim * c_.window_size * lanes);
        kv.window_ring.reserve(c_.num_hidden_layers);
        window_ring_ptrs_.reserve(c_.num_hidden_layers);
        for (std::uint32_t l = 0; l < c_.num_hidden_layers; ++l) {
            std::byte* ptr = base + l * per_layer;
            window_ring_ptrs_.push_back(ptr);
            kv.window_ring.push_back(ops::WindowRingView{
                .ring = Tensor(ptr, DType::BF16,
                               {dim(c_.head_dim), dim(c_.window_size), plan_.lanes}),
            });
        }
    }
    {
        auto* base     = static_cast<std::byte*>(compressor_states_.p);
        std::size_t at = 0;
        for (const std::uint32_t l : c_.kv_source_layers) {
            const std::uint32_t r = c_.compress_ratios[l];
            if (r <= 1) { continue; }
            const std::size_t lane_bytes  = sizeof(float) * c_.head_dim * r;
            const std::size_t state_bytes = align(lane_bytes * lanes);
            std::byte* kv_ptr             = base + at;
            at += state_bytes;
            std::byte* sc_ptr             = base + at;
            at += state_bytes;
            compressor_kv_ptrs_.push_back(kv_ptr);
            compressor_score_ptrs_.push_back(sc_ptr);
            compressor_lane_bytes_.push_back(lane_bytes);
            kv.compressor_kv_state.push_back(
                Tensor(kv_ptr, DType::FP32,
                       {dim(c_.head_dim), static_cast<std::int32_t>(r), plan_.lanes}));
            kv.compressor_score_state.push_back(
                Tensor(sc_ptr, DType::FP32,
                       {dim(c_.head_dim), static_cast<std::int32_t>(r), plan_.lanes}));
        }
    }
    {
        std::size_t plane = 0;
        for (const std::uint32_t l : c_.kv_source_layers) {
            const std::int32_t r = static_cast<std::int32_t>(c_.compress_ratios[l]);
            ops::PagedFp4CacheView ckv;
            ckv.data_pages  = pool_->plane(plane++);
            ckv.scale_pages = pool_->plane(plane++);
            ckv.ratio       = r;
            kv.compressed_kv.push_back(ckv);
            if (c_.owns_index_key(l)) {
                ops::PagedFp4CacheView ik;
                ik.data_pages  = pool_->plane(plane++);
                ik.scale_pages = pool_->plane(plane++);
                ik.ratio       = r;
                kv.index_k.push_back(ik);
            }
        }
        if (plane != plan_.kv_geometry.geometry.planes.size()) {
            throw std::logic_error(
                "DeepSeek-V4.1: KV planes do not match the page geometry");
        }
    }

    work_ = std::make_unique<WorkspaceArena>(plan_.work);
    allocated += plan_.work;
    if (plan_.draft > 0) { allocate_dspark(allocated); }
    create_prefix_cache(allocated);

    execution::ForwardExperts experts;
    create_experts(experts, allocated);
    if (!options_.route_trace.empty()) {
        trace_ = std::make_unique<offload::RouteTrace>(
            options_.route_trace,
            offload::RouteTraceSetup{.layers             = c_.num_hidden_layers,
                                     .experts            = c_.experts,
                                     .top_k              = c_.top_k,
                                     .frames             = residency_->frames(),
                                     .max_columns        = static_cast<std::uint32_t>(columns_),
                                     .lanes              = options_.max_concurrency,
                                     .max_width          = static_cast<std::uint32_t>(plan_.width),
                                     .mtp_draft_tokens   = static_cast<std::uint32_t>(plan_.draft),
                                     .ngram_draft_tokens = 0U,
                                     .prefill_chunk      = options_.prefill_chunk});
    }

    if (plan_.draft > 0) {
        std::vector<ops::WindowRingView> dring;
        const auto& dc = *config_.dspark;
        dring.reserve(dc.num_hidden_layers);
        for (std::uint32_t l = 0; l < dc.num_hidden_layers; ++l) {
            dring.push_back(ops::WindowRingView{
                .ring = Tensor(dspark_ring_ptrs_[l], DType::BF16,
                               {dim(c_.head_dim), dim(dc.window_size), plan_.lanes}),
            });
        }
        dspark_ = std::make_unique<execution::DSpark>(
            parameters_, device_, *work_, std::move(dring),
            static_cast<const std::int32_t*>(dspark_identity_.p), token_domain_,
            static_cast<std::uint32_t*>(device_error_.data()));
    }

    forward_ = std::make_unique<execution::Forward>(parameters_, device_, *work_, std::move(kv),
                                                    std::move(experts), dim(options_.max_context));

    if (allocated != plan_.bytes.fixed_bytes()) {
        throw std::logic_error("DeepSeek-V4.1: the Program's device allocations (" +
                               std::to_string(allocated) + " bytes) differ from its device plan (" +
                               std::to_string(plan_.bytes.fixed_bytes()) + " bytes)");
    }
    device_.synchronize();
}

ProgramImpl::~ProgramImpl() {
    if (placement_) { placement_->stop_vram_monitor(); }
    try {
        device_.synchronize();
    } catch (...) {}
    dspark_.reset();
    forward_.reset();
    cpu_service_.reset();
    placement_.reset();
    if (overlap_stream_ != nullptr) {
        for (cudaEvent_t event : overlap_events_) {
            if (event != nullptr) { (void)cudaEventDestroy(event); }
        }
        (void)cudaStreamDestroy(overlap_stream_);
    }
}

void ProgramImpl::diagnostic(const std::string& text, DiagnosticLevel level) const {
    runtime::publish_diagnostic(options_.diagnostics, level, "%s", text.c_str());
}

} // namespace infernix::models::deepseek_v41::detail
