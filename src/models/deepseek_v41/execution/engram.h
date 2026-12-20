#pragma once

// Engram n-gram table support for DeepSeek-V4.1: the tokenizer-derived compressed token map,
// hash parameters and the external MXFP8 (E4M3 + E8M0) table volume written by
// tools/convert/deepseek_v41.py.
//
// Reads use unbuffered O_DIRECT kernel AIO via core::ReadOnlyFile (with a direct-mapped hot-row
// cache in host RAM) so 202.76 GiB random lookups keep NVMe queue depth high without polluting the
// Linux page cache; raw 264-byte rows are uploaded and dequantized on GPU by
// ops::hashed_embedding_dequant_mxfp8.

#include "core/read_only_file.h"
#include "models/deepseek_v41/config.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string_view>
#include <vector>

namespace infernix::models::deepseek_v41 {

struct EngramHashMeta {
    std::uint32_t vocab_size       = 0;
    std::uint32_t layers           = 0;
    std::uint32_t max_ngram_size   = 0;
    std::uint32_t n_heads          = 0;
    std::uint32_t compressed_vocab = 0;
    std::uint32_t pad_id           = 0;
    std::uint32_t n_hash_cols      = 0;
    std::vector<std::uint64_t> num_embeddings;
    std::vector<std::uint32_t> token_map;
    // [layers][max_ngram_size]
    std::vector<std::uint64_t> multipliers;
    // [layers][max_ngram_size - 1][n_heads]
    std::vector<std::uint64_t> primes;
    // [layers][n_hash_cols]
    std::vector<std::uint64_t> offsets;

    [[nodiscard]] const std::uint64_t* layer_multipliers(std::uint32_t layer) const noexcept {
        return multipliers.data() + static_cast<std::size_t>(layer) * max_ngram_size;
    }
    [[nodiscard]] const std::uint64_t* layer_primes(std::uint32_t layer) const noexcept {
        return primes.data() + static_cast<std::size_t>(layer) * (max_ngram_size - 1U) * n_heads;
    }
    [[nodiscard]] const std::uint64_t* layer_offsets(std::uint32_t layer) const noexcept {
        return offsets.data() + static_cast<std::size_t>(layer) * n_hash_cols;
    }
};

[[nodiscard]] EngramHashMeta parse_engram_hash_meta(std::string_view bytes, const Config& config);

// One position's n-gram bucket ids for a layer: [n_hash_cols], computed directly from the
// sequence's raw token history `tokens[0 .. position]` through `meta.token_map`.
void compute_engram_hashes_from_tokens(const EngramHashMeta& meta, std::uint32_t layer_index,
                                       std::span<const std::int32_t> tokens, std::int32_t position,
                                       std::uint32_t* out_ids);

// Back-compat helper for pre-compressed token buffers (-1 = boundary/pad).
void compute_engram_hashes(const EngramHashMeta& meta, std::uint32_t layer_index,
                           std::span<const std::int32_t> compressed_cache, std::int32_t position,
                           std::uint32_t* out_ids);

// External Engram table volume: per layer, `num_embeddings` rows of 256 E4M3FN codes followed by
// 8 E8M0 block scales (block size 32; 264 bytes per row).
class EngramVolume {
public:
    struct Layer {
        std::uint64_t rows   = 0;
        std::uint64_t offset = 0;
    };

    EngramVolume() = default;
    ~EngramVolume();
    EngramVolume(const EngramVolume&)            = delete;
    EngramVolume& operator=(const EngramVolume&) = delete;
    EngramVolume(EngramVolume&& other) noexcept;
    EngramVolume& operator=(EngramVolume&& other) noexcept;

    // Opens and validates the volume against the artifact's Engram geometry.
    static EngramVolume open(const std::filesystem::path& path, const Config& config);

    [[nodiscard]] std::uint32_t layers() const noexcept {
        return static_cast<std::uint32_t>(layer_table_.size());
    }
    [[nodiscard]] std::uint32_t head_dim() const noexcept { return head_dim_; }
    [[nodiscard]] std::uint32_t block_size() const noexcept { return block_size_; }
    [[nodiscard]] std::size_t row_bytes() const noexcept {
        return static_cast<std::size_t>(head_dim_) +
               static_cast<std::size_t>(head_dim_) / static_cast<std::size_t>(block_size_);
    }

    // Reads `ids.size()` raw MXFP8 rows of layer `layer_index` into `out_raw`
    // (`ids.size() * row_bytes()` bytes), serving hot hits from the host RAM cache and batching
    // cold misses via O_DIRECT kernel AIO (multi-threaded for wide prefill calls).
    void read_raw_rows(std::uint32_t layer_index, std::span<const std::uint32_t> ids,
                       std::span<std::uint8_t> out_raw) const;

private:
    static constexpr std::size_t kPageBytes        = 4096;
    static constexpr unsigned kCacheBits           = 18; // 262,144 rows (~69 MiB)
    static constexpr std::size_t kCacheSlots       = std::size_t{1} << kCacheBits;
    static constexpr std::uint64_t kEmptyTag       = UINT64_MAX;
    static constexpr std::size_t kInFlight         = 64;
    static constexpr std::size_t kParallelPages    = 256;
    static constexpr std::size_t kReadThreads      = 16;
    static constexpr std::size_t kParallelInFlight = 64;

    static std::size_t cache_slot(std::uint64_t tag) noexcept {
        std::uint64_t h = tag ^ (tag >> 30U);
        h *= 0xBF58476D1CE4E5B9ULL;
        h ^= h >> 27U;
        return static_cast<std::size_t>(h) & (kCacheSlots - 1U);
    }

    void close() noexcept;

    std::unique_ptr<ReadOnlyFile> direct_file_;
    int fallback_fd_          = -1; // used only if filesystem rejects O_DIRECT (e.g. tmpfs)
    std::uint64_t file_bytes_ = 0;
    std::uint64_t full_pages_ = 0;
    std::array<std::uint8_t, kPageBytes> tail_page_{};
    std::size_t tail_bytes_   = 0;
    std::uint32_t head_dim_   = 0;
    std::uint32_t block_size_ = 0;
    std::vector<Layer> layer_table_;

    // Mutable host-side hot-row cache and AIO scratch (single Engine worker thread).
    mutable std::vector<std::uint64_t> tags_;
    mutable std::vector<std::uint8_t> cache_;
    mutable std::vector<std::byte> ring_storage_;
    mutable std::byte* ring_ = nullptr;
    mutable std::vector<std::byte> parallel_storage_;
    mutable std::byte* parallel_ring_ = nullptr;

    struct SliceRef {
        std::uint64_t page = 0;
        std::uint32_t dst_offset = 0;
        std::uint16_t page_offset = 0;
        std::uint16_t len = 0;
    };
    mutable std::vector<std::size_t> miss_indices_;
    mutable std::vector<SliceRef> slices_;
    mutable std::vector<std::uint64_t> unique_offsets_;
    mutable std::vector<std::size_t> slice_first_;
};

} // namespace infernix::models::deepseek_v41
