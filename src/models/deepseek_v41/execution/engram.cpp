#include "models/deepseek_v41/execution/engram.h"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstring>
#include <exception>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>

namespace infernix::models::deepseek_v41 {
namespace {

constexpr char kMetaMagic[8]             = {'I', 'N', 'F', 'X', 'E', 'N', 'G', 'M'};
constexpr char kVolumeMagic[8]           = {'I', 'N', 'F', 'X', 'E', 'N', 'G', 'V'};
constexpr std::uint32_t kMetaVersion     = 1;
constexpr std::uint32_t kVolumeVersion   = 1;
constexpr std::size_t kVolumeHeader      = 256;
constexpr std::uint32_t kMaxVolumeLayers = 8;

class Cursor {
public:
    explicit Cursor(std::string_view bytes) : bytes_(bytes) {}

    template <class T>
    T take() {
        if (offset_ + sizeof(T) > bytes_.size()) {
            throw std::invalid_argument("Engram metadata is truncated");
        }
        T value;
        std::memcpy(&value, bytes_.data() + offset_, sizeof(T));
        offset_ += sizeof(T);
        return value;
    }

    void take_bytes(void* out, std::size_t n) {
        if (offset_ + n > bytes_.size()) {
            throw std::invalid_argument("Engram metadata is truncated");
        }
        std::memcpy(out, bytes_.data() + offset_, n);
        offset_ += n;
    }

private:
    std::string_view bytes_;
    std::size_t offset_ = 0;
};

void pread_exact(int fd, std::uint64_t offset, std::uint8_t* dst, std::size_t bytes) {
    std::size_t done = 0;
    while (done < bytes) {
        const ssize_t n =
            ::pread(fd, dst + done, bytes - done, static_cast<off_t>(offset + done));
        if (n < 0) {
            if (errno == EINTR) { continue; }
            throw std::system_error(errno, std::generic_category(), "Engram volume pread");
        }
        if (n == 0) { throw std::runtime_error("Engram volume pread: unexpected EOF"); }
        done += static_cast<std::size_t>(n);
    }
}

void hash_ngram_window(const EngramHashMeta& meta, std::uint32_t layer_index,
                       const std::uint64_t* tokens, std::uint32_t* out_ids) {
    const std::uint64_t* mult   = meta.layer_multipliers(layer_index);
    const std::uint64_t* primes = meta.layer_primes(layer_index);
    const std::uint64_t* offset = meta.layer_offsets(layer_index);
    std::uint64_t rolling       = tokens[0] * mult[0];
    for (std::uint32_t i = 1; i < meta.max_ngram_size; ++i) {
        rolling ^= tokens[i] * mult[i];
        const std::uint32_t ngram = i - 1;
        for (std::uint32_t h = 0; h < meta.n_heads; ++h) {
            const std::size_t col   = static_cast<std::size_t>(ngram) * meta.n_heads + h;
            const std::uint64_t mod = primes[col];
            out_ids[col]            = static_cast<std::uint32_t>((rolling % mod) + offset[col]);
        }
    }
}

} // namespace

EngramHashMeta parse_engram_hash_meta(std::string_view bytes, const Config& config) {
    if (!config.engram.present) { return {}; }
    Cursor cursor(bytes);
    char magic[8];
    cursor.take_bytes(magic, sizeof(magic));
    if (std::memcmp(magic, kMetaMagic, sizeof(kMetaMagic)) != 0) {
        throw std::invalid_argument("Engram metadata has the wrong magic");
    }
    const auto version = cursor.take<std::uint32_t>();
    if (version != kMetaVersion) {
        throw std::invalid_argument("Engram metadata version is unsupported");
    }
    EngramHashMeta meta;
    meta.vocab_size       = cursor.take<std::uint32_t>();
    meta.layers           = cursor.take<std::uint32_t>();
    meta.max_ngram_size   = cursor.take<std::uint32_t>();
    meta.n_heads          = cursor.take<std::uint32_t>();
    meta.compressed_vocab = cursor.take<std::uint32_t>();
    meta.pad_id           = cursor.take<std::uint32_t>();
    meta.n_hash_cols      = cursor.take<std::uint32_t>();
    if (meta.vocab_size != config.text.vocab_size ||
        meta.layers != config.engram.layer_ids.size() ||
        meta.max_ngram_size != config.engram.max_ngram_size ||
        meta.n_heads != config.engram.n_heads ||
        meta.compressed_vocab != config.engram.compressed_vocab_size ||
        meta.n_hash_cols != (meta.max_ngram_size - 1U) * meta.n_heads) {
        throw std::invalid_argument("Engram metadata disagrees with the artifact config");
    }
    meta.num_embeddings.resize(meta.layers);
    for (std::uint32_t l = 0; l < meta.layers; ++l) {
        meta.num_embeddings[l] = cursor.take<std::uint64_t>();
        if (meta.num_embeddings[l] != config.engram.num_embeddings[l]) {
            throw std::invalid_argument("Engram metadata num_embeddings disagrees with the config");
        }
    }
    meta.token_map.resize(meta.vocab_size);
    cursor.take_bytes(meta.token_map.data(), meta.token_map.size() * sizeof(std::uint32_t));
    meta.multipliers.resize(static_cast<std::size_t>(meta.layers) * meta.max_ngram_size);
    cursor.take_bytes(meta.multipliers.data(), meta.multipliers.size() * sizeof(std::uint64_t));
    meta.primes.resize(static_cast<std::size_t>(meta.layers) * (meta.max_ngram_size - 1U) *
                       meta.n_heads);
    cursor.take_bytes(meta.primes.data(), meta.primes.size() * sizeof(std::uint64_t));
    meta.offsets.resize(static_cast<std::size_t>(meta.layers) * meta.n_hash_cols);
    cursor.take_bytes(meta.offsets.data(), meta.offsets.size() * sizeof(std::uint64_t));
    for (const auto token : meta.token_map) {
        if (token >= meta.compressed_vocab) {
            throw std::invalid_argument(
                "Engram token map contains an id outside the compressed vocab");
        }
    }
    if (meta.pad_id >= meta.compressed_vocab) {
        throw std::invalid_argument("Engram pad id is outside the compressed vocab");
    }
    for (const auto prime : meta.primes) {
        if (prime == 0) { throw std::invalid_argument("Engram prime modulus is zero"); }
    }
    return meta;
}

void compute_engram_hashes_from_tokens(const EngramHashMeta& meta, std::uint32_t layer_index,
                                       std::span<const std::int32_t> tokens, std::int32_t position,
                                       std::uint32_t* out_ids) {
    if (meta.max_ngram_size > 16) {
        throw std::invalid_argument("Engram max n-gram size exceeds the supported bound");
    }
    std::uint64_t window[16] = {};
    bool blocked             = false;
    for (std::uint32_t shift = 0; shift < meta.max_ngram_size; ++shift) {
        std::uint64_t compressed = meta.pad_id;
        if (!blocked) {
            if (position < static_cast<std::int32_t>(shift)) {
                blocked = true;
            } else {
                const std::size_t idx = static_cast<std::size_t>(position) - shift;
                const std::int32_t id = idx < tokens.size() ? tokens[idx] : -1;
                if (id < 0 || static_cast<std::uint32_t>(id) >= meta.vocab_size) {
                    blocked = true;
                } else {
                    compressed = meta.token_map[static_cast<std::size_t>(id)];
                }
            }
        }
        window[shift] = blocked ? meta.pad_id : compressed;
    }
    hash_ngram_window(meta, layer_index, window, out_ids);
}

void compute_engram_hashes(const EngramHashMeta& meta, std::uint32_t layer_index,
                           std::span<const std::int32_t> compressed_cache, std::int32_t position,
                           std::uint32_t* out_ids) {
    if (meta.max_ngram_size > 16) {
        throw std::invalid_argument("Engram max n-gram size exceeds the supported bound");
    }
    std::uint64_t window[16] = {};
    bool blocked             = false;
    for (std::uint32_t shift = 0; shift < meta.max_ngram_size; ++shift) {
        std::uint64_t token = meta.pad_id;
        if (!blocked) {
            if (position < static_cast<std::int32_t>(shift)) {
                blocked = true;
            } else {
                const std::int32_t source =
                    compressed_cache[static_cast<std::size_t>(position) - shift];
                if (source < 0) {
                    blocked = true;
                } else {
                    token = static_cast<std::uint64_t>(source);
                }
            }
        }
        window[shift] = blocked ? meta.pad_id : token;
    }
    hash_ngram_window(meta, layer_index, window, out_ids);
}

EngramVolume::~EngramVolume() { close(); }

EngramVolume::EngramVolume(EngramVolume&& other) noexcept
    : direct_file_(std::move(other.direct_file_)), fallback_fd_(other.fallback_fd_),
      file_bytes_(other.file_bytes_), full_pages_(other.full_pages_),
      tail_page_(other.tail_page_), tail_bytes_(other.tail_bytes_), head_dim_(other.head_dim_),
      block_size_(other.block_size_), layer_table_(std::move(other.layer_table_)),
      tags_(std::move(other.tags_)), cache_(std::move(other.cache_)),
      ring_storage_(std::move(other.ring_storage_)), ring_(other.ring_),
      parallel_storage_(std::move(other.parallel_storage_)), parallel_ring_(other.parallel_ring_) {
    other.fallback_fd_   = -1;
    other.file_bytes_    = 0;
    other.full_pages_    = 0;
    other.tail_bytes_    = 0;
    other.ring_          = nullptr;
    other.parallel_ring_ = nullptr;
}

EngramVolume& EngramVolume::operator=(EngramVolume&& other) noexcept {
    if (this != &other) {
        close();
        direct_file_         = std::move(other.direct_file_);
        fallback_fd_         = other.fallback_fd_;
        file_bytes_          = other.file_bytes_;
        full_pages_          = other.full_pages_;
        tail_page_           = other.tail_page_;
        tail_bytes_          = other.tail_bytes_;
        head_dim_            = other.head_dim_;
        block_size_          = other.block_size_;
        layer_table_         = std::move(other.layer_table_);
        tags_                = std::move(other.tags_);
        cache_               = std::move(other.cache_);
        ring_storage_        = std::move(other.ring_storage_);
        ring_                = other.ring_;
        parallel_storage_    = std::move(other.parallel_storage_);
        parallel_ring_       = other.parallel_ring_;
        other.fallback_fd_   = -1;
        other.file_bytes_    = 0;
        other.full_pages_    = 0;
        other.tail_bytes_    = 0;
        other.ring_          = nullptr;
        other.parallel_ring_ = nullptr;
    }
    return *this;
}

void EngramVolume::close() noexcept {
    direct_file_.reset();
    if (fallback_fd_ >= 0) {
        ::close(fallback_fd_);
        fallback_fd_ = -1;
    }
    file_bytes_ = 0;
    full_pages_ = 0;
    tail_bytes_ = 0;
}

EngramVolume EngramVolume::open(const std::filesystem::path& path, const Config& config) {
    EngramVolume out;
    if (!config.engram.present) {
        throw std::invalid_argument("this artifact carries no Engram tables");
    }
    // Prefer unbuffered O_DIRECT kernel AIO; fall back to buffered pread only if the filesystem
    // rejects O_DIRECT (e.g. tmpfs in unit tests).
    try {
        out.direct_file_ = std::make_unique<ReadOnlyFile>(path, FileMapping::None);
        out.file_bytes_  = out.direct_file_->current_bytes();
    } catch (const std::system_error& e) {
        if (e.code().value() != EINVAL) {
            throw std::runtime_error("cannot open the Engram table volume " + path.string() +
                                     " (name it with --ngram-volume FILE): " + e.what());
        }
        out.fallback_fd_ = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (out.fallback_fd_ < 0) {
            throw std::runtime_error("cannot open the Engram table volume " + path.string() +
                                     " (name it with --ngram-volume FILE)");
        }
        struct stat info {};
        if (::fstat(out.fallback_fd_, &info) != 0 || info.st_size < 0) {
            out.close();
            throw std::runtime_error("cannot stat the Engram table volume " + path.string());
        }
        out.file_bytes_ = static_cast<std::uint64_t>(info.st_size);
    }

    if (out.file_bytes_ < kVolumeHeader) {
        out.close();
        throw std::runtime_error("Engram table volume is too short: " + path.string());
    }

    out.ring_storage_.assign(kInFlight * kPageBytes + kPageBytes, std::byte{0});
    const auto base = reinterpret_cast<std::uintptr_t>(out.ring_storage_.data());
    out.ring_       = out.ring_storage_.data() + ((kPageBytes - base % kPageBytes) % kPageBytes);

    out.full_pages_ = out.file_bytes_ / kPageBytes;
    out.tail_bytes_ = static_cast<std::size_t>(out.file_bytes_ % kPageBytes);

    // Read the 256-byte header from page 0.
    std::array<std::uint8_t, kVolumeHeader> header_bytes{};
    if (out.direct_file_) {
        const std::size_t got =
            out.direct_file_->read_direct(0, std::span<std::byte>(out.ring_, kPageBytes));
        if (got < kVolumeHeader) {
            out.close();
            throw std::runtime_error("short Engram table volume header: " + path.string());
        }
        std::memcpy(header_bytes.data(), out.ring_, kVolumeHeader);
    } else {
        pread_exact(out.fallback_fd_, 0, header_bytes.data(), kVolumeHeader);
    }

    // Cache the partial tail page (< 4 KiB) in RAM once so every dynamic AIO read is a full
    // aligned 4 KiB block inside [0, full_pages_ * 4096).
    if (out.tail_bytes_ > 0) {
        const std::uint64_t tail_off = out.full_pages_ * kPageBytes;
        if (out.direct_file_) {
            const std::size_t got = out.direct_file_->read_direct(
                tail_off, std::span<std::byte>(out.ring_, kPageBytes));
            if (got < out.tail_bytes_) {
                out.close();
                throw std::runtime_error("short Engram table volume tail page: " + path.string());
            }
            std::memcpy(out.tail_page_.data(), out.ring_, out.tail_bytes_);
        } else {
            pread_exact(out.fallback_fd_, tail_off, out.tail_page_.data(), out.tail_bytes_);
        }
    }

    Cursor header(std::string_view(reinterpret_cast<const char*>(header_bytes.data()), kVolumeHeader));
    char magic[8];
    header.take_bytes(magic, sizeof(magic));
    if (std::memcmp(magic, kVolumeMagic, sizeof(kVolumeMagic)) != 0) {
        out.close();
        throw std::runtime_error("Engram table volume has the wrong magic: " + path.string());
    }
    const auto version = header.take<std::uint32_t>();
    const auto layers  = header.take<std::uint32_t>();
    out.head_dim_      = header.take<std::uint32_t>();
    out.block_size_    = header.take<std::uint32_t>();
    if (version != kVolumeVersion || layers != config.engram.layer_ids.size() || layers == 0 ||
        layers > kMaxVolumeLayers) {
        out.close();
        throw std::runtime_error("Engram table volume header disagrees with the artifact");
    }
    if (out.head_dim_ != config.engram.head_dim || out.block_size_ != config.engram.block_size) {
        out.close();
        throw std::runtime_error("Engram table volume geometry differs from the artifact config");
    }
    std::array<std::uint64_t, kMaxVolumeLayers> rows{};
    std::array<std::uint64_t, kMaxVolumeLayers> offsets{};
    header.take_bytes(rows.data(), rows.size() * sizeof(std::uint64_t));
    header.take_bytes(offsets.data(), offsets.size() * sizeof(std::uint64_t));
    const std::uint64_t record_bytes = out.head_dim_ + out.head_dim_ / out.block_size_;
    out.layer_table_.resize(layers);
    for (std::uint32_t l = 0; l < layers; ++l) {
        if (rows[l] != config.engram.num_embeddings[l]) {
            out.close();
            throw std::runtime_error("Engram table volume row count disagrees with the artifact");
        }
        const std::uint64_t end = offsets[l] + rows[l] * record_bytes;
        if (offsets[l] < kVolumeHeader || end > out.file_bytes_ || end < offsets[l]) {
            out.close();
            throw std::runtime_error("Engram table volume layer extent exceeds the file");
        }
        out.layer_table_[l] = {rows[l], offsets[l]};
    }

    out.tags_.assign(kCacheSlots, kEmptyTag);
    out.cache_.assign(kCacheSlots * static_cast<std::size_t>(record_bytes), 0);
    return out;
}

void EngramVolume::read_raw_rows(std::uint32_t layer_index, std::span<const std::uint32_t> ids,
                                 std::span<std::uint8_t> out_raw) const {
    if (layer_index >= layer_table_.size()) {
        throw std::invalid_argument("Engram volume layer index is out of range");
    }
    const std::size_t record = row_bytes();
    if (out_raw.size() != ids.size() * record) {
        throw std::invalid_argument("Engram volume output buffer has the wrong size");
    }
    if (ids.empty()) { return; }

    const Layer& layer            = layer_table_[layer_index];
    const std::uint64_t layer_hi  = static_cast<std::uint64_t>(layer_index) << 32U;
    miss_indices_.clear();
    slices_.clear();

    for (std::size_t r = 0; r < ids.size(); ++r) {
        const std::uint32_t id = ids[r];
        if (id >= layer.rows) {
            throw std::out_of_range("Engram volume row index is out of range");
        }
        const std::uint64_t tag = layer_hi | id;
        const std::size_t slot  = cache_slot(tag);
        std::uint8_t* dst       = out_raw.data() + r * record;
        if (tags_[slot] == tag) {
            std::memcpy(dst, cache_.data() + slot * record, record);
            continue;
        }
        miss_indices_.push_back(r);
        const std::uint64_t byte_off = layer.offset + static_cast<std::uint64_t>(id) * record;
        const std::uint64_t p0       = byte_off / kPageBytes;
        const auto within0           = static_cast<std::uint16_t>(byte_off % kPageBytes);
        const auto len0 = static_cast<std::uint16_t>(
            std::min<std::size_t>(record, kPageBytes - static_cast<std::size_t>(within0)));
        if (p0 == full_pages_) {
            std::memcpy(dst, tail_page_.data() + within0, len0);
        } else {
            slices_.push_back(SliceRef{
                .page        = p0,
                .dst_offset  = static_cast<std::uint32_t>(r * record),
                .page_offset = within0,
                .len         = len0,
            });
        }
        if (len0 < record) {
            const std::uint64_t p1 = p0 + 1U;
            const auto len1        = static_cast<std::uint16_t>(record - len0);
            if (p1 == full_pages_) {
                std::memcpy(dst + len0, tail_page_.data(), len1);
            } else {
                slices_.push_back(SliceRef{
                    .page        = p1,
                    .dst_offset  = static_cast<std::uint32_t>(r * record + len0),
                    .page_offset = 0,
                    .len         = len1,
                });
            }
        }
    }

    if (miss_indices_.empty()) { return; }

    if (!slices_.empty()) {
        std::sort(slices_.begin(), slices_.end(),
                  [](const SliceRef& a, const SliceRef& b) { return a.page < b.page; });
        unique_offsets_.clear();
        slice_first_.clear();
        for (std::size_t i = 0; i < slices_.size(); ++i) {
            if (i == 0 || slices_[i].page != slices_[i - 1].page) {
                unique_offsets_.push_back(slices_[i].page * kPageBytes);
                slice_first_.push_back(i);
            }
        }
        slice_first_.push_back(slices_.size());

        const std::size_t pages = unique_offsets_.size();
        const auto copy_slices = [&](std::size_t page_idx, std::span<const std::byte> block) {
            const auto* src = reinterpret_cast<const std::uint8_t*>(block.data());
            for (std::size_t s = slice_first_[page_idx]; s < slice_first_[page_idx + 1]; ++s) {
                const SliceRef& ref = slices_[s];
                std::memcpy(out_raw.data() + ref.dst_offset, src + ref.page_offset, ref.len);
            }
        };

        if (direct_file_) {
            if (pages >= kParallelPages) {
                const std::size_t ring_bytes = kParallelInFlight * kPageBytes;
                if (parallel_ring_ == nullptr) {
                    parallel_storage_.assign(kReadThreads * ring_bytes + kPageBytes, std::byte{0});
                    const auto base = reinterpret_cast<std::uintptr_t>(parallel_storage_.data());
                    parallel_ring_ =
                        parallel_storage_.data() + ((kPageBytes - base % kPageBytes) % kPageBytes);
                }
                std::vector<std::exception_ptr> errors(kReadThreads);
                std::vector<std::thread> threads;
                threads.reserve(kReadThreads);
                for (std::size_t t = 0; t < kReadThreads; ++t) {
                    const std::size_t lo = pages * t / kReadThreads;
                    const std::size_t hi = pages * (t + 1) / kReadThreads;
                    threads.emplace_back([&, t, lo, hi] {
                        try {
                            direct_file_->read_direct_blocks(
                                std::span<const std::uint64_t>(unique_offsets_.data() + lo,
                                                               hi - lo),
                                kPageBytes,
                                std::span<std::byte>(parallel_ring_ + t * ring_bytes, ring_bytes),
                                [&](std::size_t b, std::span<const std::byte> block) {
                                    copy_slices(lo + b, block);
                                });
                        } catch (...) { errors[t] = std::current_exception(); }
                    });
                }
                for (auto& thread : threads) { thread.join(); }
                for (const auto& error : errors) {
                    if (error) { std::rethrow_exception(error); }
                }
            } else {
                direct_file_->read_direct_blocks(
                    unique_offsets_, kPageBytes,
                    std::span<std::byte>(ring_, kInFlight * kPageBytes), copy_slices);
            }
        } else {
            std::array<std::uint8_t, kPageBytes> page_buf{};
            for (std::size_t b = 0; b < pages; ++b) {
                pread_exact(fallback_fd_, unique_offsets_[b], page_buf.data(), kPageBytes);
                copy_slices(b, std::span<const std::byte>(
                                   reinterpret_cast<const std::byte*>(page_buf.data()), kPageBytes));
            }
        }
    }

    // Populate the host hot-row cache from the completed output rows.
    for (const std::size_t r : miss_indices_) {
        const std::uint64_t tag = layer_hi | ids[r];
        const std::size_t slot  = cache_slot(tag);
        tags_[slot]             = tag;
        std::memcpy(cache_.data() + slot * record, out_raw.data() + r * record, record);
    }
}

} // namespace infernix::models::deepseek_v41
