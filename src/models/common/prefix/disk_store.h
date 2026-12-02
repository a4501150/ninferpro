#pragma once

// Persistent Disk tier directory for the centralized prefix cache (--prefix-cache-disk): the slot
// file named by the index's Disk slots, and a CRC-protected append-only journal of what those
// slots hold. The index decides which slot holds what; this class persists that mapping across
// restarts and orders journal appends after the slot bytes they describe.
//
// - `slots.bin`: Disk slot s at byte s * slot_bytes, read and written through cuFile.
// - `catalog.log`: one CRC-framed record per Disk entry (block, snapshot, removal, hit update).
//   A record is appended only after its slot writes are synced, and a freed slot is marked
//   writable only after its removal record is synced, so a crash leaves at most unrecorded writes.
// - `manifest`: fingerprint and slot geometry; a mismatch resets the journal cleanly.
// - `lock`: exclusive advisory flock held while open so two servers never share one directory.

#include "core/cufile_io.h"
#include "models/common/prefix/state_image_adapter.h"
#include "runtime/prefix_cache/block_hash.h"
#include "runtime/prefix_cache/prefix_index.h"

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace infernix::models::common::prefix {

struct DiskGeometry {
    std::uint64_t slot_bytes        = 0; // one Host slab
    std::uint32_t slots             = 0;
    std::uint32_t image_slots       = 0;
    std::uint64_t page_stride       = 0;
    std::uint64_t image_fingerprint = 0;

    [[nodiscard]] friend bool operator==(const DiskGeometry&, const DiskGeometry&) = default;
};

struct DiskBlockRecord {
    std::uint32_t slot        = runtime::prefix_cache::kNoId;
    std::uint32_t parent_slot = runtime::prefix_cache::kNoId; // kNoId: root
    std::uint64_t lookup_hash = 0;
    std::uint64_t extra       = 0;
    std::int32_t block_meta   = -1; // optional family-specific per-block tag (-1 when unused)
    std::array<TokenId, runtime::prefix_cache::kBlockTokens> tokens{};
};

struct DiskSnapshotRecord {
    std::vector<std::uint32_t> slots; // image slots, then optional tail slot
    std::uint32_t anchor_slot = runtime::prefix_cache::kNoId; // kNoId: root
    std::uint32_t frontier    = 0;
    std::vector<TokenId> tail;
    runtime::prefix_cache::SnapshotKind kind = runtime::prefix_cache::SnapshotKind::Tap;
    std::uint32_t hits                       = 0;
    bool head_residual                       = false;
    bool exact_only                          = false;
    PackedStateHeader header{};
};

class DiskStore {
public:
    // Opens or creates the store in `directory` for `geometry`. Throws if another server holds
    // the lock or the directory/file cannot be opened.
    DiskStore(const std::filesystem::path& directory, std::string_view fingerprint,
              const DiskGeometry& geometry);
    ~DiskStore(); // flushes every appended record before exit

    DiskStore(const DiskStore&)            = delete;
    DiskStore& operator=(const DiskStore&) = delete;

    [[nodiscard]] CuFileQueue& io() noexcept { return *io_; }
    [[nodiscard]] const DiskGeometry& geometry() const noexcept { return geometry_; }
    [[nodiscard]] std::uint64_t slot_offset(std::uint32_t slot) const noexcept {
        return static_cast<std::uint64_t>(slot) * geometry_.slot_bytes;
    }

    // Live records recovered by replay (parents before children); empty after a reset.
    [[nodiscard]] const std::vector<DiskBlockRecord>& replayed_blocks() const noexcept {
        return blocks_;
    }
    [[nodiscard]] const std::vector<DiskSnapshotRecord>& replayed_snapshots() const noexcept {
        return snapshots_;
    }
    [[nodiscard]] const std::string& reset_reason() const noexcept { return reset_reason_; }
    [[nodiscard]] bool damaged() const noexcept { return damaged_; }

    // Replaces the journal with the live records kept by the index and starts the journal thread.
    void compact(std::span<const DiskBlockRecord> blocks,
                 std::span<const DiskSnapshotRecord> snapshots);

    void append_block(const DiskBlockRecord& record);
    void append_snapshot(const DiskSnapshotRecord& record);
    void append_removal(std::uint32_t first_slot, std::span<const std::uint32_t> slots);
    void append_hits(std::uint32_t first_slot, std::uint32_t hits);

    // True once every slot's last removal record is durable on disk.
    [[nodiscard]] bool writable(std::span<const std::uint32_t> slots) const noexcept;
    void flush();
    [[nodiscard]] bool failed() const noexcept;

private:
    struct Pending {
        std::vector<std::byte> bytes;
        std::uint64_t sequence = 0;
        bool data              = false; // requires io_->sync_data() before appending
    };

    void open_journal(bool truncate);
    void replay(std::span<const std::byte> journal);
    std::uint64_t enqueue(std::vector<std::byte>&& bytes, bool data);
    void journal_main() noexcept;

    std::filesystem::path directory_;
    DiskGeometry geometry_;
    int lock_fd_    = -1;
    int journal_fd_ = -1;
    std::unique_ptr<CuFileQueue> io_;
    std::vector<DiskBlockRecord> blocks_;
    std::vector<DiskSnapshotRecord> snapshots_;
    std::string reset_reason_;
    bool damaged_ = false;

    std::vector<std::uint64_t> freed_at_;
    std::uint64_t next_sequence_ = 1;
    std::atomic<std::uint64_t> durable_{0};
    mutable std::mutex mutex_;
    std::condition_variable wake_;
    std::condition_variable durable_changed_;
    std::deque<Pending> pending_;
    bool stopping_ = false;
    std::string failure_;
    std::thread journal_;
};

} // namespace infernix::models::common::prefix
