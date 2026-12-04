// Centralized 3-tier prefix cache tests: program_helpers (resolve_block_key, walk_layers_per_step),
// Tier 1 GPU idle-lane snapshot residency and smart lane selection (in-place hit, shared Boundary
// preservation via D2D copy, unrelated request isolation, eviction ordering), and Tier 2 RAM-only,
// Disk-only, and RAM+Disk modes.
#include "../../test_temp_path.h"
#include "core/device.h"
#include "core/paged_kv_cache.h"
#include "models/common/prefix/program_helpers.h"
#include "models/common/prefix/state_image_adapter.h"
#include "models/common/prefix/tiered_cache.h"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

namespace {

using namespace infernix;
using namespace infernix::models::common::prefix;
namespace pc = infernix::runtime::prefix_cache;

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        ++failures;
        std::cerr << "FAIL: " << what << '\n';
    }
}

// Synthetic 2-group state image adapter with 4 lanes, 1 KV layer (1 plane).
class FakeStateImage final : public StateImageAdapter {
public:
    static constexpr std::uint32_t kLanes        = 4;
    static constexpr std::uint32_t kGroups       = 2;
    static constexpr std::size_t kPartBytes      = 1024;
    static constexpr std::size_t kImageBytes     = kStateHeaderBytes + kGroups * kPartBytes;
    static constexpr std::uint64_t kFingerprint  = 0xF00DCAFE12345678ULL;
    static constexpr std::uint64_t kMagic        = 0x54455354494D4731ULL;

    FakeStateImage() : device_(kLanes * kGroups * kPartBytes) {
        CUDA_CHECK(cudaMemset(device_.p, 0, kLanes * kGroups * kPartBytes));
    }

    [[nodiscard]] std::size_t image_bytes() const noexcept override { return kImageBytes; }
    [[nodiscard]] std::uint64_t image_fingerprint() const noexcept override { return kFingerprint; }
    [[nodiscard]] std::uint32_t groups() const noexcept override { return kGroups; }
    [[nodiscard]] std::uint32_t lanes() const noexcept override { return kLanes; }
    [[nodiscard]] std::uint32_t kv_layers() const noexcept override { return 1; }
    [[nodiscard]] KvPlaneRange kv_layer_planes(std::uint32_t) const noexcept override { return {0, 1}; }
    [[nodiscard]] KvPlaneRange group_kv_planes(std::uint32_t group) const noexcept override {
        return group == 0 ? KvPlaneRange{0, 1} : KvPlaneRange{0, 0};
    }

    static PackedStateHeader make_header(std::uint32_t frontier, bool head_residual = false) {
        PackedStateHeader hdr{};
        std::memcpy(hdr.data(), &kMagic, sizeof(kMagic));
        std::memcpy(hdr.data() + 8, &frontier, sizeof(frontier));
        const std::uint8_t hr = head_residual ? 1U : 0U;
        std::memcpy(hdr.data() + 12, &hr, sizeof(hr));
        return hdr;
    }

    [[nodiscard]] bool verify_packed_header(const std::byte* raw,
                                            const PackedStateHeader& expected) const noexcept override {
        return std::memcmp(raw, expected.data(), kStateHeaderBytes) == 0;
    }

    [[nodiscard]] std::byte* lane_group_ptr(std::uint32_t lane, std::uint32_t group) const {
        return static_cast<std::byte*>(device_.p) +
               (static_cast<std::size_t>(lane) * kGroups + group) * kPartBytes;
    }

    void fill_lane(std::uint32_t lane, std::uint8_t seed, cudaStream_t stream) const {
        std::vector<std::byte> host(kGroups * kPartBytes);
        for (std::size_t i = 0; i < host.size(); ++i) {
            host[i] = static_cast<std::byte>((seed + i) & 0xFFU);
        }
        CUDA_CHECK(cudaMemcpyAsync(lane_group_ptr(lane, 0), host.data(), host.size(),
                                   cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    [[nodiscard]] std::vector<std::byte> read_lane(std::uint32_t lane, cudaStream_t stream) const {
        std::vector<std::byte> host(kGroups * kPartBytes);
        CUDA_CHECK(cudaMemcpyAsync(host.data(), lane_group_ptr(lane, 0), host.size(),
                                   cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        return host;
    }

    void copy_group_to_host(std::uint32_t group, std::uint32_t lane, const HostImage& image,
                            cudaStream_t stream) const override {
        const std::size_t offset = kStateHeaderBytes + group * kPartBytes;
        copy_seg(offset, kPartBytes, image.segment_bytes, [&](std::size_t seg, std::size_t off, std::size_t done, std::size_t run) {
            CUDA_CHECK(cudaMemcpyAsync(image.segments[seg] + off, lane_group_ptr(lane, group) + done,
                                       run, cudaMemcpyDefault, stream));
        });
    }

    void copy_lane_to_packed(std::uint32_t lane, std::byte* packed,
                             cudaStream_t stream) const override {
        CUDA_CHECK(cudaMemcpyAsync(packed + kStateHeaderBytes, lane_group_ptr(lane, 0),
                                   kGroups * kPartBytes, cudaMemcpyDeviceToDevice, stream));
    }

    void copy_packed_to_host(const std::byte* packed, const HostImage& image,
                             cudaStream_t stream) const override {
        copy_seg(0, kImageBytes, image.segment_bytes, [&](std::size_t seg, std::size_t off, std::size_t done, std::size_t run) {
            CUDA_CHECK(cudaMemcpyAsync(image.segments[seg] + off, packed + done, run,
                                       cudaMemcpyDefault, stream));
        });
    }

    void copy_group_from_host(std::uint32_t group, const HostImageConst& image, std::uint32_t lane,
                              cudaStream_t stream) const override {
        const std::size_t offset = kStateHeaderBytes + group * kPartBytes;
        copy_seg(offset, kPartBytes, image.segment_bytes, [&](std::size_t seg, std::size_t off, std::size_t done, std::size_t run) {
            CUDA_CHECK(cudaMemcpyAsync(lane_group_ptr(lane, group) + done, image.segments[seg] + off,
                                       run, cudaMemcpyDefault, stream));
        });
    }

    void copy_group_from_packed(std::uint32_t group, const std::byte* packed, std::uint32_t lane,
                                cudaStream_t stream) const override {
        const std::size_t offset = kStateHeaderBytes + group * kPartBytes;
        CUDA_CHECK(cudaMemcpyAsync(lane_group_ptr(lane, group), packed + offset, kPartBytes,
                                   cudaMemcpyDeviceToDevice, stream));
    }

    void copy_lane_to_lane(std::uint32_t src_lane, std::uint32_t dst_lane,
                           cudaStream_t stream) const override {
        CUDA_CHECK(cudaMemcpyAsync(lane_group_ptr(dst_lane, 0), lane_group_ptr(src_lane, 0),
                                   kGroups * kPartBytes, cudaMemcpyDeviceToDevice, stream));
    }

    void copy_group_lane_to_lane(std::uint32_t group, std::uint32_t src_lane, std::uint32_t dst_lane,
                                 cudaStream_t stream) const override {
        CUDA_CHECK(cudaMemcpyAsync(lane_group_ptr(dst_lane, group), lane_group_ptr(src_lane, group),
                                   kPartBytes, cudaMemcpyDeviceToDevice, stream));
    }

private:
    template <class Fn>
    static void copy_seg(std::size_t offset, std::size_t bytes, std::size_t seg_bytes, Fn&& fn) {
        std::size_t done = 0;
        while (done < bytes) {
            const std::size_t at  = offset + done;
            const std::size_t seg = at / seg_bytes;
            const std::size_t off = at % seg_bytes;
            const std::size_t run = std::min(bytes - done, seg_bytes - off);
            fn(seg, off, done, run);
            done += run;
        }
    }

    DeviceBuffer device_;
};

KVPageGeometry make_kv_geometry() {
    KVPageGeometry g;
    g.planes.push_back({DType::BF16, 64, 1});
    return g;
}

std::vector<TokenId> make_tokens(std::uint32_t n, TokenId base) {
    std::vector<TokenId> out(n);
    for (std::uint32_t i = 0; i < n; ++i) { out[i] = base + static_cast<TokenId>(i); }
    return out;
}

struct OwnedPool {
    DeviceBuffer backing;
    DeviceKVPagePool pool;

    OwnedPool(const KVPageGeometry& geom, std::uint32_t pages)
        : OwnedPool(make_layout(geom, pages)) {}

private:
    static DeviceKVPagePoolLayout make_layout(const KVPageGeometry& geom, std::uint32_t pages) {
        LayoutBuilder builder;
        return plan_device_kv_page_pool(builder, DeviceKVPagePoolSpec{pages, geom});
    }

    explicit OwnedPool(const DeviceKVPagePoolLayout& layout)
        : backing(layout.payload_bytes()),
          pool(DeviceSpan(backing.p, layout.payload_bytes()), layout) {}
};

void test_program_helpers() {
    std::vector<std::uint64_t> hashes;
    const std::vector<std::uint64_t> extras = {0ULL, 0xABCDULL};
    const std::uint64_t trailing            = 0xABCDULL;
    const auto toks                         = make_tokens(3 * pc::kBlockTokens, 10);

    const BlockKeyLookup k0 = resolve_block_key(
        0, std::span<const TokenId>(toks.data(), pc::kBlockTokens), hashes, extras, trailing);
    const BlockKeyLookup k1 = resolve_block_key(
        1, std::span<const TokenId>(toks.data() + pc::kBlockTokens, pc::kBlockTokens), hashes,
        extras, trailing);
    const BlockKeyLookup k2 = resolve_block_key(
        2, std::span<const TokenId>(toks.data() + 2 * pc::kBlockTokens, pc::kBlockTokens), hashes,
        extras, trailing);
    check(k0.extra == 0ULL && k1.extra == 0xABCDULL && k2.extra == trailing,
          "resolve_block_key uses per-block extras then trailing_extra");
    check(hashes.size() == 3 && k0.hash == hashes[0] && k1.hash == hashes[1] &&
              k2.hash == hashes[2],
          "resolve_block_key appends chained hashes");
    check(k1.hash ==
              pc::block_lookup_hash(k0.hash,
                                    std::span<const TokenId>(toks.data() + pc::kBlockTokens, pc::kBlockTokens),
                                    0xABCDULL),
          "resolve_block_key hash matches block_lookup_hash");

    check(walk_layers_per_step(40, 8192, 4096, 512, false) == 20,
          "walk_layers_per_step uses full chunk when sole lane");
    check(walk_layers_per_step(40, 8192, 4096, 512, true) == 3,
          "walk_layers_per_step scales to beside_decode_chunk/span_tokens");
    check(walk_layers_per_step(40, 65536, 4096, 512, true) == 1,
          "walk_layers_per_step clamps minimum to 1 layer");
    check(walk_layers_per_step(40, 256, 4096, 512, true) == 40,
          "walk_layers_per_step clamps maximum to total layers");
}

void test_gpu_slots_and_ram_tier(cudaStream_t stream) {
    const KVPageGeometry geom = make_kv_geometry();
    OwnedPool owned(geom, 16);
    DeviceKVPagePool& pool = owned.pool;
    FakeStateImage adapter;

    TieredCacheConfig cfg;
    cfg.kv_pages = 16;
    TieredPrefixCache cache(cfg, pool, geom, adapter, /*host_bytes=*/4ULL << 20U, /*disk_bytes=*/0);
    cache.set_compute_stream(stream);
    DeviceBuffer pe_stage(FakeStateImage::kImageBytes);
    cache.set_prompt_end_staging({static_cast<std::byte*>(pe_stage.p)});

    // Insert two blocks (block 0: system prompt, block 1: conversation turn).
    auto res    = pool.reserve(2);
    auto lease0 = pool.materialize_one(*res);
    auto lease1 = pool.materialize_one(*res);
    const auto toks = make_tokens(2 * pc::kBlockTokens, 100);
    const std::uint64_t h0 = pc::block_lookup_hash(
        pc::kRootLookupHash, std::span<const TokenId>(toks.data(), pc::kBlockTokens), 0);
    const std::uint64_t h1 = pc::block_lookup_hash(
        h0, std::span<const TokenId>(toks.data() + pc::kBlockTokens, pc::kBlockTokens), 0);
    const auto r0 = cache.insert_block({}, h0, std::span<const TokenId>(toks.data(), pc::kBlockTokens),
                                       0, lease0, true);
    const auto r1 = cache.insert_block(
        r0.node, h1, std::span<const TokenId>(toks.data() + pc::kBlockTokens, pc::kBlockTokens), 0,
        lease1, true);

    // Activate lane 0, fill distinct bytes, capture Boundary (shared system prompt).
    cache.set_lane_active(0, true);
    adapter.fill_lane(0, 0x11, stream);
    const auto lane0_boundary_bytes = adapter.read_lane(0, stream);

    TieredPrefixCache::Capture c_boundary;
    c_boundary.id       = 1;
    c_boundary.anchor   = r0.node;
    c_boundary.frontier = pc::kBlockTokens;
    c_boundary.kind     = pc::SnapshotKind::Boundary;
    c_boundary.claim    = 10.0;
    c_boundary.header   = FakeStateImage::make_header(pc::kBlockTokens);
    check(cache.capture(0, std::move(c_boundary), stream), "boundary capture succeeds");
    cache.drain();

    const auto pub_boundary = cache.capture_result(1);
    check(pub_boundary && pub_boundary->created && pub_boundary->snapshot.valid(),
          "boundary published");
    const auto boundary_gpu = cache.gpu_snapshot_lane(pub_boundary->snapshot);
    check(boundary_gpu && *boundary_gpu == 1U, "boundary mirrored into idle GPU lane 1");
    check(cache.counters().gpu_d2d_copies == 1U, "one D2D mirror recorded");

    // Capture a non-Boundary Tap from lane 0: should mirror into idle lane 2 (not overwrite lane 1).
    adapter.fill_lane(0, 0x44, stream);
    const auto lane0_tap_bytes = adapter.read_lane(0, stream);
    TieredPrefixCache::Capture c_tap;
    c_tap.id       = 2;
    c_tap.anchor   = r1.node;
    c_tap.frontier = 2 * pc::kBlockTokens;
    c_tap.kind     = pc::SnapshotKind::Tap;
    c_tap.claim    = 20.0;
    c_tap.header   = FakeStateImage::make_header(2 * pc::kBlockTokens);
    check(cache.capture(0, std::move(c_tap), stream), "tap capture succeeds");
    cache.drain();
    const auto pub_tap = cache.capture_result(2);
    check(pub_tap && pub_tap->created, "tap published");
    const auto tap_gpu = cache.gpu_snapshot_lane(pub_tap->snapshot);
    check(tap_gpu && *tap_gpu == 2U, "tap mirrored into idle GPU lane 2");
    check(cache.gpu_snapshot_lane(pub_boundary->snapshot) == std::optional<std::uint32_t>(1U),
          "boundary preserved in lane 1");

    // Release lane 0 (now free mask = all 4 lanes: 0 empty, 1 boundary, 2 tap, 3 empty).
    cache.set_lane_active(0, false);
    constexpr std::uint32_t kAllFree = 0xFU;

    // Smart lane selection checks:
    // 1. Non-Boundary Tap hit -> in-place bind to lane 2 (0 copy).
    check(cache.choose_free_lane(kAllFree, pub_tap->snapshot) == 2U,
          "non-Boundary tap binds in place to lane 2");
    // 2. Shared Boundary hit -> binds to empty lane 0 so D2D copy keeps Boundary hot in lane 1.
    const std::uint32_t boundary_dst = cache.choose_free_lane(kAllFree, pub_boundary->snapshot);
    check(boundary_dst == 0U, "shared Boundary picks empty lane 0 to keep lane 1 hot");
    cache.restore_image_from_gpu_lane(1U, boundary_dst, stream);
    check(adapter.read_lane(boundary_dst, stream) == lane0_boundary_bytes,
          "GPU D2D restore from idle lane 1 is byte-exact");
    check(cache.gpu_snapshot_lane(pub_boundary->snapshot) == std::optional<std::uint32_t>(1U),
          "shared Boundary stays resident in lane 1 after D2D restore");

    // 3. Unrelated request -> picks empty lane 0, preserving lanes 1 and 2.
    check(cache.choose_free_lane(kAllFree, std::nullopt) == 0U,
          "unrelated request picks empty lane 0");

    // 4. When only cached lanes {1 (Boundary), 2 (Tap)} are free -> evicts Tap (lane 2) first.
    const std::uint32_t only_cached = (1U << 1U) | (1U << 2U);
    check(cache.choose_free_lane(only_cached, std::nullopt) == 2U,
          "eviction prefers non-Boundary Tap over shared Boundary");

    // 5. Off-grid exact_only prompt-end capture mirrors into empty lane 3, and evicts before Tap and Boundary.
    cache.set_lane_active(0, true);
    adapter.fill_lane(0, 0x77, stream);
    auto res_tail   = pool.reserve(1);
    auto tail_lease = pool.materialize_one(*res_tail);
    TieredPrefixCache::Capture c_exact;
    c_exact.id            = 3;
    c_exact.anchor        = r1.node;
    c_exact.frontier      = 2 * pc::kBlockTokens + 4U;
    c_exact.tail          = {1, 2, 3, 4};
    c_exact.tail_page     = tail_lease.handle();
    c_exact.tail_lease    = std::move(tail_lease);
    c_exact.kind          = pc::SnapshotKind::Endpoint;
    c_exact.head_residual = true;
    c_exact.exact_only    = true;
    c_exact.claim         = 5.0;
    c_exact.header        = FakeStateImage::make_header(2 * pc::kBlockTokens + 4U, true);
    check(cache.capture_prompt_end(0, std::move(c_exact), stream), "exact_only prompt-end succeeds");
    cache.drain();
    const auto pub_exact = cache.capture_result(3);
    check(pub_exact && pub_exact->created, "exact_only published");
    check(cache.gpu_snapshot_lane(pub_exact->snapshot) == std::optional<std::uint32_t>(3U),
          "exact_only mirrored into empty lane 3");
    const std::uint32_t cached3 = (1U << 1U) | (1U << 2U) | (1U << 3U);
    check(cache.choose_free_lane(cached3, std::nullopt) == 3U,
          "eviction prefers exact_only (lane 3) over Tap (lane 2) and Boundary (lane 1)");

    // Verify lane 2 still holds tap bytes verbatim.
    check(adapter.read_lane(2, stream) == lane0_tap_bytes, "in-place lane 2 bytes match tap");
    cache.set_lane_active(0, false);

    // 6. Finish endpoint with mirror_to_idle_lane = false adopts src lane itself on release.
    cache.set_lane_active(0, true);
    adapter.fill_lane(0, 0x99, stream);
    const auto ep_bytes = adapter.read_lane(0, stream);
    auto res2   = pool.reserve(1);
    auto lease2 = pool.materialize_one(*res2);
    const auto toks2 = make_tokens(pc::kBlockTokens, 900);
    const std::uint64_t h2 = pc::block_lookup_hash(h1, toks2, 0);
    const auto r2 = cache.insert_block(r1.node, h2, toks2, 0, lease2, true);

    const std::uint64_t d2d_before = cache.counters().gpu_d2d_copies;
    TieredPrefixCache::Capture c_ep;
    c_ep.id                  = 4;
    c_ep.anchor              = r2.node;
    c_ep.frontier            = 3 * pc::kBlockTokens;
    c_ep.kind                = pc::SnapshotKind::Endpoint;
    c_ep.mirror_to_idle_lane = false;
    c_ep.claim               = 25.0;
    c_ep.header              = FakeStateImage::make_header(3 * pc::kBlockTokens);
    check(cache.capture(0, std::move(c_ep), stream), "no-mirror endpoint capture succeeds");
    // Release lane 0 immediately while capture may still be in flight.
    cache.set_lane_active(0, false, /*resident_capture=*/4);
    cache.drain();
    const auto pub_ep = cache.capture_result(4);
    check(pub_ep && pub_ep->created, "endpoint published");
    check(cache.counters().gpu_d2d_copies == d2d_before,
          "mirror_to_idle_lane=false performed zero D2D copies");
    check(cache.gpu_snapshot_lane(pub_ep->snapshot) == std::optional<std::uint32_t>(0U),
          "released lane 0 adopted its own finish endpoint");
    check(adapter.read_lane(0, stream) == ep_bytes, "adopted lane 0 bytes intact");
}

void test_disk_only_and_ram_plus_disk(cudaStream_t stream) {
    const std::filesystem::path dir_disk_only = infernix::test::unique_temp_path("tiered-disk-only");
    const std::filesystem::path dir_both      = infernix::test::unique_temp_path("tiered-ram-disk");
    const KVPageGeometry geom                 = make_kv_geometry();

    // Disk-only mode (host_bytes = 0, disk_bytes > 0).
    {
        OwnedPool owned(geom, 16);
        DeviceKVPagePool& pool = owned.pool;
        FakeStateImage adapter;
        TieredCacheConfig cfg;
        cfg.kv_pages = 16;
        TieredPrefixCache cache(cfg, pool, geom, adapter, /*host_bytes=*/0, /*disk_bytes=*/4ULL << 20U);
        cache.set_compute_stream(stream);
        check(!cache.host_tier() && cache.disk_slots() > 0, "Disk-only configures 0 Host slabs and >0 Disk slots");
        const DiskAttachResult attached = cache.attach_disk(dir_disk_only, "fp-disk-only");
        check(attached.reset_reason == "new Disk tier" && cache.disk_attached(), "Disk-only attached");

        auto res    = pool.reserve(2);
        auto lease0 = pool.materialize_one(*res);
        auto lease1 = pool.materialize_one(*res);
        const auto toks0 = make_tokens(pc::kBlockTokens, 500);
        const auto toks1 = make_tokens(pc::kBlockTokens, 501);
        const std::uint64_t h0 = pc::block_lookup_hash(pc::kRootLookupHash, toks0, 0);
        const std::uint64_t h1 = pc::block_lookup_hash(h0, toks1, 0);
        const auto r0 = cache.insert_block({}, h0, toks0, 0, lease0, true);
        const auto r1 = cache.insert_block(r0.node, h1, toks1, 0, lease1, true);

        cache.set_lane_active(0, true);
        adapter.fill_lane(0, 0x5A, stream);
        const auto orig = adapter.read_lane(0, stream);
        // Queue two Disk-born snapshots before draining so the second waits in path_jobs_ while
        // the first drives writer_, ensuring service_journal() does not drop queued snapshots.
        TieredPrefixCache::Capture c;
        c.id                  = 1;
        c.anchor              = r0.node;
        c.frontier            = pc::kBlockTokens;
        c.kind                = pc::SnapshotKind::Boundary;
        c.mirror_to_idle_lane = false;
        c.claim               = 10.0;
        c.header              = FakeStateImage::make_header(pc::kBlockTokens);
        check(cache.capture(0, std::move(c), stream), "Disk-only capture 1 started");

        TieredPrefixCache::Capture c2;
        c2.id                  = 2;
        c2.anchor              = r1.node;
        c2.frontier            = 2 * pc::kBlockTokens;
        c2.kind                = pc::SnapshotKind::Tap;
        c2.mirror_to_idle_lane = false;
        c2.claim               = 12.0;
        c2.header              = FakeStateImage::make_header(2 * pc::kBlockTokens);
        check(cache.capture(0, std::move(c2), stream), "Disk-only capture 2 started");

        while (cache.background_pending()) { cache.poll(); }
        const auto pub  = cache.capture_result(1);
        const auto pub2 = cache.capture_result(2);
        check(pub && pub->created && pub2 && pub2->created &&
                  cache.counters().disk_image_writes >= 2U,
              "Disk-only snapshots written to Disk");

        // Fetch from Disk and restore into lane 2.
        const pc::NodeRef path[1] = {r0.node};
        check(cache.start_fetch(pub->snapshot, path), "Disk-only fetch started");
        while (cache.fetch_running()) { cache.poll(); }
        check(cache.fetch_holds(pub->snapshot), "Disk-only fetch ready");
        cache.open_restore(stream);
        cache.restore_image(pub->snapshot, 2);
        const RestoreTicket ticket = cache.submit_restore();
        cache.await_restore(ticket);
        cache.release_fetch();
        check(adapter.read_lane(2, stream) == orig, "Disk-only restored bytes match original");
    }

    // Reopen Disk-only directory and verify replay.
    {
        OwnedPool owned(geom, 16);
        DeviceKVPagePool& pool = owned.pool;
        FakeStateImage adapter;
        TieredCacheConfig cfg;
        cfg.kv_pages = 16;
        TieredPrefixCache cache(cfg, pool, geom, adapter, /*host_bytes=*/0, /*disk_bytes=*/4ULL << 20U);
        cache.set_compute_stream(stream);
        const DiskAttachResult reopened = cache.attach_disk(dir_disk_only, "fp-disk-only");
        check(reopened.reset_reason.empty() && reopened.blocks == 2U && reopened.snapshots == 2U,
              "Disk-only journal replayed both blocks and both snapshots on restart");
    }

    // RAM + Disk mode: RAM serves hot cache, shutdown spills retained snapshot to Disk.
    {
        OwnedPool owned(geom, 16);
        DeviceKVPagePool& pool = owned.pool;
        FakeStateImage adapter;
        TieredCacheConfig cfg;
        cfg.kv_pages = 16;
        TieredPrefixCache cache(cfg, pool, geom, adapter, /*host_bytes=*/4ULL << 20U,
                                /*disk_bytes=*/4ULL << 20U);
        cache.set_compute_stream(stream);
        check(cache.host_tier() && cache.disk_slots() > 0, "RAM+Disk configures both tiers");
        (void)cache.attach_disk(dir_both, "fp-ram-disk");

        auto res    = pool.reserve(1);
        auto lease0 = pool.materialize_one(*res);
        const auto toks = make_tokens(pc::kBlockTokens, 700);
        const std::uint64_t h0 = pc::block_lookup_hash(pc::kRootLookupHash, toks, 0);
        const auto r0 = cache.insert_block({}, h0, toks, 0, lease0, true);
        cache.set_lane_active(0, true);
        adapter.fill_lane(0, 0x3C, stream);
        TieredPrefixCache::Capture c;
        c.id       = 1;
        c.anchor   = r0.node;
        c.frontier = pc::kBlockTokens;
        c.kind     = pc::SnapshotKind::Boundary;
        c.claim    = 10.0;
        c.header   = FakeStateImage::make_header(pc::kBlockTokens);
        check(cache.capture(0, std::move(c), stream), "RAM+Disk capture starts into RAM");
        cache.write_blocks(std::span<const pc::NodeRef>(&r0.node, 1), stream);
        cache.drain();
        check(cache.counters().host_image_writes == 1U, "RAM+Disk hot write landed in RAM");
        const DiskSpillResult spill = cache.spill_for_shutdown(CancellationView{});
        check(spill.ok && cache.counters().disk_image_writes == 1U &&
                  cache.counters().disk_block_writes == 1U,
              "RAM+Disk persisted snapshot and block to Disk by shutdown");
    }
    // Reopen RAM+Disk directory and verify replay.
    {
        OwnedPool owned(geom, 16);
        DeviceKVPagePool& pool = owned.pool;
        FakeStateImage adapter;
        TieredCacheConfig cfg;
        cfg.kv_pages = 16;
        TieredPrefixCache cache(cfg, pool, geom, adapter, /*host_bytes=*/4ULL << 20U,
                                /*disk_bytes=*/4ULL << 20U);
        cache.set_compute_stream(stream);
        const DiskAttachResult reopened = cache.attach_disk(dir_both, "fp-ram-disk");
        check(reopened.reset_reason.empty() && reopened.blocks == 1U && reopened.snapshots == 1U,
              "RAM+Disk journal replayed 1 block and 1 snapshot on restart");
    }

    std::error_code ec;
    std::filesystem::remove_all(dir_disk_only, ec);
    std::filesystem::remove_all(dir_both, ec);
}

} // namespace

int main() {
    test_program_helpers();
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::cout << "SKIP: no CUDA device\n";
        return 77;
    }
    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    try {
        test_gpu_slots_and_ram_tier(stream);
        test_disk_only_and_ram_plus_disk(stream);
    } catch (const std::exception& e) {
        std::cerr << "EXCEPTION: " << e.what() << '\n';
        ++failures;
    }
    CUDA_CHECK(cudaStreamDestroy(stream));
    if (failures != 0) {
        std::cerr << failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "PASS\n";
    return 0;
}
