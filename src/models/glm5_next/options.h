#pragma once

// The Glm5Next (GLM-5.3-Flash) family's option defaults and refusals: its FamilyOptionRules,
// which the shared runtime::validate_engine_options / runtime::normalize_engine_options
// (src/runtime/engine/engine_options.cpp) call at fixed points.

#include "infernix/types.h"
#include "runtime/engine/engine_options.h"

#include <cstdint>

namespace infernix::models::glm5_next {

// The model's default prefill chunk, and its chunk while another request decodes (the engine runs
// one decode round per prefill call). Swept at 4096/8192/16384 on NVFP4 and GSQ-Q4: because layer
// walk amortizes expert PCIe streaming across chunks at zero permanent VRAM cost, 8192 adds 1.10 GiB
// of workspace (~85 fewer VRAM experts) for only +3-7% at >=16K and slows 4K-8K on NVFP4 (design §11).
constexpr std::uint32_t kPrefillChunk             = 4096U;
constexpr std::uint32_t kPrefillChunkBesideDecode = 1024U;

// --vision-offload auto: on; the expert cache lends the encode's staging (design §15.2).
constexpr bool kVisionOffloadAuto = true;

// The most drafts a round of --draft-tokens auto verifies (FamilyOptionRules::draft_tokens_auto).
// Not the drafter's 7: a verify column's routes cost a fifth to a half of a plain round, the
// calibrated length rarely pays past five (glm5_3-flash-design.md §10.2), and every column more
// costs eight staging slots (§6.4).
constexpr std::uint32_t kDraftTokensAuto = 5U;

// The prefix cache Host tier's floor (glm5_3-flash-design.md §12). When --host-context-mib is not
// given, default_host_cache_bytes() scales the default to 1 full max_context line when every lane
// fits in the VRAM KV pool, or 2-3 lines when the KV pool is oversubscribed, clamped to spare Host
// RAM at startup so it never spills experts to SSD.
inline constexpr std::uint64_t kDefaultPrefixHostBytes = 2ULL << 30;

[[nodiscard]] std::uint64_t default_host_cache_bytes(const EngineOptions& options);

// The family's prefix-cache tier rules: snapshots are born in the Host tier (its default scales
// with max_context/KV oversubscription) or written through to the Disk tier (--prefix-cache-disk);
// RAM and SSD can be enabled or disabled independently. Save files, Device snapshot slots, lossy
// Host state and tool-call holds are refused (shared normalize calls this only with cache enabled).
void resolve_cache(ContextCacheOptions& cache, const EngineOptions& options, std::uint32_t concurrency,
                   bool host_tier);

[[nodiscard]] const runtime::FamilyOptionRules& option_rules();

} // namespace infernix::models::glm5_next
