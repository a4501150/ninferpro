# Hybrid prefix cache: design and decisions

The hybrid prefix cache (HPC) is the engine's prefix cache for every supported model family. It
reuses prompt prefixes through content-addressed 64-token KV blocks and sparse recurrent-state
snapshots across Device, pinned Host, and optional Disk tiers. Scheduling, permits, preemption,
and Replay recovery are in [Resource scheduling](resource-scheduling-and-context-cache.md).

This document owns the shared prefix-cache architecture and rules (§0–§15, §17). Model-family
bindings and model-specific policies live in each family's design doc, summarized in
[§18 Family bindings](#18-family-bindings).

Configuration rules:

- `--host-context-mib` sizes the pinned Host slab pool (`0` disables it where allowed; offloaded
  MoE families `glm5_next` and `qwen4_exp` require `--prefix-cache-disk` when `0`).
  auto-sizes when omitted). `--no-prefix-reuse` disables the cache: every request starts from the
  root on the same Engine core, with no snapshot retention, and is rejected with cache options.
- The cache plugs into `EngineCore`, `HybridResourceManager`, incremental unit reservation,
  preemption/Replay, `LogicalKVPageStore`, `KVAddressSpaceStore`, and `StateImageStore`. Tree nodes
  hold non-writer references to logical pages; an admitted request maps them through page-prefix
  fork (§6.4).

---

## Status

| area | state |
|---|---|
| §5 index, §9 eviction (Device LRU, Host superseded-first + GDSF, dead KV), §7.1 tap planner | implemented (`infernix_prefix_cache_index_test`) |
| §5.4 automatic Device sizing & unified Host slab pool | implemented: KV blocks, snapshot images, and snapshot tails share one pinned slab pool |
| §6 admission, layer-pipelined Host restore, §6.6 blocked-head prefetch, §12.2 coalescing | implemented |
| §9.6 queue holds & §9.7 tool-call holds (Qwen3.5) | implemented |
| §7.1–§7.5 taps, block write-through, endpoints, value-gated prompt-end zero-token resume (§17.2) | implemented |
| §5.5 file persistence (Qwen3.5) & §17.1 three-tier VRAM/RAM/Disk residency (Qwen4Exp) | implemented |
| §16.2 zero-split GDN tap, KV transfer Op, backfill proof, output-boundary snapshots | not built / rejected |

## 0. Summary

- **Unit of reuse:** content-addressed 64-token KV blocks in one radix tree (exact token path,
  hash for lookup only) plus sparse recurrent-state snapshots. Identical blocks across sessions
  share one physical page unconditionally.
- **Admission:** `O(prompt blocks)` tree lookup + arithmetic capacity check, zero planning search.
  Host restores overlap the first prefill pass layer by layer (§6.5).
- **Memory efficiency:** dead KV (blocks with no reachable live snapshot) is reclaimed first;
  blocks and snapshots share one unfragmented Host slab pool split dynamically by GDSF value;
  Device eviction never copies to Host (blocks write through asynchronously on release).

## 1. Hybrid recurrent-state constraint

Hybrid models (GDN in Qwen3.5/Qwen4Exp, KDA in GLM-5.3-Flash) maintain recurrent states that cannot
be rolled back from KV alone. A prefix is therefore reusable only where a complete state snapshot
exists; HPC makes snapshots cheap to capture at chunk/exact boundaries, cheap to pack into slabs,
and exactly addressable.

---

## 2. Prior art used

| Source | Idea adopted |
|---|---|
| vLLM automatic prefix caching | Full blocks keyed by (parent, tokens, extra keys). Reference-counted. Freed blocks go to an LRU queue in reverse order, so tail blocks are evicted first. Evictable blocks count as free capacity. |
| vLLM hybrid/Mamba prefix caching | Recurrent state is cached only at block-aligned positions. A hit is the deepest aligned position that has state. |
| SGLang RadixAttention / MambaRadixCache | Radix tree over token blocks. Recurrent-state entries attach to tree nodes with their own eviction. Leaf-first eviction. |
| SGLang HiCache | Host tier with write-through, batched or kernel-based non-contiguous transfers, and layer-ordered loading. |
| llama.cpp context checkpoints | A few full-state checkpoints per sequence for recurrent/SWA models. |
| LMCache | Layer-wise pipelined KV loading overlapped with compute. |
| GreedyDual-Size-Frequency (Cherkasova, 1998) | Size- and cost-aware eviction with O(1) aging via an inflation value `L`. |

Engine-specific additions in the design (1 and 2 are not built, §16.7.2):

1. The GDN **state tap**: chunked GDN already produces the state at every 64-token intra-chunk
   boundary, so exposing it costs one extra state write.
2. **Phase alignment** by identity-transition padding, so taps land on absolute page boundaries.
3. One pinned **slab pool** for both KV and state.
4. **Dead-KV** accounting: KV that no snapshot can reach has zero reuse value.

---

## 3. Model facts that size the design

### 3.1 KV bytes

Per token, all full-attention layers, K+V including scales (from paged-kv §4.3):

| profile | per token/head | Qwen3.6/3.8-27B (16 FA × 4 KV heads) | page (64 tok) | 35B-A3B (10 × 2) | page |
|---|---:|---:|---:|---:|---:|
| BF16 | 1024 B | 64.0 KiB | 4.00 MiB | 20.0 KiB | 1.25 MiB |
| INT8-G64 | 528 B | 33.0 KiB | 2.06 MiB | 10.3 KiB | 0.64 MiB |
| FP8-row256 | 516 B | 32.3 KiB | 2.02 MiB | 10.1 KiB | 0.63 MiB |
| K8V4 | 402 B | 25.1 KiB | 1.57 MiB | 7.9 KiB | 0.49 MiB |
| NVFP4-G16 | 288 B | 18.0 KiB | 1.13 MiB | 5.6 KiB | 0.35 MiB |
| K4V2 | 196 B | 12.3 KiB | 0.77 MiB | 3.8 KiB | 0.24 MiB |
| VQ2 | 132 B | 8.3 KiB | 0.52 MiB | 2.6 KiB | 0.16 MiB |

MTP adds one layer's worth of pages to the bundle (+1/16 for 27B). A DFlash draft with
full-attention layers adds its own BF16 pool. K4V2 and VQ2 also keep an exact recent-key window
in every StateImage (paged-kv §9.3): 1088 × KV heads × 536 B per attention layer, about 39.7 MB
for 27B with MTP (17 layers × 4 heads), so their checkpoint images are that much larger than the
other profiles'.

### 3.2 State image

Fixed per-sequence state (qwen3_5-model "State and numerical boundaries", dflash "Backend storage"):

| component | 27B | 35B-A3B |
|---|---:|---:|
| GDN recurrent, FP32 `[128,128,Hv]` × GDN layers | 144 MiB | 60 MiB |
| conv history, `(2·16·128 + Hv·128)·3` BF16 × GDN layers | 2.81 MiB | 1.41 MiB |
| continuation hidden | 10 KiB | 4 KiB |
| DFlash2 local rings (official config) | 40 MiB | config-derived |
| **total (DFlash2)** | **186.8 MiB** (matches the 195,897,344 B Host StateImage in README) | — |

One 27B snapshot equals about 91 INT8 pages (≈5.8 k tokens of KV), 166 NVFP4 pages, or 47 BF16
pages. **Snapshots dominate storage cost. Their placement is the main policy decision.**

### 3.3 Transfer and compute budget (RTX 5090 design-time values)

These are the design's planning values, measured on the RTX 5090 while the cache was built. The
implementation ranks and values with the Engine's context-cost coefficients (§6.2, §11.4), which
the Program rescales to the link it measures at startup. On the measuring machine, whose GPU link
ran at PCIe 5.0 x8, restores moved 24–27 GB/s.

| operation | value used for design |
|---|---|
| HBM D2D copy of one 186.8 MiB image (read+write) | ≈ 0.25 ms |
| PCIe 5.0 x16 pinned H2D / D2H (practical) | ≈ 50 GB/s each direction |
| H2D snapshot | ≈ 3.9 ms |
| H2D 100 k tokens INT8 KV (3.38 GB) | ≈ 68 ms |
| Prefill, 27B, ~121 k context (README median) | ≈ 4.2 k tok/s, so 100 k tokens ≈ 24 s |
| GDN tap write (144 MiB) inside a chunk (zero-split tap, not built) | ≈ 0.09 ms |
| Write-through rate at 4.2 k tok/s INT8 prefill | ≈ 140 MB/s (0.3 % of PCIe) |

Consequences:

- A host-resident prefix is about 300× cheaper to restore than to recompute. **The host tier
  carries most of the reuse value.** The device tier is a latency optimisation.
- A state snapshot is cheap to create (a Device copy of the image takes about 0.25 ms) and cheap
  to move (4–8 ms over PCIe). **Snapshots can be dense. The limit is host bytes, not time.**

---

## 4. Architecture

```text
                 Frontend (gateway threads)
   tokens, media digests, boundary hints, per-block chained hashes
                          │ PreparedPrompt
                          ▼
┌──────────────────────── Engine worker (single mutation owner) ─────────────────────────┐
│ Scheduler (unchanged FIFO) ─ HybridResourceManager (the ResourceManager surface)       │
│      │ quote / reserve / progress / reclaim / prefetch / terminal settlement           │
│      ▼                                                                                 │
│ Program                                                                                │
│  ├─ PrefixIndex (model-agnostic, src/runtime/prefix_cache/)                            │
│  │    block tree ─ nodes: 64 tokens + extra key, device page ids, host slab, pins      │
│  │    snapshots attached to nodes (+ optional tail)                                    │
│  │    device LRU (tail-first)           host eviction (superseded, GDSF, dead KV)      │
│  │    TapPlanner                         CacheCostModel (prefill and H2D costs)        │
│  ├─ Qwen3.5 binding (src/models/qwen3_5/program/prefix/)                               │
│  │    HybridPrefixCache: Host slab pool, residency, restore and write-through copies   │
│  │    admission, taps, block commit, finish; StateImage parts; persistence             │
│  ├─ Device typed KV pools (unchanged layout) + active block tables (unchanged)         │
│  ├─ Device state pool: C active slots + D snapshot slots                               │
│  └─ streams: restore (dedicated), write-through (the Program's transfer stream)        │
└────────────────────────────────────────────────────────────────────────────────────────┘
```

Ownership against AGENTS.md boundaries:

- **Core** owns physical primitives: the paged KV cache's record-addressed Host copies, which
  copy runs of consecutive pages and slabs as one strided transfer per plane.
- **Ops** gain nothing: the zero-split GDN tap and a KV page transfer kernel are not built
  (§16.7.2). Taps are Device copies of the committed StateImage.
- **Program** owns the whole cache: exact identity, physical residency, refs, eviction, taps.
  There is no cross-layer logical/physical split, because the cache's policy decisions are
  local physical facts. There is no planner, portfolio value or target/pressure machinery.
- **Runtime** keeps the scheduler and the common request contracts. `HybridResourceManager`
  connects the Engine core to the Program's index (§8.2), and `runtime/prefix_cache/`
  holds the model-agnostic index, tap planner and cost model.
- **Frontend** supplies tokens, media digests, boundary hints and block hashes. It
  produces no cache "candidates", evidence flags or session keys for the cache.

---

## 5. Data model

### 5.1 Block key and exact identity

Block `b` of a prompt covers absolute positions `[64b, 64b+64)`.

```text
BlockKey(b) = ( parent NodeId,
                tokens[64b .. 64b+63],               // TokenId, exact
                extra = media_key(b) )               // 0 when no Vision item overlaps block b
media_key(b) = xxh3_64 over, for each Vision item whose token span overlaps block b and every
               earlier item (Vision changes later MRoPE positions via rope_delta):
               (content_digest[32], modality, grid, span begin/length)
lookup_hash(b) = xxh3_64(lookup_hash(b-1) || tokens || extra), lookup_hash(-1) = seed
```

- `lookup_hash` only selects a child in the parent's child map. A hit always compares
  `tokens` and `extra` exactly. A forced hash collision must not produce a false hit (tested,
  §13.1).
- Everything else that affects KV or state is fixed for the Engine lifetime: model artifact,
  KV profile, speculative backend, RoPE/YaRN options. None of it is part of the key. Positions are
  a function of tokens and media, so they are covered by the key.
- Thinking mode, templates, tools and roles are all rendered into tokens, so they need no key
  field.
- The Frontend computes `lookup_hash` for every full block during preparation, off the worker, and
  stores it in `PreparedPrompt::block_hashes`.

### 5.2 Nodes

The records below list the state the design keeps; `PrefixIndex`
(`src/runtime/prefix_cache/prefix_index.h`) holds it in its own layout.

```cpp
struct BlockNode {                      // host-side; stored in a slab-allocated arena
    NodeId   id; uint32_t generation;   // generation-checked handles
    NodeId   parent;
    uint32_t depth;                     // block index b; the node covers [64b, 64b+64)
    uint64_t lookup_hash, extra;
    TokenId  tokens[64];                // exact tokens (256 B)
    ChildMap children;                  // small open-addressed map keyed by lookup_hash
    // Residency
    int32_t  device_page[kMaxPools];    // per enabled pool; -1 when not device resident
    int32_t  host_slab;                 // -1 when not host resident
    Residency device_state;             // Absent | Resident | Filling(event)
    Residency host_state;               // Absent | Resident | Filling(event)
    // Liveness
    uint32_t active_refs;               // active sequences whose table maps this node
    uint32_t restore_pins;              // in-flight transfers reading/writing this node
    uint32_t live_snapshots_below;      // snapshots whose path includes this node
    uint64_t last_access_tick;
    IntrusiveLink device_lru;           // present iff active_refs==0 && device Resident
    IntrusiveLink host_dead;            // present iff live_snapshots_below==0 && no refs && host Resident
    SnapshotId first_snapshot;          // snapshots anchored here (intrusive list)
};
```

A node is only inserted when **all enabled pools** have committed all 64 positions of the block
(§7.4). A node may be device-only, host-only or both. A node with neither copy is deleted, along
with its subtree (§9.4).

### 5.3 Snapshots

```cpp
struct Snapshot {
    SnapshotId id; uint32_t generation;
    NodeId   anchor;                    // node of the last full block below frontier (root if F<64)
    uint32_t frontier;                  // F: the snapshot state is after tokens [0,F)
    uint8_t  tail_len;                  // F - 64*(anchor.depth+1), 0..63
    TokenId  tail_tokens[63];           // exact; only tail_len are meaningful
    // Tail KV (only when tail_len>0): one private, immutable page bundle
    int32_t  tail_device_page[kMaxPools];  int32_t tail_host_slab;
    // State image
    int16_t  device_slot;               // index into the D device snapshot slots, or -1
    SlabList host_slabs;                // ceil(image_bytes / slab_bytes) slabs, or empty
    Residency device_state, host_state;
    uint32_t restore_pins;
    SnapshotKind kind;                  // Tap | Endpoint | OutputBoundary | Boundary (§9.3)
    bool superseded;                    // §9.3
    // Host eviction (GDSF)
    double   gdsf_h; uint32_t freq;
    uint64_t last_hit_tick;
};
```

- **Tap snapshots** have `tail_len == 0`: frontier on a page boundary, KV fully in the tree.
- **Endpoint snapshots** are taken at request finish or cancel at an exact frontier. They own the
  partial last page, which moves from the finishing sequence without a copy.
- A snapshot is **valid** iff every node on `path(anchor)`, the tail bundle (if any) and the image
  each have at least one resident copy (device or host). Validity is maintained eagerly:
  removing the last copy of a node deletes its subtree's snapshots (§9.4).
- There is at most one snapshot per `(anchor, tail tokens)`. Publishing a duplicate is a no-op
  that refreshes recency.

### 5.4 Memory pools

- **Device KV pools**: unchanged geometry, plane order, block-table matrix and consumer views
  (paged-kv §3–§4, §6.4, §10–§11). A page group is in exactly one state: `Free`, `Active`
  (owned by one sequence, private), `Cached` (owned by a node or snapshot tail), or `Filling`
  (transfer destination). `available = free + evictable_cached`.
- **Main pool size**: automatic sizing keeps the capacity curve. With the cache enabled the upper
  clamp `M_max = C·L` is removed (only the int32 token representation bounds it): pages beyond the
  active leases are cache-only device capacity. `infernix-serve` defaults `--kv-capacity` to `auto`
  with the cache enabled. Active admission still requires `M ≥ max(L, C)`.
- **Device state pool**: `C` active slots plus `D = device_snapshot_slots` snapshot slots in the
  existing slot-indexed layout (`ssm_states [128,128,Hv,C+D]` per layer, and so on). Snapshot slots
  are also the staging destination for taps (§7.2). Default `D = C + 1` with a Host tier (one
  resident snapshot per live conversation plus one staging slot) and `C + 2` without one.
- **HostSlabPool**: one pinned allocation of `host_cache_bytes`, divided into slabs. A slab holds
  one block bundle: the Main page packed with its Host page layout, then the backend page at the
  next 4 KiB boundary; `slab_bytes` is that record rounded up to 4 KiB. A snapshot image uses
  `image_slabs = ceil(image_bytes / slab_bytes)` slabs, not necessarily contiguous (the image's
  packed byte `o` lives in slab `o / slab_bytes`), and a snapshot with a tail one slab more. The
  free list is an index stack, O(1). There is no fragmentation and no geometry check: capacity is
  `free_slabs`. A nonzero budget smaller than one snapshot plus one block is rejected at startup.
  The pool is pinned in chunks of at most 4 GiB of whole slabs (one very large pinned allocation can
  fail or stall under WDDM); a slab never crosses chunks. A strided copy run joins consecutive
  pages only while their slab records share a chunk and advance by one pitch no larger than the
  device's maximum copy pitch. Any two records form a candidate run, so records in different
  chunks, or gigabytes apart in one, must be split explicitly. A 52 GB Host tier otherwise produced
  an invalid `cudaMemcpy2DAsync` that aborted the server.

### 5.5 Persistence (opt-in)

With `persistent_file` (`--prefix-cache-file`), the Host tier outlives the process. `infernix-serve`
resolves the path to an absolute one at launch. It rejects a directory, a missing parent
directory, or `--host-context-mib 0`, so an unusable location fails before any caching:

- **Save**, in the worker's orderly stop, which `Engine::stop()` or the Engine's destruction
  starts. `infernix-serve` calls `stop()` on a confirmed Ctrl+C (a second press within 5 s,
  `serve/stop_control.h`), Ctrl+Break, `SIGTERM` or console close. Running and queued requests
  then fail as Unavailable at the next unit boundary instead of holding the stop until they
  finish; the worker answers them before the cleanup that saves, so no answer waits for the
  save. One more Ctrl+C exits at once without saving: through the shared
  `PrefixCacheSaveControl` (`HybridPrefixCacheOptions::persistent_save`) the save stops before
  its next slab or before the rename, deletes its temporary file and ends, and `infernix-serve`
  waits up to 2 s for that before exiting. A save not yet begun never begins, and one still in
  the Device drain is not waited for. The console-close handler blocks while `main` unwinds, but
  Windows ends the process about 5 s after a close, which leaves the temporary file until the
  next save. Either way an unfinished save leaves the previous file in place.
  `Program::shutdown_cleanup` releases every lane first, so requests still in flight write their
  committed blocks through, and saves before the cleanup drops the cache. Every Host write
  lands, then every retained (not superseded, §9.3) Host-resident snapshot whose anchor path is
  Host-resident, and exactly those paths, are written parents first with their slab bytes (a
  temporary file renamed into place). Dead KV, superseded snapshots and Device-only content are
  not saved. A worker that ended on a fatal error saves
  nothing, so the previous file stays in place. A worker recovery (OOM or recoverable logic
  error) empties the cache like every cleanup, so a later save holds only what was cached after it.
- **Periodic save**, with `persistent_save_interval` (`--prefix-cache-save-mins N`, which requires
  `--prefix-cache-file`): the same save also runs while the Engine serves, at the first worker
  boundary once the interval has passed — also while requests run; it pauses generation for its
  duration — and only when the Host tier has been written since the last save. Like the shutdown
  save it writes `<file>.tmp` and replaces the file only once complete; stopping the Engine
  abandons a periodic save in progress. The Engine core tracks the interval
  (`prefix_save_interval_`); the Program gates on the Host-write counter
  (`Program::save_hybrid_cache_now`).
- **Load**, at Engine construction before any request: the file is used only when its fingerprint
  (absolute artifact path, size and modification time, prefill signature, KV storage, speculative
  backend, RoPE scaling, and the product binary's identity — build id plus executable size and
  time, so any rebuild invalidates it) and its Host geometry equal the running Engine's, and its
  size matches its tables. The file (format 3) holds the header, the block table, the snapshot
  table and only then the slab bytes, so the loader chooses before it reads any slab. A Host tier
  that holds the whole file restores all of it. A smaller one restores whole snapshots, greedily
  by the GDSF density of §9.3 without its time-dependent base — (1 + hits) × the prefill a
  restore saves from the root, per byte of image, tail and anchor path — each with the path
  blocks it needs and no others, and reads only those slabs (`plan_host_restore`); the startup
  log then warns `prefix cache partly restored` with the kept and saved counts and the Host tier
  the file needs. A tier that holds none of the snapshots restores nothing, since a restore keeps
  only the blocks its snapshots resume through; the log then warns `prefix cache not restored`
  with the tier the file needs, and that the save at shutdown replaces the file. Entries are rebuilt Host-only, parents before children, without evicting
  anything, and their first requests restore blocks and images through the ordinary Host restore
  path. A damaged file loads nothing.
- The startup log shows the read of an accepted file as a progress phase (`loading prefix cache`,
  then `prefix cache read | bytes | time | rate`), then reports what was restored or why nothing
  was; the shutdown log reports the save.

### 5.6 Host state precision

Snapshot images take most of a full Host tier: in NInfer's production runs of this cache (27B,
DFlash2, a full 52 GB tier) images held a median 34–79 % of the used bytes per run, and the FP32
Gated DeltaNet recurrent state is 144 of an image's 186.8 MiB (§3.2). `--cache-host-state`
(`HybridPrefixCacheOptions::host_state_precision`, Qwen3.5 only) chooses its Host form:

| form | recurrent state per 27B image | image (DFlash2) | restore |
|---|---:|---:|---|
| `fp32` (default) | 144 MiB | 186.8 MiB | exact |
| `fp24`: sign, exponent, 15 mantissa bits | 108 MiB | 150.8 MiB | relative error ≤ 2^-16 per value |
| `bf16` | 72 MiB | 114.8 MiB | relative error ≤ 2^-8 per value |

- The StateImage's Host layout (`StateImageSpec::recurrent_host`) carries the packed form, so Host
  slab counts, GDSF sizes, restore bytes and the persistent file's geometry all use the smaller
  image; the file fingerprint also records the form.
- Writes pack each layer's state with `ops::pack_fp32_state` (round to nearest even) into a Device
  staging buffer on the transfer stream and copy it out; restores copy it into a second staging
  buffer on the restore stream and unpack it with `ops::unpack_fp32_state` (exact) before that
  layer's event, so the layer-pipelined restore (§6.5) is unchanged. Both buffers hold one layer's
  packed state (2.25 MiB for 27B `fp24`) and are planned with the StateImage pool. Conv state,
  continuation hidden, DFlash rings and the KV window stay exact.
- Device snapshots stay exact, so the same snapshot resumes identically from its Device slot and
  rounded from the Host (`fp24`/`bf16`). Each Host restore rounds once; a conversation restored from the Host every
  turn accumulates one rounding per turn on state that the GDN decay partly forgets. On 18
  Host-restored 27B turns both forms met the resume-equivalence criterion of §13.2 (greedy
  agreement no worse than a different prefill chunking); NLL was not measured. The agentic A/B
  showed no consistent gain at a 16 GB Host tier (§16.6), so `fp32` stays the default and the packed
  forms are an option for Host tiers too small for the working set.

---

## 6. Admission (lookup, choice, capacity)

### 6.1 Lookup

`PrefixCache::match(prompt)` runs on the worker:

1. Walk from the root. For block `b < floor((n-1)/64)`, find the child by `block_hashes[b]`,
   then compare tokens and extra exactly. Stop at the first miss. This gives the matched path
   `N_0..N_{k-1}`, `k` full blocks.
2. Collect candidate snapshots: every snapshot anchored on the matched path (walk each node's
   list) whose tail tokens equal `prompt[64·(anchor.depth+1) .. F)`, with **`F ≤ n − 1`**. At
   least one prompt token is always prefilled, so logits, continuation hidden and MTP/DFlash
   bridges come from the normal path. No full-hit path exists.
3. Frontiers inside a Vision token span are not valid resume points, and neither are frontiers
   past an item's start in the 64-token block it begins in: a snapshot's key is its anchor path
   (each full block carries the media key of the items beginning before its end) plus its tail
   tokens, so an item lying wholly in the tail block is in no key, and two prompts differing only
   by it would share the snapshot (`media_exclusion`). Tap placement never creates them, and match
   rejects them (both models).

Complexity is O(k + snapshots on path). A 240 k prompt is 3,750 hash probes and exact 256 B
compares: tens of microseconds.

### 6.2 Choice

Candidates: root, the deepest valid snapshot `s*`, and the deepest valid snapshot whose image and
path are fully device resident, `s_dev`. At most three. For each:

```text
cost(s) = restore_seconds(s) + prefill_seconds(base=F_s, tokens=n-F_s)
restore_seconds = (host_path_bytes + host_image_bytes + host_tail_bytes) / measured_h2d_bw
                  + per_batch_latency
```

`prefill_seconds` is the existing calibrated machine model (`context_cost.cpp`: linear tokens
plus `B·S + S(S+1)/2` attention pairs, keyed by `prefill_signature`; the compiled RTX 5090
preset's transfer rows are unified from the measured 2026-08-24 transfer corpus, and a fresh
machine-only transfer calibration replaces them without loading a model). Pick the minimum. Ties
favour fewer transferred bytes. This is O(1) and deterministic, and the cost model only ranks
feasible choices.

### 6.3 Capacity

```text
need_pages(s) = host_only_path_blocks(s)          // H2D destinations (shared once restored)
              + (s.tail_len>0 ? 1 : 0)            // private COW copy of the tail
              + growth_pages(first unit, base F_s) // the first prefill chunk (or a resumed
                                                   // request's replay coverage)
need_state_slot = 1 active slot (a lane implies a free active slot)
```

A quote keeps `s` when `need_pages(s) ≤ free + evictable`, where evictable pages exclude pages
pinned by this source's own path; otherwise it tries the next cheaper-to-materialise candidate:
`s_dev`, then root. Root is always quoted. Later units reserve their own growth as they run
(§9.5), so admission does not hold a whole output window up front. When staging cannot make
room from the cache, the shortage goes back to the Engine, which pauses a younger request or keeps
the request queued, exactly as for a checkpoint source.

**Backfill proof** (engine-architecture §5.2) uses the same arithmetic:
`need(borrower) + need(head root) ≤ free + all_evictable + Σ donor entitlements released`.
The Engine does not issue it: a blocked FIFO head is never overtaken. The proof that was
measured and rejected is in §16.7.1.

Every unpinned Device-resident cache entry (node or snapshot tail) owns its page bundle
exclusively, so evicting one returns exactly one page to each pool and the arithmetic is exact.
Exact-frontier tap tails are copied into their own pages for this reason (§7.2). Candidates with a
block another admission is still filling are skipped.

### 6.4 Admit

Admission is the Engine's ordinary binding transaction. `hybrid_sources` quotes the request's
sources in preference order (the chosen snapshot path, then a root start); the Engine passes each
to `start_binding` until one reserves, and `poll_context` completes it. Staging
(`start_hybrid_binding`) runs in the `start_binding` call:

1. Re-validate the quoted snapshot and path. Pin every path node up to `F_s` (removed from the
   device LRU) and pin `s`.
2. Plan the binding's first unit exactly as a checkpoint binding does (a prefill chunk, or for a
   resumed request its replay coverage). Evict from the device LRU until the pools hold every page
   the binding needs: the first unit's growth beyond `F_s`, the private tail page, and one per
   host-only path block and host-only tail. When the cache cannot supply them, the pins are
   dropped and the shortage goes back to the Engine, which reclaims (§9.5) or pauses a younger
   request and tries again. Reserve the lane's StateImage destination slot.
3. If anything is host-only, open a restore batch on the dedicated restore stream (ordered after
   the compute stream's queued work, since destinations may have been read by earlier kernels):
   - host-only blocks: materialize destination pages, adopt them as cache references, mark the
     nodes `Filling`, and copy the slabs in runs of consecutive pages and slabs;
   - host-only tail: the same into a cache-owned page (the snapshot's tail is Device-resident
     again afterwards);
   - host-only image: copy the image slabs straight into the reserved destination slot.
   The batch is enqueued in the order a forward pass reads it (§6.5).
4. Prepare the page-prefix forks: path pages are shared by reference, the growth is reserved, and a
   partial tail gets a private destination page.

Completion (`complete_hybrid_binding`, in the next `poll_context`) builds the lane without waiting
for the copies: the compute stream waits for the restore's prelude, the partial tail is D2D-copied,
the forks commit, and the state is reset, D2D-copied from the snapshot's device slot, or restored in
place. The lane takes over the path pins and the snapshot pin is dropped; a restore batch holds its
own pins on the nodes and snapshot it copies until it lands.

Admission never evicts anything that another sequence has pinned. Evictions come from the device
LRU (§9.1) and complete synchronously: dropping a device copy is bookkeeping, since the data is
already backed up or deliberately discarded.

### 6.5 Restoring

A restore batch never holds its admission. `submit_restore` enqueues it on the restore stream in
the order a forward pass reads it, recording an event after each part:

1. the **prelude**: the snapshot tail bundle, every restored block's backend page, and the image's
   continuation hidden and DFlash local state;
2. then, for each model layer in forward order, that layer's state: a full-attention layer's KV
   planes of every restored block, or a linear-attention layer's conv and recurrent state.

`land_restore` makes the compute stream wait for the prelude (activation copies the tail and the
MTP bridge reads the backend pages and hidden) and hands the lane a ticket for the per-layer
events. The lane's first prefill pass waits for each layer's event just before that layer
(`TextContext::run_layers`), so it computes the early layers while later ones are still arriving;
later passes are stream-ordered behind it. The chunk function itself looks the events up by
ticket (`PrefillContext::take_layer_ready`) just before its pass, because `poll()` retires a
landed batch and recycles its events, and program code between chunks polls: a batch already
retired has landed, so the pass has nothing to wait for. A lane released before its first pass makes the compute
stream wait for the whole batch, because the state slot it returns may still be a destination.

The index keeps the batch's nodes and tail `Filling`, and the batch keeps them and its snapshot
pinned, until `poll()` (every admission quote, and the block publication after each KV commit)
or `drain()` sees the last event. So no eviction,
dead-KV reclaim or Host write can free a slab or page a copy still reads or writes. Other admissions
skip `Filling` candidates for that short window.

Consequences:

- A Host revisit does not wait for the host to notice the copy finished: under concurrency that
  would be the rest of the other lane's decode round (~12 ms measured), and with an idle Engine a timer
  tick.
- The copy overlaps the restored request's own first prefill chunk: for a long context, the prefill
  of new tokens hides most of a multi-GB restore.
- Other lanes' decode rounds queue behind that prefill chunk as for any prefill. When the chunk is
  much shorter than the copy (a few new tokens after a very long restored context), they can wait up
  to the copy's remaining time once.

Failure: a CUDA error in a restore job is Engine-wide, as today. A request cancelled while staged
(before activation) waits for the restore stream, returns every destination and reservation, and
releases its pins.

### 6.6 Prefetching the blocked head

When the Device pool cannot hold every conversation, each admission restores most of its path
from the Host tier (the production agent log of 2026-09-26: 2.59 TB, a median 2.7 GB per turn).
For a short turn the first prefill pass waits for those copies, and other lanes' decode queues
behind it. The FIFO head usually waited seconds to minutes for a lane or for pages before that,
so its restore can happen during the wait instead.

- When the head stays blocked (the Engine does not backfill, §6.3), the Engine asks the Program to
  prefetch for it. The Program matches the prompt as a quote would, takes the source admission
  would choose, and copies up to 256 of its Host-only path blocks into Device pages. They are
  ordinary cached blocks: `Filling` until the batch lands, then unpinned at the MRU end of the
  device LRU. Admission later finds them Device-resident and restores only the rest.
- Pages come from the free pool and from host-backed cached blocks, least recently used first.
  The head's path is pinned meanwhile. A prefetch never drops a block's last copy, never waits for
  a transfer, and never runs beside an open admission or another prefetch. Active leases may evict
  the prefetched blocks like any cache.
- One batch is about 550 MB for 27B INT8 KV (about 20 ms of PCIe). The Engine retries for the same
  head only while the last attempt copied blocks or the spare room grew, because matching walks
  the whole prompt path.
- A quote whose candidates cross a landing prefetch waits for it (`settle_prefetch`) instead of
  skipping those candidates for a shallower source. A lane's own restore batches are never waited
  for synchronously (§6.5).

In the production log about 57 % of the restored bytes could have been copied this way. The rest
did not fit beside the active sequences while the head waited.

---

## 7. Prefill, taps, decode, finish

### 7.1 Tap planning

`plan_taps(n, base F_s, hints, existing frontiers, Vision exclusions)` returns taps sorted by
position, each `{p, placement}` with `F_s < p ≤ n − 1`, `p` not strictly inside a Vision token span
(a candidate inside one moves to the span start), and no existing or already-planned snapshot at
or near `p` on this path.

Candidates, in priority order:

| priority | source | placement | rationale |
|---|---|---|---|
| 1 | explicit markers (OpenAI breakpoints, Anthropic `cache_control`, C++ `PromptInput` markers) | exact | the client names reuse points |
| 2 | start of the final assistant generation opener | exact | the next turn re-renders the history after it (for example, stripped thinking) |
| 3 | end of tools, end of the leading System/Developer block | exact | compaction and new sessions sharing the preamble |
| 4 | `n − 1` ("prompt tail") | flexible | regenerate / retry of the same prompt |
| 5 | geometric ladder: for k = 0,1,…, `n − G·2^k` (G = `tap_ladder_tokens`), snapped back to a message boundary within the minimum gap | flexible | edits deep in history. Spacing grows with distance, so there are about log2(n/G) taps |

- **Exact** taps split the prefill chunk at `p` (one more forward pass each) and snapshot there.
  Semantic boundaries are where later prompts diverge, so the exact position is worth the split.
- **Flexible** taps never split: the snapshot is taken at the end of the chunk that reaches `p`, or
  at the start of the prompt's final chunk when `p` lies in it (the prompt tail always does). A
  chunk boundary costs nothing beyond the snapshot copy.
- Semantic boundaries (generation opener, structural) closer than 64 tokens form one cluster and
  only its earliest position is kept: a short user turn puts the system-block end next to the
  opener, and a snapshot at the system-block end serves new conversations sharing it while the
  next turn recomputes fewer than 64 tokens.
- A snapshot serves every prompt that diverges after it, so proximity only makes a *later*
  candidate redundant: a non-explicit candidate is dropped when an accepted tap, an existing
  snapshot on the path or the base lies at most 64 tokens before it. Ladder candidates keep
  `tap_min_gap` (default `max(1024, chunk)`) on both sides instead. The opener therefore absorbs
  the prompt tail in chat traffic, leaving one split per request.
- Only markers with explicit evidence (a client-named breakpoint) are priority 1. Protocol-automatic
  markers (OpenAI default caching, Anthropic automatic `cache_control`) are planned as structural
  boundaries, but they mark the conversation's latest turn rather than a prefix conversations
  share.
- Explicit and structural taps (not protocol-automatic ones) are published as `Boundary`
  snapshots: conversations may share them, so a lineage moving past one supersedes it only while
  no other conversation has continued from it (§9.3). A cluster keeps this from any member it
  drops.
- A request that resumed from an endpoint snapshot proves its client echoes generated turns token
  for token (agent loops, preserved reasoning), so its own endpoint serves the next turn and the
  generation opener is not tapped. Measured on a tool-calling agent trace (27B NVFP4, INT8 KV,
  `--preserve-thinking`), the opener split cost about 15 ms of a ~70–130 ms turn TTFT. Requests
  that resumed from a tap keep the exact opener: their client re-renders history.
- Hints are the Frontend's existing `message_boundaries` plus the structural boundaries it already
  computes.
- At most `max_new_taps` (default 8 with a Host tier, 2 without) taps are kept per request.

Tap placement is a function of the prompt, so it is deterministic. Endpoint snapshots are exact
(§7.5).

Exact taps are the only prefill splits of a cached lane. The chat template's rewrite execution
frontiers (after each assistant header, after `<think>`, after the reasoning close) split Legacy
prefill for its rewrite checkpoints and execution provenance. The cache captures nothing there, so
a cached lane ignores them; with the cache disabled, prefill still splits there, and Replay
repeats every split the ledger recorded. Each split is a whole extra pass over the model. A short
chat turn used to prefill as four passes (reuse point, opener, `<think>`, reasoning close). Now it
takes two (to the opener, then the rest), or one when the opener is dropped, unless a client
breakpoint or structural boundary falls inside the new tokens.

### 7.2 Tap publication

At the chunk boundary the tap takes a staging device snapshot slot, copies the lane's committed
StateImage into it (including the continuation hidden of column `p − 1`, which prefill keeps while
taps remain) and waits as a **pending tap** of the lane. It is published as soon as the blocks it
anchors on are committed tree nodes:

- the anchor `p/64 − 1`, which for an MTP backend (one token behind the text frontier) commits
  only after the next chunk even when `p` is page-aligned;
- for `p % 64 ≠ 0`, block `p/64` as well, whose first `p % 64` columns are copied into a
  cache-owned tail page, so every cache entry keeps an exclusive page (§6.3).

Publication creates a `Snapshot{Tap}` with `device_slot` = the staging slot and enqueues D2H
write-through of the image (and tail) into host slabs; `live_snapshots_below++` along the path.
Once write-through completes, the slot becomes an **evictable device snapshot** (§9.2). A finishing
lane publishes its remaining pending taps from its own last page, or drops them.

### 7.3 Recomputed region

When `F_s < 64k`, blocks `[F_s/64 .. k)` already exist in the tree but are recomputed, because the
recurrent state must be rebuilt. The sequence writes them into its own private pages. At block
commit (§7.4), each such block finds the existing node. When no other sequence maps its Device copy
and no transfer reads it (the node is unpinned), the node adopts the sequence's page and its old copy
returns to the pool, so a recomputed block never occupies two pages. Pinning the old copy beside the
private page would turn evictable cache, which admission counted as room, into a second resident
page per block: a long replay in a pool sized to one context would then exhaust it before its first
decode unit. Only a copy that is already pinned leaves the page private (`Duplicate`, freed at
finish). KV-write elision, which maps the existing pages and discards those writes, is an optional
optimisation (§16.7.2).

### 7.4 Block commit (prefill and decode)

After any commit that advances every enabled pool's committed frontier across a block end
`64(b+1)`:

- If `child(N_{b−1}, key(b))` exists with a pinned Device copy: the sequence's page stays private
  (`Duplicate`). If it exists host-only, or with an unpinned Device copy, it adopts the sequence's
  page as its Device copy (the unpinned copy is released). Otherwise **insert** a node owning the
  sequence's page. The node stays pinned for this sequence.
- D2H write-through of the lane's Device-only nodes is enqueued in one batch when the lane releases
  its path (finish, abort or cancel), before the nodes become evictable. Batching coalesces runs of
  consecutive pages and slabs into one strided copy per plane, and pinned nodes need no backup yet.

The block-table row is unchanged, so no GPU work is needed.

Only committed tokens count. Speculative provisional lead, rejected columns and MTP/DFlash lag are
excluded by requiring every enabled pool's *committed* frontier (paged-kv §9.1).

Decode blocks become cacheable the moment they fill. A later request that shares a long generated
output, such as an agent re-sending the assistant turn, can resume from the endpoint snapshot
(§7.5).

### 7.5 Finish and cancel

At terminal settlement (Finish, or Cancel after at least one committed unit):

1. If the request is cache-enabled, every pool has committed the frontier (the backend up to its
   own frontier, `F_end − 1` for MTP) and `F_end − (deepest snapshot on path) ≥ 64`:
   - The active StateImage itself becomes the snapshot image (frozen, no copy) in a device snapshot
     slot; if none is free, one is evicted (§9.2), otherwise the endpoint is skipped.
   - The partial last page (`F_end % 64 ≠ 0`) moves to the snapshot as its tail. There is no COW,
     because the writer is terminating. The backend page keeps its own committed extent.
   - Publish `Snapshot{Endpoint}` and enqueue D2H write-through of the image and tail.
2. For every pinned node: `active_refs--`. A node that reaches 0 goes to the device LRU tail
   (§9.1), inserted in **reverse block order**, so deeper blocks are evicted before shallower
   ones.
3. Free `Duplicate` and growth pages. Release the active state slot.

`Disabled` requests (Serve warmup, `--no-prefix-reuse`) never insert nodes or snapshots.
Their pages are freed at terminal.

---

## 8. Engine and API

### 8.1 Program API

```cpp
struct SourceCandidate {
    std::uint32_t reused_tokens = 0;
    std::shared_ptr<const detail::HybridQuoteImpl> hybrid;   // set for a hybrid source
    PrefixReusePath reuse_path;             // HybridEndpoint | HybridSnapshot for a hybrid hit
};
[[nodiscard]] std::vector<SourceCandidate> hybrid_sources(const RequestBasePlan&,
                                                          std::uint32_t maximum_frontier); // §6.1-6.3
[[nodiscard]] bool hybrid_reclaim(runtime::ContextResourceUsage shortage);                // §9.5
[[nodiscard]] std::optional<std::uint32_t> hybrid_prefetch(const RequestBasePlan&);       // §6.6
[[nodiscard]] std::uint32_t hybrid_prefetch_room() const noexcept;
void hybrid_hold_queue(std::span<const RequestBasePlan* const> queue);                   // §9.6
[[nodiscard]] std::uint64_t hybrid_cache_epoch() const noexcept;                         // §9.6
void set_hybrid_cost(const runtime::prefix_cache::CacheCostModel&);                       // §6.2
void set_hybrid_coalesce_wait_limit(double seconds);                                     // §12.2
[[nodiscard]] HybridCachePersistence attach_hybrid_cache_file(...);                      // §5.5
[[nodiscard]] std::optional<HybridCachePersistence> hybrid_shutdown_save() const;
[[nodiscard]] HybridPrefixCacheStats hybrid_stats() const noexcept;
void shutdown_cleanup() noexcept;           // orderly stop: write through, save, then clean up
// Shared: start_binding (dispatches on SourceCandidate::hybrid), poll_context, reserve_units,
// start_pause, advance_prefill, advance_replay, decode, commit, finish, abort.
```

A hybrid request plans no capture groups, so the Program never offers a checkpoint capture; taps are
internal to prefill. `finish` publishes the endpoint into the tree and returns no checkpoint;
`abort` publishes it too when the lane's committed state is consistent.

### 8.2 Engine

The Engine core owns scheduling, binding, incremental unit reservation, preemption and commit
orchestration; its `HybridResourceManager` connects them to the Program's index, where retention
policy lives:

- `candidates` returns the Program's hybrid sources; empty while a prefilling sibling is about to
  publish the snapshot the request should resume from (§12.2), which leaves the request queued.
- `reclaim` evicts cached Device blocks (`hybrid_reclaim`); when nothing is evictable it reports
  `Blocked`, and the Engine pauses a younger request.
- A paused request recovers by Replay, from the deepest source the tree then holds; a pause
  publishes nothing beyond the blocks and snapshots the lane already committed. An MTP lane's
  Replay bridges its drafter from the snapshot's continuation hidden, which every image holds.
- While the FIFO head waits, the Engine asks for a prefetch of its Host-only path (§6.6).
- After each admission pass the Engine passes the queue to `hold_queue`, which recomputes the
  Program's queue holds when the queue or the snapshot epoch changed (§9.6).
- A waiting request retains no source (queue holds only order eviction), and a lane that frees
  quotes the tree again. A stale quote binds as an invalid source
  (`BindingReservation::source_valid` false), so the Engine moves to its next candidate; a shortage
  the pools could hold at all lets the request wait for resident progress.
- `HybridPrefixCacheStats` feed the `throughput` record's `context_cache.hybrid` object.

### 8.3 Frontend and protocol mapping

- `PreparedPrompt` carries `block_hashes` and `tap_hints` (sorted `{position, priority}`).
  `PromptIdentity` keeps the rewrite frontiers, which only split prefill so Replay repeats the
  decomposition.
- `ContextCacheHints` carries the markers and `allow_engine_automatic_shared_prefixes`:
  - explicit-evidence markers map to priority-1 tap hints, automatic protocol markers to
    `Automatic` hints (planned as structural, published as ordinary taps);
  - `allow_engine_automatic_shared_prefixes` false (a protocol write-policy mode) withholds only
    the Engine's tool-boundary marker. There is no session key: content addressing finds session
    chains.
- External protocol behaviour:
  - OpenAI `prompt_cache_*` and breakpoints, and Anthropic `cache_control` validation, limits
    (four distinct breakpoints) and error cases are unchanged.
  - Breakpoints mean "tap here" (priority 1). Protocol write-policy modes
    (`mode:"explicit"`, Anthropic `cache_control`-only requests) do not suppress automatic taps:
    taps are cheap and content-deduplicated, so markers can only add reuse.
  - `cached_tokens` and `cache_read_input_tokens` report `reuse_tokens`. The streaming
    `message_start` timing is unchanged, because the quote fixes the value at admission.

---

## 9. Eviction

### 9.1 Device KV (LRU, tail-first)

- One intrusive list of `Cached` device pages whose owner has no refs and no pins: nodes with
  `active_refs == 0 && restore_pins == 0`, and snapshot tails with `restore_pins == 0`. A pinned
  snapshot (an image or tail transfer in flight, or a quote being bound) pins its anchor path, so
  an unbacked eviction (§9.4) never removes a subtree that holds it.
- On a hit, touched nodes move to the MRU end.
- On release, nodes are appended in reverse block order.
- Allocation pops from the LRU head:
  - **Host-backed** entries (host `Resident`): drop the device copy. Free.
  - **Unbacked** entries, which occur only when the host is disabled, full, or write-through is
    still filling: the node loses its last copy, so apply §9.4.

Two lists are kept, *backed* and *unbacked*, and backed entries are always consumed first.

### 9.2 Device snapshot slots

Slots hold at most `D` images. A sequence about to snapshot past its previous snapshot (the one
it resumed from, or its previous tap in the same prompt) supersedes it first (§9.3), so the slot
comes from its own lineage when it can. If the new snapshot is then not published (no slot, no
StateImage, a dropped tap, a full snapshot table, a failure while publishing), the supersession is
undone: the previous snapshot stays the lineage's resume point, unless the sequence has published
a deeper snapshot since. Left superseded, it was the first Host victim, and the conversation's
next turn resumed from nothing. A tap or endpoint takes a slot in this order:

1. a free slot;
2. a slot owned by a superseded snapshot, oldest supersession first; the snapshot keeps its Host
   copy or, without one, is deleted;
3. a slot owned by a Device-only snapshot (no Host copy: the Host tier is full, disabled or
   evicted it): the one with the lowest GDSF priority (§9.3), when the new snapshot's estimated
   priority (no hits, and the blocks since the sequence's previous snapshot its own) is at least
   as high, or when Device-only snapshots own every one of two or more slots. The snapshot is
   lost, and `L` rises to its priority;
4. the least recently hit Host-backed snapshot's slot, which loses only its Device copy.

Otherwise the tap or endpoint is skipped and counted (`device_slot_refusals`,
`taps_skipped_no_slot`, `endpoints_skipped`). A Device-only owner's slot is its last copy, so value
decides there rather than recency: least-recently-hit eviction let a short request's snapshots
push out the snapshot a long conversation resumes from, and taking Host-backed slots first left
owners that Host eviction had made Device-only in their slots for good (§16.5). With `D ≥ 2`,
Device-only owners hold at most `D − 1` slots, though: `L` rises only on an eviction, so owners worth more than every
new claim (a long prompt's hot snapshots after Host write-back stripped their Host copies) kept all
`D` slots for the rest of the session, and no new conversation could publish a snapshot (issue
#29). The most valuable keep their slots; the last one rotates.

### 9.3 Host (superseded snapshots first, then GDSF; dead-KV first)

**Supersession.** In a conversation the next request resumes from the newest snapshot of its
lineage, not from the one the current request resumed from. When a sequence is about to publish a
deeper snapshot on its path, the snapshot it resumed from becomes *superseded*, and so does the
previous tap it captured in the same prompt when the new snapshot is a tap, before the new snapshot
takes a Device slot or Host slabs: only a request diverging before the newer snapshot (a retry, an
edit) can still use them. The endpoint leaves the prompt's last tap retained, since a next turn
whose template re-renders the reply (stripped thinking) resumes from that tap. A hit on a superseded
snapshot retains it again, until that lineage moves on. A `Boundary` snapshot (a tap at a client
breakpoint or structural boundary, or at the divergence of coalesced requests, §12.2) may be shared
by conversations, so it is superseded only while no other conversation has continued from it: while
the tree below it is a single chain. Until then it is just its lineage's snapshot.

**Passed endpoints.** When a lineage supersedes the snapshot it resumed from, every `Endpoint`
whose nearest snapshot above it is that one, that has never been resumed from, and whose path the
lineage's tokens leave before reaching it, is superseded too, first. Such an endpoint serves only an
exact replay of its reply, and the conversation that went past its parent did not send one: a
client re-rendering the reply (stripped or normalized thinking), a retry, or a branch. Endpoints
resumed from (exact-replay clients) are left retained, and so is everything below a `Boundary`
parent, whose endpoints may be other conversations'. Without this, a re-rendering conversation's
endpoints were never superseded: Device-only they held their slots for good, and the lineage's own
resume point became the only superseded owner, the first to go.

Allocation of `k` slabs:

1. **Dead KV sweep**: pop host-resident nodes with `live_snapshots_below == 0`,
   `active_refs == 0` and no pins, leaves first. These can never produce a hit.
2. Otherwise evict the oldest superseded snapshot entirely (both copies; `L` is unchanged), then
   repeat step 1.
3. Otherwise evict the retained snapshot with minimum `H`, then repeat step 1 (its exclusive path
   has just become dead). Update `L := H(victim)`. A victim still complete on the Device (image in
   a device slot and tail resident) only gives up its host copy and stays restorable.

A snapshot image write stops at step 3 when the victim is worth more than the new snapshot
(`H(victim) > H(new)`): GDSF never inserts what it would evict next, and the new snapshot stays
Device-only (§9.2). KV block writes (write-through at release) are not bounded this way.

```text
H(s)  = L_s + F(s) · C(s) / Z(s)                // L_s: L when s was published or last hit
C(s)  = prefill_seconds(base=F_a, tokens=F_s−F_a) − restore_seconds(image)   // clamp ≥ 0
        where a = nearest retained (not superseded) snapshot above s on its path, whatever its
        tail (or root, F_a = 0)
Z(s)  = image_bytes + tail_bytes + exclusive_path_bytes(s)
        exclusive_path_bytes: host bytes of the nodes on path(s) below which s is the only
        retained snapshot
F(s)  = 1 + hits(s)                             // hits since publication
```

- Each snapshot records its nearest snapshot above it on its path (`ancestor`) and the snapshots
  that record it (`dependents`); a new snapshot between them takes over the dependents below it,
  and a removed one hands its dependents to its ancestor. `C` and `Z` are recomputed for the
  snapshot and for those whose nearest retained ancestor or exclusive path it changes, when it is
  published, hit, superseded, retained again or removed.
- Valuing against the nearest *retained* ancestor makes a conversation's newest endpoint carry the
  whole conversation-specific prefill (its superseded predecessors go first), and a shared
  boundary its own prefix. Valuing only against aligned (`tail_len == 0`) ancestors, as before,
  priced every tailed endpoint as a full re-prefill from the root: stale endpoints of long
  conversations crowded out shared boundaries and fresh endpoints, which were evicted before the
  next turn (the production agent log of 2026-09-26: 68 turns re-prefilled 758K tokens behind a
  stuck resume point, 24 subagent turns prefilled from the root beside a cached 19.8K-token
  shared prefix).
- `C` uses the same calibrated model as §6.2, so eviction and admission agree about value.
- Aging comes from `L`, so snapshots that are no longer hit fall behind new ones without timers.
- Victim selection scans the snapshot table, O(snapshots); valuation walks at most one path per
  affected snapshot. Snapshot count is bounded by `host_cache_bytes / image_bytes` (about 1,300
  for a 230 GiB Host tier with 27B DFlash2 images), so the policy is independent of the tier size:
  a small tier reaches step 2 and 3 often, a large one rarely.
- Pinned objects (`restore_pins`, `active_refs`, in-flight fills) are never evicted.

### 9.4 Losing the last copy

A node whose device and host copies are both gone is deleted together with its subtree. Every
snapshot anchored in the subtree is deleted, and `live_snapshots_below` is decremented along the
paths. A node with `active_refs > 0` always has a device copy, so this never affects an active
sequence. The subtree walk runs only in the unbacked cases of §9.1 and §9.2, and is bounded by
the subtree size.

### 9.5 Active guarantee

- Active growth is the Engine's incremental unit reservation, shared with checkpoint mode: each
  prefill, decode or replay unit reserves its pages before it runs.
- Cached pages never count against it: a shortage first evicts from the device LRU
  (`hybrid_reclaim`), so active growth always wins over cache. Only when nothing is evictable does
  the Engine pause a younger request (Replay recovery).
- Nothing active is ever evicted.

### 9.6 Queue holds

LRU and GDSF know nothing about the queue, which says exactly which conversations run next. When
several long conversations take turns through fewer lanes and their contexts together exceed the
cache, plain LRU evicts the conversation that has waited longest, which is the one admitted next:
every request then loses part of its path while it waits, and a single missing block sends it back
to a shallow snapshot. Each such miss re-prefills its whole context, and that allocation evicts the
next queued conversation, so the cache stays in this state. The production agent log of 2026-10-08
(Flash-Next, two lanes, about six subagents at 120-210K tokens, a 7.3 GB Host tier): when first
considered for admission 84-98 % of each prompt was cached, at admission 9-21 %, and 32 M of 36 M
prefilled tokens (about 6,200 GPU-seconds of 7,200) recomputed context that had been cached.

Holds use the queue as the eviction policy's lookahead:

- After each admission pass, the Engine gives the Program the base plans of the paused requests
  (they restore first) and then the pending ones, in admission order; a request no admission pass
  has planned yet is skipped. The Program matches each prompt and takes the snapshot admission
  would choose now (`choose`, Vision exclusions; a filling candidate stays eligible), and the index
  holds those snapshots with their queue rank, at most `kMaxQueueHolds` (32). Matching walks every
  queued prompt, so the holds are recomputed only when the queue or the index's snapshot epoch
  (bumped by every publication and removal) changed.
- **Host:** a held snapshot is never a slab or snapshot-table victim. Its path stays live, so the
  dead-KV sweep never takes it either. A snapshot image, tail or block write that would need its
  slabs is refused (`held_host_refusals`): by the queue, anything newly written is used after every
  waiting request. The new snapshot stays Device-only where it can, and a refused block stays
  unbacked.
- **Device:** held path nodes and held tails move to per-rank LRU lists. Eviction takes unheld
  host-backed entries, then held host-backed entries (highest rank first: dropping a backed copy
  costs only a later restore), then unheld unbacked entries, then held unbacked ones (highest rank
  first). Pins still come first, so active growth always wins (§9.5) and a hold can never block an
  admission or a unit reservation.
- A held snapshot that is removed anyway (its path lost its last copy) counts as
  `held_snapshot_losses`; Device copies of held entries evicted count as `held_device_evictions`.
- A paused request recovers by Replay from what the tree holds (Qwen3.5) or from its pause
  snapshot (Qwen3.8-Flash-Next, §17 Preemption), so its source is held like a queued request's,
  ahead of them.

Holds cannot make room that does not exist: with more queued context than the cache holds, the
requests at the back of the queue still lose theirs. They change who loses it, from every waiting
request partly to the furthest-back requests wholly, and they remove the miss cascade.
`--no-queue-holds` restores plain LRU/GDSF eviction for comparison.

### 9.7 Tool-call holds

Queue holds (§9.6) know only the requests already queued. An agent whose reply ends in a tool call
returns with the next turn once the tool has run, typically seconds later, while other
conversations' admissions push its blocks off the Device (KVFlow, NeurIPS 2025; Continuum, ICLR
2026, which pins a request's KV across tool calls). `--cache-tool-hold-secs N`
(`HybridPrefixCacheOptions::tool_call_hold`, Qwen3.5 only; default 30 s, `0` turns it off):

- When a finished request produced tool calls (`OutputSession::has_tool_calls`), the Engine holds
  what its next turn resumes from: the endpoint the finish published (an echoing client) and the
  prompt's last tap (a client re-rendering the reply), until `N` seconds have passed. A reply too
  short for an endpoint (fewer than 64 tokens past the deepest snapshot) holds the deepest snapshot
  the lane resumed from or published instead.
- The holds share the queue holds' ranks after every queued request's source, earliest deadline
  first, within `kMaxQueueHolds`, and so share their effect: the held paths' Device copies are
  evicted after every unheld entry, and a held snapshot is never a Host victim. A hold ends when
  the conversation's next request binds from one of its snapshots, or at its deadline; it never
  blocks an admission or a unit reservation.
- Qwen3.8-Flash-Next publishes endpoints asynchronously, after the lane may have been reused, so
  it has no tool-call holds: its default is zero and `normalize_engine_options` refuses another
  value.
- A hold changes which snapshot a conversation's next turn resumes from, not how any computation
  runs, but a different resume point is a different prefill decomposition and can move a greedy
  near-tie (§13.2), like any change of cache contents.
- `tool_call_holds` counts holds placed.

---

## 10. Invariants

1. Each device page group and each host slab has exactly one owner state:
   Free/Active/Cached/Filling, or Free/Node/SnapshotImage/SnapshotTail/Filling.
2. A tree node is immutable: its tokens, extra key and payload never change after insertion.
3. Every node on an active sequence's mapped path has `active_refs > 0` and a device-resident
   copy until the sequence releases it.
4. A snapshot exists only while it is valid (§5.3). Match returns only valid snapshots, and only
   with `F ≤ n − 1`.
5. Exact identity: a match implies exact equality of tokens and extra keys for every block and
   tail token. Hashes never decide equality.
6. A Filling destination is never mapped into a block table, and its readers wait on its event.
   A Filling source is never freed.
7. Taps are bit-identical to an unsplit run ending at the tap, for the same phase.
   Identity-padding for phase alignment is bit-exact.
8. `Disabled` requests leave no nodes or snapshots behind.
9. The worker is the only mutator. Transfers change residency only in `poll_transfers()` or at
   commit.
10. Cost models only rank choices. Capacity and validity checks never depend on predictions.

---

## 11. RTX 5090 / sm_120a optimisation requirements

### 11.1 Streams

- Restores run on a dedicated non-blocking restore stream, ordered after the compute stream's
  queued work (destinations may have been read by earlier kernels), with an event after the
  prelude and after each layer (§6.5).
- Write-through runs on the Program's transfer stream. Every write shares that stream and every
  restore the restore stream, so each list completes in order.
- Stream priorities are not set. The design gave restores the highest and write-through the
  lowest priority; measurement has not shown the need.

### 11.2 KV page transfer

Device plane order is unchanged: one page is `planes` contiguous slices, 64 planes for 27B INT8
plus MTP. The Host slab layout packs a block's Main page with its Host page layout and the backend
page at the next 4 KiB boundary, so a transfer is a pure copy with no requantisation, and restore is
bit-exact for every KV profile.

The copy engines move it. Runs of consecutive device pages whose slab records advance by one
constant pitch (within one pinned chunk and the device's maximum copy pitch) move as one
`cudaMemcpy2DAsync` per plane; a restore orders the planes by model layer. The copy engines reach 24–27 GB/s on the
measuring machine's PCIe 5.0 x8 link.

### 11.3 Other rules

- A snapshot image copy is a set of Device copies over the image's parts (48 SSM + 48 conv +
  hidden + ring), about 0.25 ms for a 27B DFlash2 image.
- CUDA Graph keys, decode graphs and block-table publication are unchanged. Prefill is not
  graphed.
- All cache bookkeeping is host-side O(1) or O(path). Index arenas are reserved at startup from
  `M`, `D` and `host_cache_bytes`.

### 11.4 Cost coefficients

Admission choice (§6.2) and Host valuation (§9.3) use the Engine's context-cost model: prefill
chunk, token and attention-pair coefficients measured for the artifact's prefill signature, and the
Host-to-Device transfer coefficients of the RTX 5090 class (a local preset can replace them).
Uncalibrated terms keep the index's generic defaults. No separate calibration runs at startup.

---

## 12. Restore pipelining and in-flight coalescing

1. **Layer-pipelined restore** (§6.5). The first prefill pass's layer `l` waits on
   the restore's event for layer `l` (`cudaStreamWaitEvent`), so the restore overlaps compute; the
   admission itself never waits for the copies.
   - Measured: §16.2 decision 8.
2. **In-flight prefix coalescing** (`hybrid_await_sibling`). An admissible FIFO head
   whose prompt shares more tokens with a lane still prefilling than the cache can serve now
   reports `TemporarilyBlocked`, holding no pins, until that lane's snapshot at the divergence
   publishes; it is then admitted from it.
   - Target: the block boundary `⌊d/64⌋·64` below the divergence point `d` (at most `n-1`),
     added to the sibling's remaining plan as an exact tap. A frontier inside a block would
     publish only once the sibling completes that block. The sibling's deepest planned exact tap
     at or below `d` serves instead when it is at least that deep, or when prefilling the tokens
     between them costs no more than one chunk's fixed cost.
   - A snapshot the sibling has captured in the shared prefix but not yet published (its block or
     MTP backend page is incomplete) is also waited for. It publishes within the sibling's next
     chunk.
   - It waits only when the prefill it saves exceeds the split it may add, and when twice the
     sibling's predicted prefill up to the target (other lanes' decode rounds interleave) is within
     half the Engine's queue timeout (`pending_timeout_ms`). A waiting head stays in the FIFO.
   - Vision placeholder tokens are equal for different media, so the shared prefix ends at the
     first media item the two prompts do not carry identically (content digest, grid, timing,
     token placement). A request whose shared prefix covers a sibling's image waits for the
     snapshot past it and encodes nothing for that image (ignis ADR 0035's fan-out case).
   - Every sibling prefill boundary re-arms admission, and the head stops waiting once the sibling
     passes the target, finishes or is cancelled. So a missing snapshot never blocks it for long.
   - Measured: §16.2 decision 7.

---

## 13. Test specification

`infernix_prefix_cache_index_test` implements §13.1 and `infernix_qwen3_5_hybrid_prefix_real_test`
§13.2 (see Status); the Op qualification of the unbuilt Ops is with their design in §16.7.2.

### 13.1 Host-only unit tests (`tests/runtime/test_prefix_cache_index.cpp`)

- **BlockTree**
  - insert/match with exact tokens and extra keys;
  - a forced constant `lookup_hash` must not produce a false hit;
  - different media digest with the same tokens must miss;
  - tail snapshot matches on exact tail tokens only;
  - `F ≤ n − 1` is enforced;
  - duplicate snapshot publication is a no-op.
- **Liveness**
  - `live_snapshots_below` stays correct under interleaved publish, evict and subtree deletion;
  - losing the last copy deletes exactly the subtree's snapshots.
- **Device LRU**
  - tail-first order after release;
  - hits move the whole path to MRU;
  - backed entries are consumed before unbacked;
  - pinned entries are never returned.
- **Host GDSF**
  - hand-computed cases: two siblings, nested ancestor/descendant, frequency;
  - dead KV is reclaimed before any snapshot;
  - the victim's exclusive path is freed;
  - `L` is monotonic.
- **Supersession and admission**
  - a lineage's previous snapshot is superseded, and a hit retains it again;
  - a `Boundary` snapshot is superseded only while no other conversation continued below it;
  - Device slots go to superseded owners, then to the least valuable Device-only owner for a new
    snapshot worth as much, then to the least recently hit Host-backed owner;
  - a Host image write displaces only snapshots worth no more than the new one.
- **HostSlabPool**
  - exhaustion, reuse and chunked allocation;
  - a slab never crosses chunks.
- **TapPlanner** (property tests over random prompts and boundaries)
  - all taps 64-aligned, in `(F_s, n−1]`, outside Vision spans;
  - deduplicated against the path;
  - priority order and budget respected;
  - the ladder stays within about log2(n/G) + 1 taps;
  - deterministic.
- **Admission arithmetic**
  - candidate fallback order;
  - Blocked vs Infeasible classification;
  - backfill proof on constructed states;
  - quote staleness via `cache_epoch`.

### 13.2 Real-artifact integration (the design's scenario set)

Each scenario runs for `--kv-dtype` in {bf16, int8, fp8, nvfp4, k8v4} × backend in {none, mtp,
dflash2}. Scenarios marked "full matrix" run for every combination; the rest use int8 × {none,
dflash2}.

| scenario | assertion |
|---|---|
| resume-equivalence (full matrix) | resumed vs root: first-token logits within tolerance; greedy top-1 agreement over 256 tokens ≥ the chunk-decomposition baseline (root with a different `--prefill-chunk`); CausalScoring NLL difference within the same baseline |
| multi-turn exact endpoint | turn k+1 reuses `F_end(k)` exactly, and the tail was COW'd |
| re-rendered history (thinking stripped) | reuse ≥ `floor64(n_k − 1)` |
| edit deep message | reuse = the deepest ladder tap below the edit |
| shared preamble across 8 sessions | device pages for the preamble counted once; all 8 hit |
| concurrency 8, identical prompts arriving together | correct outputs; no double restore of a Filling node |
| host-only restore (D snapshot slots evicted) | same outputs as device resume; `Restoring` observed |
| cancellation mid-prefill | taps and completed blocks published; next identical request reuses them |
| Vision: same image vs different image, identical tokens | hit vs miss; no resume inside a span |
| pressure with active growth | active request extends by evicting cache; bounded completion unchanged |
| host cache 0 | device-only cache works; unbacked eviction deletes subtrees correctly |
| `Disabled` request | tree and snapshot counts unchanged |
| protocol usage | `cached_tokens` / `cache_read_input_tokens` equal `reuse_tokens`; streaming `message_start` exact |

Fault injection covers:

- a failed host allocation at startup, which is a clear startup error;
- a forced CUDA error in a transfer job, which gives Engine-wide failure and cleanup with no leaked
  pins (checked by `prefix_cache_stats` after restart);
- `compute-sanitizer --tool memcheck` on one concurrency-8 scenario, for the lifetime claims.

---

## 14. Configuration

### 14.1 Shared code

The cache shares the Engine core, the scheduler, the binding/pause/replay transactions and the
logical KV page and StateImage stores with every request. It adds its own index and Host slab pool,
the page-prefix fork on `KVAddressSpaceStore` and copied-destination activation on
`StateImageStore`.

### 14.2 Configuration surface

```cpp
struct HybridPrefixCacheOptions {
    std::optional<std::uint32_t> device_snapshot_slots;     // --device-snapshot-slots
    std::optional<std::uint32_t> max_new_taps;              // --cache-taps-per-request
    std::optional<std::uint32_t> tap_ladder_tokens;         // --cache-tap-ladder (G)
    std::optional<std::uint32_t> tap_min_gap_tokens;        // --cache-tap-min-gap
    std::filesystem::path persistent_file;                  // --prefix-cache-file (§5.5)
    std::string persistent_identity;                        // set by the product binary
    PrefixCacheSaveControl persistent_save;                 // abandons the save (§5.5)
    std::filesystem::path disk_directory;                   // --prefix-cache-disk, Qwen4Exp (§17.1)
    PolicyValue<std::uint64_t> disk_capacity_bytes;         // --prefix-cache-disk-gib, offloaded MoE (§17.1)
    std::chrono::seconds persistent_save_interval{0};       // --prefix-cache-save-mins (§5.5)
    bool queue_holds = true;                                // --no-queue-holds turns off (§9.6)
    PolicyValue<std::chrono::milliseconds> tool_call_hold;  // --cache-tool-hold-secs (§9.7)
    HybridHostStatePrecision host_state_precision = Fp32;   // --cache-host-state (§5.6)
};

struct ContextCacheOptions {
    bool enabled;                                           // --no-prefix-reuse disables
    HybridPrefixCacheOptions hybrid;
    PolicyValue<std::size_t> host_capacity;                 // --host-context-mib: Host slab pool (auto or explicit)
};
```

Engine construction (`normalize_engine_options`) rejects `PolicyMode::Unset` and resolves every
`PolicyMode::Automatic` value into `.value`, so `Engine::options()` reports the effective values
while keeping `is_auto()` observable. With `C = max_concurrency`, `chunk = prefill_chunk` and a
Host tier present when the budget is nonzero:

| value | automatic resolution | reason |
|---|---|---|
| `host_capacity` | all families: `lines * KV_bytes(max-context) + 4 * max-concurrency * snapshot_bytes` (64 MiB grid, no hardcoded GiB floor; `lines = 1..3` from KV oversubscription), clamped to half of spare Host RAM after RAM experts and failing fast if below one snapshot; `0` disables Host tier | adapts Host tier directly to physical KV and recurrent state sizes without spilling experts to SSD |
| `device_snapshot_slots` | `C + 1` with a Host tier, `C + 2` without | one resident snapshot per live conversation, plus staging; without Host the slots are the only snapshot storage |
| `max_new_taps` | 8 with a Host tier, 2 without | without Host, taps would evict other conversations' snapshots |
| `tap_ladder_tokens` | `max(4096, 2·chunk)` | ladder taps land on chunk boundaries; a finer ladder only duplicates them |
| `tap_min_gap_tokens` | `max(1024, chunk)` | the same |
| KV capacity (`infernix-serve`) | explicit `--kv-capacity N\|auto` required | free VRAM becomes Device block cache (`auto`) or explicit token pool |

With the cache disabled, `host_capacity` and `device_snapshot_slots` resolve to 0 and a nonzero
explicit value is rejected.

---

## 15. Risks and mitigations

| risk | mitigation |
|---|---|
| Exact taps cost one prefill split each | Only semantic boundaries are exact (explicit, generation opener, structural); the prompt tail and ladder are flexible and cost no split. The proximity rule leaves one split per chat request, and none after an endpoint resume. The zero-split GDN tap (§7.2–§7.3) removes the rest if measurement shows it matters. |
| Snapshots crowd KV out of host memory | GDSF weighs bytes against recompute seconds on the same scale for both. Dead-KV sweep runs first. |
| Write-through competes with decode | Copy engines only, batched when a lane releases its blocks; decode rounds/s were unchanged with prefetch and write-through active (§16.3). Write-through can be throttled when decode is active without changing correctness. |
| Unbacked device eviction deletes subtrees | Only happens with no or full host cache. Backed entries are always preferred. |
| Large pinned allocations on Windows | Chunked allocation; the startup ledger reports the resolved size. |
| No session keys | Content addressing reproduces chain reuse; the protocol surface is unchanged. |
| A branch supersedes its parent's snapshot | A lineage that continues past the snapshot it resumed from supersedes it, even when another conversation (the branch's parent) still resumes there: at that moment the cache cannot tell a branch from the conversation's own next turn. With a Host tier the snapshot keeps its Host copy and the parent resumes from it. Device-only (`--host-context-mib 0`) it keeps its slot while an older superseded owner exists; endpoints that a re-rendering conversation went past are superseded first (§9.3, passed endpoints), so there normally is one. With every slot held by retained snapshots, the branch's next snapshot still takes the parent's slot. |

---

## 16. Standing decisions and rejected options

### 16.1 Standing decisions

- **One cache across every model.** Disabling the cache (`--no-prefix-reuse`) runs on the same
  Engine core from the root, with pause/Replay still available.
- **Chunk-boundary snapshots.** Only exact taps (explicit, structural, generation opener, branch,
  coalescing) split a prefill chunk; template rewrite frontiers do not. After an endpoint resume,
  the opener tap is skipped because the client echoes generated turns verbatim (§7.1).
- **One pinned Host slab pool, pinned in ≤ 4 GiB chunks.** KV blocks, snapshot images, and
  snapshot tails share one slab pool split dynamically by GDSF value; strided transfers never cross
  4 GiB chunk boundaries (required under WDDM).
- **Non-blocking layer-pipelined restores & coalescing.** Host restores overlap the first prefill
  pass layer by layer (§6.5); concurrent prompts sharing a new prefix wait for a boundary tap from
  the leading lane instead of prefilling twice (§12.2).
- **Eviction & supersession.** Dead KV goes first, then superseded snapshots, then lowest-GDSF
  retained snapshots (valued against nearest retained ancestor); queue holds protect waiting
  requests' resume sources (§9.6); blocked-head Host blocks prefetch into spare Device cache (§6.6).
- **Operational safety.** Restoring from a persistence file larger than `--host-context-mib`
  restores highest-value snapshots and their paths first (with a warning). Shutdown answers
  running/queued requests before writing persistence. Cancellations and failed admissions wait for
  the Device before returning pages or slots.

### 16.2 Rejected and not built

| Option | Status & reason |
|---|---|
| Legacy owner/checkpoint cache with heuristic planning search | **Replaced:** ownership-bounded reuse, up to 250 ms admission planning, chunk splits, Host fragmentation, ~25K lines. |
| Persistent backfill proof with 16K growth reserve | **Rejected:** shifts latency from short borrowers onto active long requests with negligible aggregate throughput gain. |
| Flexible taps evicted as a separate lower-priority kind | **Rejected:** broke regenerate-after-edit resumes under small Host tiers. |
| Host admission gated by `F*C/Z` instead of GDSF priority `H` | **Rejected:** stale high-value-per-byte snapshots locked new entries out of small tiers. |
| Qwen3.5 branch-point taps & pause snapshots | **Rejected:** no net gain on Qwen3.5 (Qwen4Exp enables both where expert-streamed calls are expensive). |
| Zero-split GDN state tap / phase-aligned chunked GDN | **Not built:** exact chunk-boundary D2D copies (~0.25 ms) suffice; build only if split cost dominates. |
| SM KV-transfer Op (`paged_kv_transfer`), output-boundary snapshots, KV-write elision | **Not built:** copy-engine `cudaMemcpy2DAsync` meets restore throughput without stealing compute SMs. |

---

## 17. Multi-tier residency and zero-token resume

Every model family composes the single shared `runtime::prefix_cache::PrefixCacheIndex`
(`src/runtime/prefix_cache/prefix_index.{h,cpp}`), `call_plan`
(`src/runtime/prefix_cache/call_plan.{h,cpp}`), and prompt block-key / media-prefix helpers
(`src/models/common/prefix/block_keys.{h,cpp}`). Both offloaded MoE families (`glm5_next` and
`qwen4_exp`) share one centralized model-neutral 3-tier implementation
(`src/models/common/prefix/tiered_cache.{h,cpp}`, `tiered_disk.cpp`, `disk_store.{h,cpp}`,
`state_image_adapter.h`, `program_helpers.h`): each family implements only its `StateImageAdapter`
and admission/tap hooks over the shared tree, matching, GDSF, and queue-hold rules of §5–§9.

### 17.1 Tiers: GPU idle-lane slots, RAM and Disk

1. **Tier 1 — VRAM (KV pool + idle-lane GPU snapshot slots).** 64-token KV pages reside in
   `DeviceKVPagePool` (evicted LRU, backed-first, only when a new allocation needs pages).
   Recurrent/mixer state snapshots mirror D2D (`~0.12 ms`) into free idle execution lanes at zero
   extra VRAM cost (finish endpoints adopt their own released lane at zero copy). `EngineCore`
   selects free lanes via `Program::hybrid_choose_lane`: a matching non-`Boundary` snapshot binds in
   place (zero copy); a matching shared `Boundary` (e.g. a system prompt) binds to an empty free
   lane and D2D-copies so the `Boundary` stays hot in VRAM for concurrent conversations; unrelated
   requests pick empty lanes first and evict a GPU-cached lane (`stale/superseded` → `exact_only` →
   lowest-priority non-`Boundary` → `Boundary`) only when no empty lane is free, leaving its Tier 2
   copy intact.
2. **Tier 2 — Unified off-GPU backing (RAM and/or SSD).** Pinned Host slabs (`--host-context-mib`)
   and the persistent Linux cuFile Disk store (`--prefix-cache-disk`, `--prefix-cache-disk-gib`)
   share `PrefixCacheIndex`'s GDSF eviction (`dead` → `backed LRU` → `superseded` → lowest GDSF
   when `H(victim) <= H(claim)`). Either RAM or SSD can be disabled independently (`--host-context-mib 0`
   writes through to Disk via VRAM staging); when both are enabled, RAM is the hot front cache and
   the background writer mirrors retained snapshots and path blocks (highest `H` first, paused
   requests first) to SSD.
3. **Every allocation carries a claim.** Captures, release write-backs, fetches, and Disk writes
   all claim their snapshot's `H`; nothing bypasses GDSF gating.
4. **Pins only for transfers in flight.** The writer advances one snapshot at a time with a cursor
   bounded by `kDiskWriteWindow` (64 MiB), never pinning whole paths in advance.
5. **Non-blocking worker.** The worker drains copy streams only, never waiting on the Disk backlog.
   Admissions needing Disk-only bytes defer while a fetch runs into Host fills (idle Engine waits
   up to 5 s). Shutdown and `clear()` drain Disk.
6. **Idle progress.** `TieredPrefixCache::poll` runs via `Program::background_poll` every worker
   step and every 2 ms while idle when transfers or Disk work are pending.
7. **Pause snapshots.** Where enabled (`qwen4_exp`), a pause publishes the lane's blocks and an
   Endpoint at its frontier, ranked first in queue holds and Disk writes, so resumption binds
   without replay.

Observability: `/metrics` exports `prefix_cache_*`; `--debug prefix-cache|disk|scheduler` traces
decisions.

### 17.2 Zero-token resume (prompt-end capture)

At the prefill→decode transition of a fresh span, offloaded MoE families capture a snapshot at
prompt frontier `n` carrying the pre-LM-head residual (`head_residual`). An exact repeat matches it
(`computed_prefill_tokens = 0`) and regenerates its first token directly from the stored residual.
On free-resume models (`qwen4_exp`), this snapshot is a `Boundary` usable by continuations as well.
On chunk-grid models (`glm5_next`), an off-grid prompt end (`n % chunk != 0`) cannot resume a
follow-up turn and is marked `exact_only` `Endpoint`: `match()` exposes it only on exact repeats
(or paused-request Replay), GDSF skips it as a continuation ancestor, it never supersedes the
chunk-grid tap the turn resumed from, and `supersede_passed` supersedes stale unhit `exact_only`
captures as the conversation advances. The capture is **value-gated**: skipped when within one tap
separation (64 tokens) of the path's deepest published frontier (counted in
`hybrid_prompt_end_gated` / `hybrid_prompt_end_failed`).

---

## 18. Family bindings

Each family implements its own physical binding over the shared contracts above; model-specific
rules and measurements live in the family's design doc:

| Family | Tiers & Host default | Snapshot & tap rules | Preemption & special rules | Authority |
|---|---|---|---|---|
| **Qwen3.5 (`qwen3_5`)** | Device + Host (`--host-context-mib auto` computes `lines * KV_bytes + 4 * C * snapshot_bytes` from loaded checkpoint geometry, clamped to half of spare Host RAM with fail-fast below one snapshot; `0` = Device-only); optional `--prefix-cache-file`; Device snapshot slots, tool-call holds (30 s), packed Host state (`fp32\|fp24\|bf16`) | Exact + flexible ladder taps + finish endpoints; shared `runtime/prefix_cache` index | Replay recovery (no pause snapshots) | §4–§15 above, [Qwen3.5 model](qwen3_5-model.md) |
| **Qwen3.8-Flash-Next (`qwen4_exp`)** | Centralized 3-tier (`common/prefix/tiered_cache`): VRAM KV + idle-lane GPU slots → Host (`--host-context-mib auto` computes `lines * KV_bytes + 4 * C * snapshot_bytes` from exact slab/snapshot sizes, no hardcoded GiB floor, clamped to half of spare Host RAM with fail-fast below one snapshot; `0` allowed with Disk) and/or Linux cuFile Disk (`--prefix-cache-disk`); no dedicated Device snapshot slots, file save, packed state, or tool-call holds | Shared `runtime/prefix_cache` index + `call_plan` (§17.1); branch taps (`>= 1024`), fresh one-call tail tap, prompt-end zero-token resume (§17.2), finish endpoints; captures do not supersede earlier taps of the same prompt | Pause snapshots (§17.1 rule 7); MTP cell rules MR1–MR9 | [Qwen3.8-Flash-Next §15](qwen3_8-flash-next-design.md#15-prefix-cache-preemption-and-scheduling) |
| **GLM-5.3-Flash (`glm5_next`)** | Centralized 3-tier (`common/prefix/tiered_cache`): VRAM KV + idle-lane GPU slots → Host (`--host-context-mib auto` computes `lines * KV_bytes + 4 * C * snapshot_bytes` from exact slab/snapshot sizes, no hardcoded GiB floor, clamped to half of spare Host RAM with fail-fast below one snapshot; `0` allowed with Disk) and/or Linux cuFile Disk (`--prefix-cache-disk`); no dedicated Device snapshot slots, file save, packed state, or tool-call holds | Shared `runtime/prefix_cache` index + `call_plan`; chunk-grid taps only (projection routes are width-keyed); no finish endpoints; off-grid prompt-end captures are `exact_only` (§17.2); mixed rounds refused when publishing | Incremental KV reservation with pause/Replay recovery (reuses snapshots up to paused frontier) | [GLM-5.3-Flash §12](glm5_3-flash-design.md#12-prefix-cache) |
