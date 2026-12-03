# Offloaded MoE families: shared design

This document is the design authority for the offload tier that every offloaded MoE family
composes: the VRAM expert cache, the RAM and SSD tiers, expert placement, the CPU expert
engine, and the miss and fetch channels between the device and the host. It states the design
in the present tense and keeps only what is true of the code today. A family document —
[qwen3_8-flash-next-design.md](qwen3_8-flash-next-design.md) and
[glm5_3-flash-design.md](glm5_3-flash-design.md) — keeps that family's constants, kernels,
recipes and measurements, and cites this document as "MoE §N" for the shared machinery.

## Contents

1. [Scope and use](#1-scope-and-use)
2. [Principles](#2-principles)
3. [Expert banks](#3-expert-banks)
4. [Residency](#4-residency)
5. [CPU expert engine](#5-cpu-expert-engine)
6. [Decode on an offloaded MoE](#6-decode-on-an-offloaded-moe)
7. [Prefill on an offloaded MoE](#7-prefill-on-an-offloaded-moe)
8. [Performance method](#8-performance-method)
9. [Adding a family](#9-adding-a-family)
10. [Rejected and not built](#10-rejected-and-not-built)

---

## 1. Scope and use

One tier, owned by no family. What it is:

| Piece | Code |
|---|---|
| Bank geometry (`ExpertBankGeometry`: banks, experts per bank, top-k) | `src/models/offload/geometry.h` |
| VRAM frame pools, device tables, route log, landing, frame leases (`ExpertResidency`; `expert_cache::LfruPolicy`, `FramePool`, `CacheController`) | `src/models/offload/expert_residency.*`, `expert_cache.*` |
| Placement spec, placement file, runtime switch request (`ExpertPlacementSpec`) | `src/models/offload/expert_placement.*` |
| The `--experts` grammar and its tier counts (`ExpertsSpec`), checked for every model | `src/runtime/engine/experts_spec.*` |
| The `--cpu-pcie-share` grammar and CPU offload bounds (`CpuPcieShareSpec`), checked for every model | `src/runtime/engine/cpu_offload_spec.*` |
| Centralized CPU offload policy (`CpuOffloadConfig`, `CpuOffloadProfile`, `resolve_cpu_offload`) | `src/models/offload/cpu_offload_policy.*` |
| In-place expert records and the expert stripe (`ExpertStore`, `ExpertStripe`) | `src/models/offload/expert_store.*` |
| RAM level: decayed-LFU ranking, pinned slots, pins, landings (`HostTier`); the read agent, tickets, stream slots (`HostExpertTier`) | `src/models/offload/host_tier.*`, `host_expert_tier.*` |
| Saved cache state (a family may ship a calibrated order that seeds it, e.g. `src/models/qwen4_exp/calibrated_order.*`) | `src/models/offload/expert_state.*` |
| The orchestration a family composes (`ExpertPlacementRuntime`: the residency, the RAM tier and its fetch channel and stripe, the VRAM monitor, the warm start, the tier fills, the placement switches and their refill, the status and export; family hooks for diagnostics, the fallback seed order, the tier's consumers, the round-cost reset and the elastic KV interplay) | `src/models/offload/expert_placement_runtime.*` |
| The startup placement resolution (`resolve_startup_placement`: the `--experts` spec or `--expert-placement` file to the frame target and ceiling, pinned keys, tier order and tier cap, over the family's ranking and device-plan probe hooks) | `src/models/offload/expert_placement_startup.*` |
| The host RAM ledger and the VRAM sizing (`HostMemoryDemand`, `HostMemoryLedger`, `plan_host_memory`, `pin_room`, `size_expert_frames`, `frame_target`, `display_headroom`) | `src/models/offload/memory_plan.*` |
| The status's public conversions (the `GET` report, the switch's file form, the counts preview) | `src/models/offload/expert_placement_report.h` |
| Route trace for offline replay | `src/models/offload/route_trace.*` |
| Prefill expert streaming (`ExpertStream`: two-layer-ahead per-layer half-packed DMA ring, bounce staging, SSD stream reads, and gated per-layer copy mode) | `src/models/offload/expert_stream.*` |
| VRAM monitor | `src/models/offload/vram_monitor.*` |
| Routed-expert MoE op: routing, dispatch, narrow and wide GPU kernels, staging, CPU engine, miss and fetch channels | `include/infernix/ops/offloaded_sparse_moe.h`; `src/ops/offloaded_sparse_moe/` (`cuda/`, `cpu/`) |
| Canonical expert arithmetic shared by CPU and GPU | `src/ops/common/canonical_math.h` |
| Placement admin over the serving API | `src/serve/` (`GET`/`POST /admin/expert-placement`) |

What stays with a family: its mathematics, config, binding, recipes and stored formats, its
Program (which owns the tier's instances and calls them at its own round boundaries), its
memory-plan constants (the `graph_bound` of its CUDA graphs), its KV and prefix machinery, and
its measurements.

**Composition.** A family's Program constructs the tier's pieces directly — no base class, no
virtual model interface, no plugin discovery — hands each its `ExpertBankGeometry` and record
strides, and drives them at its own round boundaries (`before_round` before the round's
kernels, `after_round` on the downloaded route log, `tier_step` inside a layer walk). The
between-rounds and startup orchestration is shared: the family constructs the
`ExpertPlacementRuntime` from its options and hooks, which owns the residency, the RAM tier,
the VRAM monitor and the placement switches, and the family keeps the per-round residency
calls, its hooks (diagnostics, its fallback seed order, the tier's consumers, the round-cost
reset, the elastic KV interplay, its device-error codes) and the wiring of the tier's tables
into its own Forward. The public contract the MoE kernels consume is
`MoeExpertSource` ([op development](op-development.md)); the tier is an execution resource of
the op, like a stream or a workspace.

**Neighbouring authorities.** [Engine architecture](engine-architecture.md) owns ownership and
boundaries; [op development](op-development.md) owns op qualification and the
placement-invariance exception; [model quality](model-quality.md#6-verification-and-correctness-model)
§6 owns the centralized 4-tier verification model; [hybrid prefix cache](hybrid-prefix-cache-spec.md)
owns the prefix cache; [paged KV cache](paged-kv-cache.md) owns KV. This document links them
and does not copy them. [Tensor formats](tensor-formats.md) and [storage layouts](storage-layouts.md)
own the record formats' representations.

## 2. Principles

1. **Mechanism in the engine, policy in the client.** The engine places experts exactly where
   a placement says, moves only the experts whose tier changes, reports what it did, and
   refuses or reports a placement it cannot reach. It does not choose tier shares, react to
   other programs' memory use, or keep headroom heuristics for the placement. Policies such as
   "leave N GB of VRAM and M GB of RAM free" live in the client. Which expert sits in which
   tier inside the client's counts is mechanism and stays in the engine.
2. **Placement invariance.** Placement and tier never change decode bits: a routed expert's
   output is the same whether a VRAM frame, a staging slot, the CPU engine or a streamed copy
   computed it, so the tiers can move an expert at any boundary and a promotion landing
   mid-round changes no result. This placement invariance is a deliberate exception to the rule
   that a contract must not freeze bitwise equality
   ([op development §3](op-development.md#3-contract-headers)); without it the output would
   depend on cache history and CPU load. Every family runs one production route verified by Op
   FP64/exact oracles (T0), deterministic T1 replay, and T2 placement-switch smoke checks
   ([model quality §6](model-quality.md#6-verification-and-correctness-model)).
3. **Zero-cost sharing.** Sharing never costs runtime. The geometry is a plain struct of
   integers, the record format a compile-time kernel trait; there are no base classes, virtual
   model interfaces, plugin discovery or string-driven execution. Duplication between families
   is preferred over wrong sharing; only zero-cost primitives (core, ops, runtime contracts,
   this tier) are shared, and one family's fast path is never slowed to accommodate another
   ([AGENTS.md](../../AGENTS.md)).
4. **Measure at the claimed scope.** A speed claim holds for the placement it was measured
   under; the online cost fits are placement-scoped and reset on a placement switch. A
   measurement kept in this document decides a generic choice and names its hardware, date and
   family; family-tuned numbers stay in the family document.
5. **One authority per fact.** This document owns the shared machinery's design; the family
   documents own their constants, kernels and measurements, and cite it as "MoE §N". No fact
   is explained in both.

## 3. Expert banks

**Geometry as data.** `ExpertBankGeometry` carries three integers — `banks` (the routed
layers, one bank of expert records each), `experts_per_bank`, and `top_k` (the experts one
token selects per layer, the route log's width) — and every offload component is parameterized
by it. A family composes it from its own config. The record format's stride stays a constructor
argument (a bank's records carry it); families that need a frame-side entry or inner
dimensions extend their own composition, not the struct.

**Keys.** An expert's cache key is `layer * experts_per_bank + expert`, over every bank; the
policies, the tiers and the placement file all speak it.

**Record layouts.** One expert is one contiguous record, and every consumer reads it directly:
DMA into a VRAM frame, the narrow GPU kernels, the wide prefill route, and the CPU engine.
Only one copy of a bank fits in host RAM and runtime repacking is excluded, so the stored
record must serve every consumer — no tensor-core layout leaks into the record, no second
encoding for the host. Rows, blocks and scale tails follow the bank's stored format
([storage layouts](storage-layouts.md)); a bank's records sit a fixed stride apart, and
layers whose records share a stride share one frame pool (§4.2).

**Formats as kernel traits.** The record's stored format decides the kernel: `nvfp4_mul`
(W4A4 with stored input scales, or W4A16 without them), `fp8_e4m3fn_b128` (A16), the ggml
block formats, each with its exact decode in `src/ops/common/canonical_math.h` — one header
the CPU and the GPU compile, so both read the same words and the epilogue multiplier is
identical on both. A new stored format adds a trait and its kernels beside the existing ones
(`src/ops/offloaded_sparse_moe/`), not a new engine; a loader check keeps every layer's bank
one kind and its activation policy consistent with the presence of activation scales.

**Expert geometry.** The routed-expert Op's NVFP4 activation-16 and GGUF K-quant routes take the
bank's expert geometry — hidden size, intermediate size, and the SwiGLU clamp the family applies to
the gate and up limbs — as a compile-time parameter over a small registered set (Qwen3.8-Flash-Next's
2560×640 with no clamp, GLM-5.3-Flash's 4096×2048 with clamp 10); the remaining bank formats (W4A4
NVFP4, block FP8) keep their kernels at their own geometry. A per-call `Geometry` value is validated
against the registered set and selects the kernels — one branch per call, never per token — and every
route that reads an NVFP4 W4A16 or GGUF K-quant record (the narrow dp4a and tensor-core kernels, the
wide exact and fast prefill routes, the CPU engines, the miss service and the staging, landing and
fetch paths) computes the same exact bits at either geometry (and the qualified fast prefill routes
on wide calls). A bank whose geometry no instance covers is rejected at call time with the registered
sizes in the message.

**The artifact is the SSD tier's source.** `ExpertStore` describes every record as file
segments — one, or two for a record straddling part files — each 4 KiB-aligned in offset and
size so a tier read is one unbuffered operation; each layer's scale tail is read into Model
memory at load. An **expert stripe** file (`tools/` per family) puts the tail of every record
on another drive, so the SSD tier reads each record from two drives at once without a second
copy of the experts; the stripe carries the artifact's id and is checked against it.

## 4. Residency

### 4.1 Tiers

Every routed expert lives in exactly one of three tiers: a frame in a VRAM pool, a slot (or an
unpinned record) in host RAM, or the artifact on SSD, read in place. Residency is exclusive; a
VRAM resident keeps its RAM copy only as a shadow. The device sees residency through three
fixed tables plus the route log: the per-layer frame table (`frame or -1`; -1 means the
record is read from host memory), in tier mode beside it the per-layer table of host record
pointers (null: SSD-only), and the landing table (§4.4).

### 4.2 Frame pools and device tables

**Pools by record size.** The layers whose expert records share a stride share one pool, with
its own LFRU. An artifact with one record size has one pool; an import whose layers have
several record sizes has one pool per size. Frames are sized as **average frames** (the mean
stride rounded up), and `resize(n)` gives every layer `n / layers` frames, so the cache holds
as many experts as its bytes allow (replay on Flash-Next traces: static size classes within
0.14 points of a byte-exact LFRU; a byte-exact per-size pool is rejected).

**Backing.** Each pool's frames live in a CUDA VMM arena whose base never moves (64 MiB
chunks): `resize()` maps chunks at the top to grow, and shrinks after evicting the
lowest-score experts and relocating the survivors below the new top, so kernels and captured
graphs keep their addresses. Without VMM the frames are one allocation of the first size.

**Device tables.** The frame tables are uploaded at each boundary; a promoted expert appears
in its table only after its copy has completed. Beside the tables of a round: the landing
table (§4.4) and the route log (each round's routed ids, downloaded with the round).

**Ordering.** Rounds run on the compute stream and the Program synchronizes at the end of
each. At the boundary the policy's evictions are applied to the device tables on the compute
stream before the next round; the promotions' copies run on a copy stream that first waits for
that table update, so no kernel can read a frame while it is overwritten. Outputs are
placement-invariant (§2), so the round a promotion lands in does not change any result.

**Open: one frame-index fault.** On 2026-11-14 a T3 matrix (commit `e8fd9bf90`, booted at
`vram=100%`, then 65/15/20 and 50/50) died with Xid 31: a kernel read at the frame pool's base +
0x1000171F pitches (frame 5919, which existed at 50/50, with bit 28 set), at a prefix-cache resume
right after a RAM-tier settle released 80 shadow slots. No frame table, landing table or move
list produces such a value; 36 replays of the sequence, nine more matrices and the tier-placement
workspace test did not reproduce it. A recurrence's Xid address against the startup `device
address map` line names the frame index again.

### 4.3 Replacement and admission: LFRU-Blend

**Score.** Plain LFRU scores `f / (now − last + 1)`; `ExpertResidency` configures LFRU-Blend
(`recency_scale > 0`), scoring `f · (1 + recency_weight / ((now − last) / recency_scale + 1))`
(`kLfruHalvingPeriod = 16,384` global layer calls scaled by each pool's layer share,
`kLfruRecencyRounds = 32`, `kLfruRecencyWeight = 2.0`), with `f` a global per-key use count kept
for every routed key and never reset on eviction. The clock advances once per routed layer call.
Keeping frequency dominant across multi-layer ticks prevents a single recent miss from evicting a
warm resident from the prior round while staying strictly monotonic in age so the exact low-set
victim search still applies. Scores compare as IEEE binary64 and ties evict the lower key; `f`
halves every `halving_period` ticks (counts below `kCountFloor = 1/1024` become 0), so `f` weighs
recent use. Replay on Qwen3.8-Flash-Next traces (greedy decode of 14 mixed requests, 8,000 frames,
2026-10-10) measured halving 9-12 % better than never halving, and never-halved LFRU loses to plain
LRU by 4-5 % on a topic-changing trace.

**Victim search.** A budgeted round picks its victims through a low set (`LfruPolicy::build_low`):
the unpinned residents that can reach the 256th-lowest score or less within 64 ticks answer each
search exactly (a resident's score only falls until its next use, so one left out stays above the
bound until then; a use, credit, insert, halving or pin re-tests or empties the set), and a set that
cannot answer falls back to the full scan. The scan ordered every resident for each of ~75 victims
a round — upstream measured 992 µs a round on its 9,125-resident Dense8 struct fixture, against
155 µs with the set (2026-10-29). A step without an admission budget (the swap disabled) skips
ordering its misses.

**Evidence.** Replay of routing traces (`tools/expert_cache_replay/replay.py`; FreeToken
community traces of Qwen3.8-Flash-Next, 383 decode tokens each, batch 1, event-atomic — a
layer's experts must be resident together; recorded 2026-10-03), misses per token:

| Policy | 16.3% capacity | 32.6% | 48.8% |
|---|---:|---:|---:|
| LRU | 104.6 | 30.2 | 8.5 |
| **LFRU** | **88.4 (−15%)** | **25.0 (−17%)** | **6.6 (−22%)** |
| ARC | 81.1 | 27.9 | 7.2 |
| S3-FIFO | 94.2 | 26.6 | 7.2 |
| Belady MIN (offline optimum) | 46.0 | 11.8 | 3.2 |

Of ten policies replayed, LFRU is the only one better than LRU in every replay, method and
capacity (Zhang, arXiv 2608.07911, agrees on Qwen3-30B-A3B traces). Admission filtering alone
is worth ~0 at batch 1; the gain lies in choosing victims. Belady's gap is the headroom;
learned next-use predictors measured below LFRU in the same replay study and stay research
options. Hard per-layer quotas lost 3-34 % in replay; per-layer routing entropy is high but
static, while the order the cache exploits is temporal, which one global LFRU already tracks.
Replay stays offline (§10.1).

**Admission budget and margins.** Decode and verification rounds run a three-phase adaptive
admission path (`ExpertResidency::after_round`): landed misses settle into per-pool reserved
landing frames (`kLandingSlots = 16` per layer) first, gated against the lowest resident by the
copy cost (`1.0×` when the victim already has a RAM copy, `kLandingD2HMargin = 1.10` when
eviction needs a D2H demotion). Next, Phase A drains cold unpinned `count == 0` startup
placeholders into spare/shadow RAM slots so active misses land immediately. Phase B promotes
top-scoring non-landed misses (such as CPU-served decode misses) by explicit H2D when round
landings fall below `kDecodeAdaptiveH2DCap = 6`, gated by `kH2DShadowMargin = 1.05` (shadowed
victim) or `kH2DD2HMargin = 1.15` (D2H victim). Phase C maintains a steady-state landing
frontier (`steady_landing_target`, ~1 free frame per layer) once placeholders are drained,
bounded by free/shadow RAM headroom so no RAM-only expert spills to SSD. Non-decode served calls
use the caller's per-layer promotion budget (`per_layer_budget`). Prefill boundaries refill free
frames best-first from the non-resident frontier. In tier mode explicit H2D admissions require a
host copy — SSD-only experts reach VRAM through landing (§4.4) — and the RAM tier's eviction gate
can refuse a victim, which stops that layer's admissions for the round.

**Pins and seeds.** An explicit placement's VRAM set is pinned: pinned keys are never
eviction victims, so exactly the placed set stays resident. The cache starts from the saved
state of the previous run (`--expert-state`, identity-checked against the artifact; counts
capped so a stale expert yields to new uses), else from a shipped calibrated order for the
architecture's shape, else spread across the layers. A cold start from the calibrated order
measured, on Qwen3.8-Flash-Next (2026-10-16), the first request's decode +9 % on code, +15 % on a
math problem and +56 % with the SSD tier, against an empty cache. The seed fills a share of the frames,
leaving the rest free for the fill phase's landings. A static profile alone loses badly on a
differing workload, which is why the ranking is saved per session.

**Prompt credit.** At a prompt's end every routed key gains LFRU count proportional to the
prompt's uses; nothing is copied — the credit only ranks later admissions and evictions.

### 4.4 Landing and safe frame reuse

**`before_round`.** Publishes the promotion copies that completed (each batch of 64 loads
carries a completion event, so a large promotion publishes in steps). A load is published only
if the policy still wants it — same key, frame and load serial — closing the ABA case where a
key is evicted and re-admitted into the same frame while an older copy is still in flight. In
tier mode it finishes completed demotions (§4.6), closes the tier's round, admits its
landings, and uploads the host pointers that changed. For decode and verification rounds it
reserves landing frames per layer and uploads the landing table; the round's forked MoE calls
copy their first staged misses into them instead of staging slots, and the settle adopts them
as residents (a landed expert uses up its layer's promotion budget first).

**`after_round`.** The round's route log is downloaded with the round; the policies run over
it on the host. A verification round's rejected draft columns are flagged `live = 0`: they
neither count as uses nor start promotions. Promotions follow the tokens a round advances, so
a speculative round warms the cache per token as plain decode does.

**Safe frame reuse.** The frame pool tracks free, held (demoting), pending (retired),
unbacked and loaned frames. A retired frame returns when `round_done ≥ round_started_sample +
D`, `D` the rounds that can be in flight; the composing Program decides `D` (a synchronous
Program frees every retired frame at its boundary and runs with no slack frames). An admitted
expert that finds no free frame waits in a FIFO queue, stays CPU-served, and loads as soon as
a frame retires; if the policy evicts it first it leaves the queue.

**Failures.** Every MoE call has an error word. A failed record read answers an errno in the
status word; the Program checks the word after each round's synchronization and fails the
round's requests while keeping the engine serving (the prefix cache is cleared, since the
failed round may have published state it never computed).

### 4.5 Frame leases

A contiguous run of one pool's frames can serve another user of device memory and come back
later. `lend()` picks the run with the lowest summed LFRU score (free frames score 0), never
loaned frames, avoiding frames that in-flight promotions target while a run without them
exists; it evicts the run's experts (no write-back: every cached expert is clean), relocates
the survivors into free frames below the new top by device copies, uploads one table, and
makes the compute and writer streams wait for each in-flight promotion batch that targets the
run. Graphs address experts through the tables, so a lease invalidates none. `give_back()`
restores the capacity and refills the run best-first while the policy has room, so a prefill's
leases do not leave decode a cache short of what it evicted. Each pool always keeps a quarter
of its frames; a lease is one contiguous run, so an earlier lease in the middle of a pool
splits what remains. Under a resident placement (§4.8) `lend()` refuses.

**Shared vision weight streaming (`src/models/common/vision/`).** With `--vision-offload auto|on`
(default on for offloaded MoE families), the vision tower binds `HostPinned` and streams through
lent expert frames (or a temporary device allocation when `lend()` refuses under `vram=100%`).
`overlay_layout` groups weights into prelude, per-layer blocks, and merger; `VisionWeightStream`
double-buffers layer uploads one layer ahead of compute into two staging slots while rebasing
family parameters onto staging (`vision_window_weights`), releasing the staging and workspace
frames immediately after the pass while keeping only the token handoff until the prompt's final
prefill call. Each family owns its own processor, tower Op sequence, and qualification.

### 4.6 The RAM tier

The RAM tier (`HostExpertTier` with the `HostTier` controller) holds expert records in pinned
host slots, read in place from the artifact. An agent thread owns the unbuffered read queue
(§4.7) and spins from `begin_round` to `end_round`, so a request waits for no timer.

**Ranking: decayed LFU.** Score `Σ w · 2^−(t − t_use)/h`, kept per key as the time-invariant
`v = Σ w · 2^((t_use − base)/h)` — one multiply-add per use by the clock's growth, with a rebase
dividing every `v` by the same power of two once the clock is 256 half-lives past the base — so
ranking by `v` equals ranking by the current score; victims come from indexed min-heaps (each
eligible slot once; a resident's entry re-ranked lazily at the top, a shadow's at each use). The
log2 form (`v = log2 s + t/h`, two transcendentals a use, which upstream measured at ~100 µs of a
decode round's host time on its struct fixture, 2026-10-29) and lazy heaps that grew an entry a
use are gone. The clock advances by decode tokens, accepted verification
tokens and `min(columns, 16)` per prefill chunk; the half-life is a family constant. A demand
landing is admitted when it outranks the lowest resident; a prefetch landing at a margin
above the victim's score; a VRAM victim is demotion-worthy at a margin above the RAM victim.
Shadows leave most-used first, not in the residents' least-used order, and a use re-ranks the
shadow's heap entry (`HostTier::victim_value`): a shadow saves a demotion only when VRAM evicts
its expert, and VRAM evicts the least-used experts first, so dropping the least-used experts'
shadows left nearly every VRAM victim without a copy — upstream measured 24,318 → 2,057 demotions
a request on its Dense8 struct fixture (RTX 5090, 2026-10-29).

**Slots and lists.** Pinned slots are carved into a demand ring, prefetch slots, a demotion
list, bounce slots (with unpinned records) and the prefill stream's bounce. A slot is never a
victim and never rewritten while any pin is held (H2D, Queue, D2H, Use, Prefetch, Stream), and
every landing carries a serial so a stale one is discarded. A layer walk's span borrows
resident slots for stream reads of SSD-only records (§4.7) and returns them per span.

**Demotions.** A VRAM eviction whose key has a host copy keeps it (a shadow becomes
resident); one without is demoted when it outranks the RAM victim and the boundary's
allowance lasts: its frame is held and readable while a D2H stream copies it to a demotion
slot, and the next `before_round` publishes the slot and frees the frame. When the allowance
is spent, VRAM admissions wait instead of dropping the victim. Lending and resizing finish
pending demotions first and drop, not demote, their own victims.

### 4.7 The SSD tier and the expert stripe

The SSD tier is the artifact itself, read in place. An agent thread answers, while a tier
round is open: the CPU service's demands for SSD-only records (through `RecordProvider`:
demand, wait, done; one ticket per key per round), and the device's fetch requests
(`MoeFetchChannel`: request, response as records land in job order, a `consumed` word that
returns copied slots; one request outstanding per layer, the SSD-only experts no CPU job
takes moved to the end of the job list by a stable partition, so no bit changes). Reads are
unbuffered (`O_DIRECT` on POSIX, IOCP on Windows) through a read queue with one retry and
transient-error backoff, demand reads before prefetch. A fetch of at least 64 records queues
up to 32 read-aheads of the next layer's records without a host copy. Records whose bytes
follow each other in a file coalesce into one scatter read. A layer walk's span reads each
SSD-only expert once through lent stream slots. An agent that stops fails its pending and
later demands at once and the tier is treated as failed.

### 4.8 Placement forms and the runtime switch

**Startup forms**, resolved by the family's instance construction:

| Form | Effect |
|---|---|
| default (no flags) | Probe: the device plan with the KV pool fully mapped must hold every expert (plus a small margin). Where it fits, every expert is resident, nothing is lent or evicted, and the RAM tier stays at its floor. A smaller card falls back to the maximal RAM tier. |
| shares or counts (`vram=…,ram=…[,ssd=…]`) | Shares or counts over every routed key, ranked by the saved state, else the shipped order, else spread across the layers. Adaptive within the counts; the vram count is the frame ceiling. `vram=all`/`100%` is the resident placement and fails the start if it does not fit. |
| placement file | CSV of `layer,expert,tier` rows; `vram` rows are pinned exactly, the pool is sized to hold them, `ram` rows fill the tier, the rest is SSD. |
| byte-level RAM flags | Byte-level control of the RAM tier (pinned and pageable expert bytes); cannot be combined with the counts or the file. |

The client owns the tier shares; the engine does not choose them, does not react to other
programs' memory use, and keeps no headroom heuristics for the placement. Within the client's
counts, which expert sits in which tier is mechanism and stays in the engine: the per-round
LFRU-Blend policy swaps hot experts in and cold ones out, and `--expert-swap off` freezes the
pools' content at what the seeds placed (misses still read and compute). Explicit placements walk
the warm-start tier fill in windows so every VRAM frame fills even when VRAM frames exceed the
RAM tier's slot count.

**Runtime switch** (`POST /admin/expert-placement`): counts or a placement file;
`dry_run` previews the placement's own numbers without applying. The switch is validated
before anything moves (frame limit, every pool's pinned keys fit, the RAM target plus list
slots fit available host memory) and applied at the next maintenance boundary — an idle
engine is woken for it. A shrink sets up the RAM tier first so its demotions land in slots,
evicts each pool's lowest-score residents (pinned keys never), demotes what the tier has room
for and drops the rest, then releases the freed VMM chunks. A grow resizes and then walks the
usage-rank order into the new frames as a resident refill, batched per maintenance tick,
reading through the tier (a reader-sized tier is temporarily grown to stage the walk). A
switch that names no RAM tier while holding every key releases the tier. A switch that
rebuilds the pinned RAM tier at another size does not stop the engine; requests run while it
proceeds, and the status reports `switching` until it lands. When the new tier fits beside the
old one with `--ram-headroom-mib` left free, a worker thread pins it, the next boundary
rebuild-pins the records it keeps in the old tier (so the swaps cannot evict them), the worker
copies them, and the boundary after that waits for in-flight reads of the old tier, moves the
residency to the new one and frees the old tier on a reaper thread. Otherwise the boundary
swaps in a reader-sized tier (the lists SSD reads stage through, about 2 GiB), and the worker
frees the old tier before it pins the new one, which then lands empty for the tier fill; the
two large tiers never coexist. Tiers pin in chunks with a 1 ms pause after each
chunk's driver call: pinning and releasing hold the CUDA driver's lock, and 5.4 GB `cudaHostAlloc`
chunks held the engine thread's launches for 3-5 s. On Linux, `HostExpertTier` maps 2 GiB
anonymous 4 KiB-paged VMAs (`mmap` without `MADV_HUGEPAGE`, whose `defrag=madvise` compaction stalls
at 100+ GiB), prefaults each VMA in parallel across threads outside the driver lock, and
pins/releases each chunk via `cudaHostRegister` / `cudaHostUnregister` plus `munmap` (~49 ms
register and ~21 ms unregister driver-lock holds, while keeping GPU device syncs during
`cudaHostUnregister` to 59 chunks rather than 489 at 256 MiB); Windows keeps 256 MiB `cudaHostAlloc`
and `cudaFreeHost` chunks because WDDM `cudaHostRegister` can return a distinct device pointer and
`cudaHostAlloc` zeroes pages inside the driver lock. Available host memory on Linux is
MemAvailable less the whole CMA area (`/proc/zoneinfo`): page-locked memory cannot use CMA pages,
and reclaiming the cache that sits in them frees only more of them (two OOM kills hit with 17-18
GB of CMA reported free). The tier fill that follows a rebuild or shrink reads its records on the
tier's read agent in 512 MiB batches into lent slots, which join the tier at the boundary after
they land. `GET
/admin/expert-placement` reports the placement's counts, bytes, KV, free device and host
memory, the fill's progress, the swap counters and the last switch's outcome; `?format=csv`
streams the current placement as a loadable CSV whose row order reproduces the ranking (server-side
`?export=PATH` file writes are refused). Without `--api-key`, `POST /admin/expert-placement` is
restricted to loopback peers without cross-origin browser headers. The
boot warm start fills the frames from the saved state and the tier fill tops the RAM tier up
between requests.

### 4.9 Device memory sizing law

One sizing function, used at startup before the weights are read:

```text
frame_bytes = min(F − fixed − headroom, B − fixed − 64 MiB) − reserve
frames      = clamp(frame_bytes / average frame bytes, 0, max_frames)
```

with `F` the device-wide free VRAM, `B` the OS budget less this process's usage (no budget
source: `F`'s bound alone), `fixed` the dense weights plus every fixed Program allocation
(computed by the family's device plan, the single authority for constructor sizes), `headroom`
the display allowance, and `reserve` the allowance for CUDA graph executables instantiated
after sizing (a measured per-executable term; the formula is the family plan's). A negative
budget fails with the ledger and its largest contributors; a small frame count warns that
decode will be slow. A spill guard wraps every startup device
allocation: an allocation that does not lower device free by at least its size minus a slack
was silently placed in system memory and fails the start (Linux allocations are
VRAM-or-fail; there is no spill detection without a WDDM budget).

The pool is elastic through the VMM arena (VMM reads equal `cudaMalloc` reads); resizes run
on the engine thread at a boundary. At runtime the monitor thread wakes on the OS
budget-change event or once a second, keeps the latest snapshot, and does nothing else with
CUDA state: it hands the snapshot to the Program, which wakes an idle engine to return idle
KV pages to the expert frames and reports pressure below the headroom, naming the placement
lever. KV growth spends the sizing law's current allowance before it takes frames; the
placement names the pool's ceiling, which the target never exceeds. Never keep VRAM the
display needs: the sizing leaves headroom instead (a frame floor for the display is
rejected).

### 4.10 Host RAM ledger

A pure, unit-tested ledger plans every host allocation against one reserve (a family
constant), and each pin is re-checked against memory available at the moment it is made, so
other programs' growth since the snapshot is seen. Terms: the expert banks, other pinned
weights, program pinned and mapped buffers, the prefix-cache host tier, load staging,
pageable growth, lock overhead on every pinned byte, a full-mode margin. The experts take
what is left of physical memory and the commit limit, never more than full mode needs. The
ledger then splits the experts' RAM into pinned bytes inside the pin room (§4.11) and
pageable records beyond it. The tier refuses to start below its list slots plus a floor of
pinned slots, with the reason in the message. An explicit byte budget above what the ledger
leaves is an error, not a silent clamp.

### 4.11 Windows page-locking and unpinned records

Windows page-locks memory for the device only up to the adapter's shared system memory
(measured on an RTX 5090 host, 95.8 GiB RAM: shared 76.61 GiB, pins fail at 76.07 GiB with
5-6 GiB still free), so the RAM past `pin room = shared − usage − 1 GiB` holds a fixed set of
records in pageable memory kept resident (`ResidentHostBuffer`: hard minimum working set plus
`VirtualLock`/`mlock`), filled at startup after the slots and never replaced. They are never
admitted to a slot, are absent from the device's record table (the device treats them as
SSD-only), and are served in place to CPU jobs. Fetches and promotions copy them through
pinned bounce slots on copy threads: a pageable `cudaMemcpyBatchAsync` would hold the calling
thread at ~13 GB/s, while memcpy pageable-to-pinned runs at 20 GB/s on one thread, 36 on four,
41 on eight (i9-13900K), against ~50 GB/s on a Gen5 x16 link. Promotions of unpinned records
use the bounce slots in two halves — the CPU fills one while the link drains the other — and
the prefill stream has its own bounce beside them.

Linux has no such limit: without a WDDM shared-memory figure the pin room is unlimited, so the
ledger pins every RAM-tier expert and no unpinned records exist; only `--expert-pin-mib`
(a family option) caps the pinned share there.

## 5. CPU expert engine

### 5.1 Role and limits

The engine computes a call's non-resident routed experts on the CPU, in place from their
pinned host records, while the PCIe stage copies the rest into staging slots. It pays because
an expert with few columns is cheaper to compute than to move: a desktop CPU's DRAM reads
several records in the time an x8 link carries one (Qwen3.8-Flash-Next NVFP4 records, host
i9-13900K, DDR5-5800: one column ~52-55 µs per expert at 8 workers, ~50 GB/s, against ~115 µs
staged over a Gen5 x8 link). Only the narrow route (at most 8 columns per job) is
CPU-served — it is the placement-invariant route, and its sums are exact int64, so a CPU
output equals the GPU's bit for bit and greedy ids never depend on the split.

Limits fixed in code (`miss_request.h`): at most 512 jobs per layer call, at most 8 columns
per job, at most 4,096 columns per CPU-served call. The caps a family sets below them
(`max_jobs`, `max_columns`, `wide_jobs` for prefill assist) are family constants.

### 5.2 Kernels

Four ISA variants, chosen by CPUID at first use: scalar, AVX2, AVX-VNNI, AVX-512 VNNI. The IQ
grid entries are read by scalar loads, not vpgather (microcoded and slow on hybrid CPUs'
efficiency cores): the scalar loads measured 0.9 % faster end to end (RTX 5090 host, IQ3_S
artifact, MTP 4 + n-gram 7 at 4K: 202.0 against 200.2 tok/s, 2026-10-16). Each
kernel is a template on the column count: a record's codes are decoded once and reused for
all columns. In `w4a16_expert.cpp`'s AVX-512 path, `N >= 3` decodes each unit's scales and four
quad weight vectors once per block and streams columns sequentially (unrolled up to `N = 8`)
through three accumulators so live ZMMs stay within the 32-register file instead of spilling at
`N >= 5`. In `ggml_expert.cpp`, the AVX-512 K-quant paths (`Q4_K`, `Q3_K`, `Q2_K`) run 4-block
batched block loops with SIMD sub-scale permutation (`vpermw`) and fused `vpmuldq` min terms
(`Q4_K`, `Q2_K`), and every GGUF format prefetches ahead at batch granularity. Software prefetch
runs a configurable distance ahead along the unit/block stream (a host probe sweeps it; the default
is a starting point, the tuned value a family constant).
The CPU sources compile with `-ffp-contract=off -fno-fast-math`. The per-format decode paths
(W4A4 quads, W4A16 byte limbs, ggml block planes, FP8 tiles) live with the format trait in
`src/ops/offloaded_sparse_moe/cpu/`; the family document records them. Measured capacity of
the engine on Qwen3.8-Flash-Next NVFP4 records (i9-13900K AVX-VNNI, DDR5-5800, 2026-10-04):

| | Rate |
|---|---|
| Host DRAM | 82-85 GB/s |
| W4A4 expert, 1-4 columns, cold | ~30,000 experts/s (DRAM-bound) |
| 8 columns, cold | ~19,000-21,000 experts/s (compute-bound) |
| 8 columns, warm | ~150,000 expert-columns/s |
| PCIe 5.0 x8 link, for comparison | ~10,000 records/s |

### 5.3 Worker team and scheduling

The service thread is worker 0 and starts computing at once; the other workers spin on an
epoch word for a bounded iteration count, then park on `std::atomic::wait` (a futex). Worker
pinning is supported but a Program that starts the service unpinned gets unpinned workers.
Work is handed out by atomic counters, not static ownership: x quantization (8 block slices
per column; gate and up scales separately when distinct), a barrier, the gate/up
intermediate units with SwiGLU and the activation quantization of h, a barrier, then the down
row groups. A16 and ggml rounds deduplicate shared `job.x[c]` pointers per round through a
generation-stamped flat hash table, compute each unique column's exponent once in `run()`, slice
unique-x encoding across 8 parallel items (`encode_a16_blocks` / `ggml_encode_slices`), and add an
h-encoding phase. Every round's per-column phases hand out only the round's active columns
(`round_columns_`, published with the epoch, so neither NVFP4 nor GGUF rounds take contended
atomic increments on empty job slots). SwiGLU runs as canonical vector code (`swiglu_bf16_n`,
`swiglu_bf16_clamped_n`) across both NVFP4 and GGUF gate/up paths: 16-lane AVX-512
on AVX-512 hosts with 8-lane AVX2 fallback, executing the scalar functions' exact IEEE operations
(`exp_c`, `silu_c`, BF16 RNE) in the same order so every element equals `canon::swiglu_bf16` /
`canon::swiglu_bf16_clamped` bit for bit (exhaustively verified over all 65,536 BF16 values plus
tails; AVX-512 runs 1.80–1.92× faster than AVX2 on 9950X3D2: 640 elements 431 → 225 ns, 2,048
elements 1,379 → 719 ns).
Faster cores take more items. Sums are exact, so the item split changes no bit: the team test
checks 1-40 workers against the single-threaded reference.

### 5.4 The miss-service protocol

GPU↔host signalling uses mapped pinned memory and sequence words: the producer writes the
payload, executes `__threadfence_system()`, then stores a never-zero sequence; the consumer
polls the word and reads the payload after it matches. Host memory the host rewrites between
rounds is read with `.cv` loads so a stale L2 line is never used.

The device publishes a call's CPU plan as one `MissRequest`: jobs, experts, record pointers
(the tier's host table entries) and per-job columns, with the x columns compacted to those the
chosen jobs read (and skipped when zero CPU jobs are selected). The host team computes, writes
the mapped outputs, answers an errno in the
status word for a record it could not read, and publishes the answered sequence. Tiered jobs
(no host record) are demanded from the tier before the other jobs run and computed after
them. The device's wait lasts while the service's heartbeat word keeps changing — the service
thread beats on every poll, worker 0 after each completed item, so a multi-second tier read
stays alive while a hung worker stops the beat; after 10 s of silence the call writes
`kErrorHostSilent` (a wait without an error word or heartbeat traps after 2 s). The 10 s bound
leaves room for the OS to stall a live thread: under RAM pressure (Windows trimming and
compressing working sets) a 1 s wait failed FP8 requests on a healthy service (2026-10-16: 8 of
34 SSD-tier runs at ~2 GiB available). After 20 ms
without a request the service idles in short waits; `wake()` ends one when a round that may
hand it requests is enqueued. On Windows a wait's timeout and `sleep_for` both round up to the
15.6 ms timer tick; the high-resolution waitable timer measured 0.51 ms for a 50 µs request
(2026-10-09, Windows 11, i9-13900K), which is why the idle wait uses it. A stopped service fails every later call. The fetch channel
(§4.7) carries the same discipline for SSD-only experts, with one elected poller CTA per call.

### 5.5 Startup link probe

One fast (<50 ms) startup measurement makes every link-dependent choice follow the machine. The
link probe (`core/link_probe.h`) times best-of-3 copies of expert records into the staging slots
**while the SMs are busy**: quiet copies measured a fraction of the Gen5 rate in about one startup
in seven on a Gen5 x8 link (3.0 against 12.0 GB/s, and the Gen2/Gen4 rates, 0 of 60 with the SMs
busy), so the warm-up keeps the device busy while the link copies. The measured rate (`57.9 GB/s`
deterministically on PCIe 5.0 x16) feeds the centralized CPU offload policy (§5.6, selecting the
fast `>= 40 GB/s` vs narrow `< 40 GB/s` tier), rescales prefix-cache restore and walk-span costs,
and rescales Qwen3.8-Flash-Next's prefill CPU split width limit (`split_columns()`). A fixed rate
is injectable in tests (`ProgramOptions::link_bytes_per_second`).

The multi-reading startup CPU rate settle probe (`settle_cpu_rates`, 4–8 s of startup sleeps to
derive a dynamic decode `pcie_divisor`) has been removed (§10.2): both served families use
centralized coarse share profiles with optional manual TOML/CLI overrides.

### 5.6 Centralized CPU/PCIe decode miss policy

Every offloaded MoE family resolves its decode/verify CPU offload parameters once at startup
through one model-independent policy (`src/models/offload/cpu_offload_policy.*`), with zero
hot-path overhead:

- **Shared DDR5 speed-of-light model.** Both the CPU workers and PCIe staging read host-memory
  misses from the same DDR5 bus (`§8.1`). Total host DRAM read volume per layer is `M × record_bytes`
  regardless of the PCIe fraction `p`, setting the floor `M × record_bytes / BW_dram`. On Ryzen 9
  9950X3D2 under UCLK = MEMCLK (1:1), isolated cold-DRAM read peaks at 72–76 GB/s (up +32.6 % from
  51.8–54.3 GB/s under 1:2) while PCIe 5.0 x16 caps at 57.9 GB/s. Live concurrent probing on
  Qwen3.8-Flash-Next measured 42.7 GB/s CPU + ~33 GB/s PCIe DMA = ~75.7 GB/s (100 % of DDR5),
  giving a natural PCIe share around `38–47 %` (`96–120/256`). Inside that band, end-to-end speed
  sits on a flat ±1 % plateau because DDR5 bandwidth is already saturated; on narrower PCIe x8
  links (`< 40 GB/s`, ~27.5 GB/s), `p` must stay below `BW_pcie / BW_dram` (~37 %) so the link does
  not choke while DDR5 has headroom.
- **The narrow-call landing floor.** Only PCIe-copied misses land for free into reserved VRAM
  landing frames (§4.4). Because the device kernel computes `kept = (misses * share) >> 8`, any
  narrow share below `128/256` floors `M = 2` misses to zero PCIe copies and starves VRAM cache
  warm-up (measured on GLM-5.3-Flash NVFP4 `vram=39%,ram=61%`, 2026-12-03: dropping narrow share
  from `128/256` to `64/256` dropped `1x1` hit rate 65.5 → 54.3 % and throughput 42.8 → 30.8 tok/s,
  −28 %). Families with small per-layer miss counts therefore keep `128/256` on narrow calls and
  step down on wider calls (`wide_share_from`).
- **Auto defaults and manual TOML/CLI overrides.** Every family passes its `CpuOffloadProfile`
  (workers, per-layer job cap, fast/narrow-link shares in 256ths, wide column threshold):
  - **GLM-5.3-Flash** (its design §6.3): 14 workers, 16 jobs, `128/256` narrow, stepping at `T >= 4`
    to `120/256` (NVFP4) or `104/256` (GGUF) on fast links (`>= 40 GB/s`), and `64/256` on narrower
    links.
  - **Qwen3.8-Flash-Next** (its design §10): 14 workers (NVFP4/FP8) / 16 (GGUF), 16 jobs, `104/256`
    (NVFP4) or `104/256` narrow / `85/256` from `T >= 8` (GGUF) on fast links, and `85/256` narrow /
    `51/256` (NVFP4) or `64/256` (GGUF) from `T >= 8` on narrower links.
  - Users can override any of the three via CLI or `configs/*.toml` (`--cpu-expert-workers auto|N`,
    `--cpu-expert-jobs auto|N`, `--cpu-pcie-share auto|N|P%|narrow,wide[@cols]`; validated up front
    by `src/runtime/engine/cpu_offload_spec.*`). Setting workers or jobs to `0` disables CPU-served
    misses (all host misses stage over PCIe). SSD-only misses bypass `pcie_share` and always go to
    CPU first up to `cpu_expert_jobs` (§6.1).

### 5.7 The prefill CPU split

A streamed narrow prefill call (Qwen3.8-Flash-Next) gates its copies on each layer's routing: after
the dispatch the host reads the per-expert column counts, marks the narrow non-resident experts —
fewest columns first, as many as keep the CPU's predicted time under the link's time for the rest —
and the stream copies only the others, served with `pcie_share = 0`, `wide_share = 0`, and
`pcie_divisor = 0` and the chosen count as their cap. The marks change no output bit. The policy
plans at a **share** (`kSplitRateShare = 0.3`) of the concurrent-with-PCIe reference rates, not the
full isolated rates: the stream copies most experts ahead, so the GPU finishes its side far sooner
and full rates overload the CPU (traced: a 256-token chunk's layer 0 ran the CPU 13.1 ms against an
11.8 ms GPU wait). The split takes calls up to a width cap scaled inversely to the measured link
(the bytes the gating saves cost less on a faster link, while the idle link between a layer's
routing and its copies does not shrink); wider calls take the assist cap instead (calls from
`wide_from` columns take `wide_jobs` as their cap, still narrow-route jobs), and wider chunks
stream or stage on the GPU (§7). The share, the width cap and the assist caps are family constants.

## 6. Decode on an offloaded MoE

### 6.1 Miss service and arbitration

The device only looks up residency; the host owns policy. Hits never involve the host: the
residency plan is made on the device inside the round (no per-layer handshake), and the host
hears about a layer only when it has a CPU-served miss. A non-resident job's record is first
copied into a staging slot by the stage kernels beside the hit compute — on the fork stream
for decode and verification rounds, double-buffered on the overlap stream for prefill chunks —
or served by the CPU team through the mapped channel; the first misses in job order land in
the reserved landing frames instead (§4.4). Tier records live in host slots the host
rewrites, so the stage reads them with `.cv` loads. Records the prefill stream already
copied resolve like resident ones: never staged, never CPU-served.

The CPU plan chooses the host-served jobs of a call from the dispatch alone:

- SSD-only misses first — only the CPU can serve them without a fetch;
- then host-memory misses by width, the fewest-column ones first, in job order;
- up to the call's cap: the decode/verification job cap, or the prefill assist cap (§5.7);
- the host share is `misses − kept`, so the CPU and the PCIe stage share a
  call's misses (`kept` is the divisor rule's `misses / d`, or the share
  form's fixed share — §5.6).

The fetch channel serves the SSD-only experts no CPU job takes (§4.7), moving them to the
end of the job list by a stable partition, so no bit changes. While the device waits for the
host's answer, the wait kernel's extra CTAs warm the next layer's dense weights into L2 in
reading order — the family decides the spans. A call that cannot serve an expert writes the
error word and fails the round.

### 6.2 Column limits

The fork route (staging beside hit compute, capturable into a round's graph) needs calls of
at most 8 columns and at most 512 jobs, within the staging slots; the fused
route/dispatch/plan kernel needs at most 32 columns and 1,024 routed entries; a CPU-served
call at most 4,096 columns, a CPU job at most 8; one call lands at most 32 experts. The
dispatch unions the routed entries, so each distinct expert is fetched and computed once for
all its columns; CPU cost scales with distinct misses, not with columns. A family's batching
and draft widths must stay inside these limits (a family's wide experts take the wide route,
which no fork serves).

### 6.3 Verify columns and speculation

Verification columns cost misses twice over: more columns touch more distinct experts (a
round of B rows at W columns costs more than B plain rounds' experts), and rows drafted as if
alone become recurring uncredited misses unless the policy accounts them. The rules the tier
gives a family's speculation:

- **Promotions follow the tokens a round advances** (draft-implied prefetch): a speculative
  round warms the cache per token as plain decode does, and rejected draft columns are
  flagged `live = 0`, so they neither count as uses nor start promotions (§4.4).
- **The drafter never waits on the host**: misses are staged and CPU-served beside hit
  compute, and a speculative round that outruns the miss service slows every row, so draft
  length is chosen from acceptance and the measured round cost, not from a fixed schedule.
- **The online cost fits are placement-scoped.** A fit measured under one placement prices
  another wrongly (a plain round timed with half the experts on the SSD priced drafts at a
  twentieth of the all-VRAM round after a switch back, and six-row decode fell 444 → 351
  tok/s until the reset was added; Qwen3.8-Flash-Next, RTX PRO 6000, 2026-10-22), so the
  fits reset on every placement switch or tier refill.
- A prompt's prefill credits its experts (§4.3), so the first decode rounds after a prompt
  find the answer's experts ranked, not the prompt's alone.

## 7. Prefill on an offloaded MoE

### 7.1 Wide calls stream experts

A call of at least a few hundred columns routes nearly every expert of every layer
(P(unused) = (1 − top_k/experts)^T: 0.7 % at 256 columns, ~10⁻⁹ at 1,024), so a layer's
copies need not wait for its router. The prefill expert stream copies each layer's
non-resident experts, in ascending id, on its own copy stream two layers ahead of compute,
into half a ring of borrowed frames (§4.5), with a `landed` event the compute waits for and
a `consumed` event the next layer's copies wait for. Runs of consecutive experts coalesce
into one copy; all of a layer's copies are enqueued as one batch, so the host never waits on
a full copy queue. An expert without a host copy is streamed too when the tier lends stream
slots: its record is read from the artifact ahead of its copy, so a layer-walk span reads
each SSD-only expert once. A call whose layer has every non-resident expert in the ring and
every record in RAM stages nothing and runs as one pass over its jobs. An expert a decode
round evicted meanwhile is read in place from its host record — the same bytes. Chunks below
the streaming threshold keep decode's staging and the gated CPU split (§5.7).

### 7.2 Chunk sizing against the cache

The prefill chunk trades link bytes against kernel width; a family measures its optimum and
the wider-call routes it selects. The wide workspace is lent from the frame pools in order —
the stream lease's own part, a frame lease beside it, or, when nothing is lendable, a
temporary allocation with a warning (a resident placement lends nothing). A chunk whose wide
workspace the cache could never lend is halved repeatedly until it fits, with a warning; the
output is the same. Leases taken for a prefill return before decode: `give_back` refills
best-first while the policy has room (§4.5).

### 7.3 No promotions during prefill

Wide calls and layer-walk spans promote nothing; their routes still count toward the cache's
scores and seed the prompt credit (§4.3). Calls of at most the served width (the CPU-served
openers and tiny suffixes) promote at the decode rate. Promotions during a walk would churn
through the frames the lease does not hold and, after the prompt, fill the returned frames
with the prompt's experts while the answer's staged misses land there anyway: promoting
during prefill measured slower than none in every regime tried (Qwen3.8-Flash-Next, RTX
5090, 2026-10-06; the family document holds the numbers). What promotions remain (decode)
are enqueued through copy batches in groups of 64 records with a completion event each, so
the host never waits on a full copy queue (the group size and the event cadence are measured
per family).

## 8. Performance method

### 8.1 The bytes-per-token bound

Two ceilings bound the miss traffic of a partially resident round:

```text
host DRAM:  CPU-served + DMA'd bytes  ≤  BW_dram · t_round
PCIe:       DMA'd bytes              ≤  BW_pcie · t_round
```

The CPU and PCIe paths draw host DRAM in parallel and share its bandwidth (six workers beat
eight; keeping a third of the misses on PCIe beat giving them all to the CPU — both measured,
Qwen3.8-Flash-Next, i9-13900K host, 2026-10-04). The dense path, not the experts, sets the
decode ceiling: the dense bytes decide it, the dense kernels run at the bandwidth roofline,
and speculation amortizes the dense read over accepted tokens. The dense recipe is a family
decision.

### 8.2 Tier bandwidths

RAM is worth far more than SSD for experts that leave VRAM. Qwen3.8-Flash-Next on the RTX
PRO 6000 (2026-11-14, commit `11dbea95c`, one request, DFlash2, BF16 n-gram, FP8 KV): half the
experts in RAM decode at 264 tok/s, half on SSD at 70; the same boot's all-VRAM placement at 384. Whole
SSD-record reads of Qwen3.8-Flash-Next's 2,764,800 B records from the artifact
(`infernix_expert_read_probe --only reads`, unbuffered, machine idle):

| Drive (machine) | QD 1 | p50 at QD 1 | QD 8 |
|---|---:|---:|---:|
| Crucial T710, Gen5 (RTX PRO 6000, Linux, 2026-11-02) | 6.36 GB/s | 0.43 ms | 13.35 GB/s (4,830 records/s) |
| Samsung 990 PRO, Gen4 (RTX 5090 machine) | 4.68 GB/s | 0.55 ms | 6.71 GB/s (~2,100 records/s) |

The T710 saturates at `DirectReadQueue` defaults `demand_depth = 16, posix_workers = 8` (13.40 GB/s
on 2.64 MiB records, +26.8% over 4 workers / depth 8; 14.24 GB/s on 13.18 MiB records, +6.1%; Linux
RAM-tier mmap prefault scales to 16 threads at 29.51 GiB/s, +11.9% over 8 threads). A fetch of at
least 64 records queues read-aheads of the next layer. A switch round trip costs seconds and leaves
the engine whole.

### 8.3 How to measure and report

- One boot per binary; placements switched at runtime, so a matrix shares one warm cache.
- Concurrent requests from a thread pool; short polls instead of fixed sleeps; unique prompt
  prefixes so the prefix cache does not hide prefill.
- Every speed read from the server's `req#N done` log lines, not client timing
  (`bench_infernix.py`).
- Report the per-tier expert counts and the process VRAM (experts / KV / other) — and host
  RAM where the RAM tier is in play — with every speed table, from `GET
  /admin/expert-placement` and the process ledger.
- State the placement, hardware, date and family with every number. Placement-scoped claims
  only: a fully resident card's cost cannot be extrapolated from a partially resident
  machine, and cost fits reset on a switch (§6.3).

## 9. Adding a family

The checklist, in order:

1. **Copy the closest family** directory under `src/models/<family>/` and specialize it —
   its own mathematics, binding, Program, kernels and tuning. Duplicated code between
   families is acceptable; wrong sharing is not ([AGENTS.md](../../AGENTS.md)).
2. **Geometry**: compose `ExpertBankGeometry` from the config (banks, experts per bank,
   top-k); the record strides come from the artifact's banks.
3. **Recipe and format traits**: which stored formats the artifact's expert banks use; the
   kernel trait for each (an existing one, or a new trait with its exact decode beside the
   existing kernels); the exact-import rule for the publisher's quantized tensors.
4. **Binding**: loader checks — every layer's bank one kind, activation policy consistent
   with stored activation scales, strides as stored.
5. **Program composition of the tier**: construct the residency, the tiers, the CPU service,
   the fetch channel and the monitor; call them at the round boundaries; mark the resident
   placement; size frames and host RAM by the laws of §4.9-§4.10 with the family's constants.
6. **Family constants to measure** (each labeled with hardware and date): CPU worker count
   per bank format; the decode miss divisor's inputs (the startup probes measure them); the
   prefill split share and width cap; the prefill chunk; the assist caps; the LFRU halving
   period; the seed share; a warm start and a calibrated order (or none).
7. **Qualification**: op oracles for each format's arithmetic against the independent
   FP32/FP64 or exact oracle ([op development](op-development.md)); deterministic round hashes at
   the family's T1; real-artifact T2 smoke tests through the public Engine, including a placement
   switch and back with greedy ids unchanged across placements
   ([model quality §6](model-quality.md#6-verification-and-correctness-model)).
8. **Docs**: a family design document citing this document as "MoE §N" for the shared
   machinery and keeping the family's constants, kernels and measurements; a user guide
   (flags, placements, measured speeds) linked from `docs/README.md`.
9. **Tier extensions**: a family that needs the tier to grow names each addition, where it
   lands and why it costs the existing families nothing, and the addition moves into this
   document when it is built. GLM-5.3-Flash added compile-time expert geometry (§3), Q2_K/Q3_K
   GGUF expert banks, per-pool decode landing, and cold-placeholder pre-demotion (async D2H of
   unranked `count == 0` startup seeds into free/shadow RAM slots so decode misses land directly
   without extra H2D traffic or SSD spill). Multi-drive striping is not built (§10.4).

## 10. Rejected and not built

Each entry names the option and the reason or measurement that decided it.

### 10.1 Residency (§4)

- **Online host-shadow replays with parameter dueling** — not built. Policy replay runs offline
  against recorded route traces.
- **Packed u32 residency entry** (state, generation, frame bits) with a LOADING state and
  expected-landing-time gating — rejected. The built design is the I32 frame table with
  publish-after-copy and the landing table (§4.4).
- **Slack frames for an asynchronous agent** — rejected; 0 as built.
- **OS mapped-file expert tier** — rejected. It measured slower than the read queue with
  identical flags (Strata).
- **SSD expert cache, spill or swap file** — rejected. The artifact already holds the exact
  bytes, and writes only add drive wear.
- **Inclusive or independent tier residency** — rejected. It caused 2-2.5× more SSD reads in
  replay.
- **Long-half-life LFU or LFRU for the RAM ranking** — rejected. It gives the wrong order for a
  ranking that changes over time.
- **Fixed pool of stream-read slots** — rejected. Decode lost 8 %; per-span lending streams all
  of them.
- **Runtime VRAM shrink/regrow law inside the engine** — rejected. It contradicts the
  mechanism/policy split (§4.8).
- **Two-phase pool shrink in full-RAM mode** — rejected. The shrink completes at the boundary in
  1-3 ms.

### 10.2 CPU expert engine (§5)

- **Measured fractional miss share** `1/(1+C·t)` — rejected. The floor flipped between startups.
- **`round(1 + C·t)` divisor** — rejected. The switch lands inside the startup noise.
- **Divisor that follows the expert hit rate over eight-token windows** — rejected. It measured
  below the best fixed divisor at every length.
- **Cost-based or online-adaptive CPU/link split chosen per call or at runtime** — rejected in
  favor of centralized coarse link-tier/format share profiles with manual TOML/CLI overrides (§5.6).
  Once both sides saturate the shared DDR5 bus (`38–47 %` PCIe on x16), throughput sits on a flat
  ±1 % plateau, while dynamic share changes interact with VRAM landing-frame warm-up and add
  graph/runtime complexity for negligible gain.
- **Startup multi-reading CPU rate settle probe (`settle_cpu_rates`, `core/host_load`)** — removed
  (2026-12-03). Sleeping 4–8 s at every offloaded `qwen4_exp` boot added ~8 s to startup even
  though NVFP4 decode already used fixed shares; the fast (<50 ms) PCIe link probe plus centralized
  link-tier/format defaults and manual `--cpu-pcie-share` / `--cpu-expert-workers` /
  `--cpu-expert-jobs` overrides replace it cleanly.
- **Lowering `kDefaultPrefetchBytes` from 2,048 to 1,024** — rejected (2026-12-03, Ryzen 9 9950X3D2
  UCLK 1:1). Although 1,024 B gained 2.5–3.9 % in isolated cold-DRAM microbenchmarks, under real
  concurrent PCIe DMA contention on GLM-5.3-Flash GSQ-Q4 (`vram=59%,ram=41%`) it regressed `4x1`
  (178.5 → 173.8 tok/s, −2.6 %), `6x1` (245.9 → 240.7, −2.1 %), and `1x4` (158.4 → 155.3, −2.0 %).
- **Static worker ownership** — rejected. E-cores held P-cores back; dynamic counters measured
  41 against 52 µs per cold expert at 12+ workers, bits unchanged (i9-13900K).
- **AVX-VNNI-INT8 kernel variant** — not built.
- **CPU L2 warming of predicted misses** — rejected. The GPU warms its own L2 during the wait.
- **Full or fitted rates for the prefill split** — rejected. Full rates overload the CPU; a
  fitted line starved it (pp256 +13 %, 2026-10-10).
- **Prefill split width cap above the measured optimum** — rejected (pp2048 +2.4 %).

### 10.3 Decode (§6)

- **Lookahead prefetch of next-layer experts by the router** — rejected (GLM-5.3-Flash, Q8-dense
  artifact, `vram=44%,ram=56%`, RTX PRO 6000, 2026-11-24). The next layer's router on this layer's
  MoE input caught 46 % of the next layer's misses with its top 8, copying 2.9 records per caught
  miss (57 % at 3.9 with its top 12); the previous token's experts caught 8 %. A prototype copied
  the best-ranked non-resident predictions into slots on a side stream after the call's staging,
  read them in place at the next layer (same bits) and made that layer wait for the copies: the
  one-row round median went 21.3 → 25.5 / 32.1 / 43.3 ms at 1 / 2 / 4 records a layer (four rows
  38.8 → 40.6 / 47.7 / 62.1 ms), and the hit rate fell (75.6 → 63.1 % at 4), since a copied record
  never lands in a frame. A layer leaves the link idle for well under one 13.5 MiB record between
  its staging and the next layer's routing, so the copies are not hidden, and two of three move an
  expert no column uses.
- **Unconditional victim landing** — rejected. Letting every one-off miss evict a warm resident
  churned frames that still earned hits; replaced by cost-marginal landing gated by LFRU-Blend
  score margins (`1.0×` shadow / `1.10×` D2H, §4.3).
- **Per-layer cache quotas** — rejected. They lost 3-34 % in replay (§4.3).

### 10.4 Tier extensions (§9)

- **Expert records striped over more than two drives** (one read queue per drive) — not built.
  The production machine holds its models on one Gen5 NVMe drive, and `--expert-stripe` already
  covers a second drive ([GLM-5.3-Flash §17.2](glm5_3-flash-design.md#172-not-built)).
