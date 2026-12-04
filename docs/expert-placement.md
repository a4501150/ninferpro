# Expert placement and offload tiers

Offloaded MoE models — [GLM-5.3-Flash](glm5_3-flash.md) (12,096 routed experts) and
[Qwen3.8-Flash-Next](qwen3_8-flash-next.md) (24,576 routed experts) — share one three-tier offload
runtime (`src/models/offload/`). Every routed expert lives in exactly one of **VRAM**, **RAM**, or
**SSD** (the artifact file). Outputs are bit-identical in every placement; only speed and memory
change.

For internal policy, LFRU-Blend replacement, frame leases, and the CPU expert engine, see
[Offloaded MoE design](maintainer/moe-offload-design.md).

## Mechanism and policy

The engine provides mechanism; clients own policy. The engine places experts where a placement
spec says, moves only the experts whose tier changes, swaps hot experts into VRAM and cold ones
out within those counts, and reports or refuses what it cannot reach. It does not choose shares or
react to other programs' memory use.

Policies such as "leave 32 GB of VRAM and 24 GB of RAM free for a game" live in client code:
[`infernix-monitor`](../tools/monitor/README.md) computes shares from reserves, previews them with
`dry_run`, and applies them through the web UI's Gaming preset or
`infernix-monitor placement --gaming` / `--reserve-vram-gb` / `--full`.

## Startup placement forms

- **`--experts auto`.** Required unless `--expert-placement` or `--expert-ram-mib` is passed. The
  engine probes whether every routed expert fits in VRAM beside the fully mapped KV pool and fixed
  allocations. When it fits (for example, Qwen3.8-Flash-Next on a 96 GB card), every expert stays
  resident in VRAM with no eviction or lending and the RAM tier sits at its startup floor.
  Otherwise startup selects the maximal RAM tier (all remaining experts in pinned RAM, hot experts
  cached in VRAM).
- **`--experts SPEC`.** Shares adding up to 100 % or explicit counts, ranked by usage: tiers left
  out take the remainder (`ssd`) or 0 (`ram`); `vram` is required; `vram=all` (`100%`) requires
  full VRAM residency and fails startup if it does not fit; shares and counts cannot be mixed.

  ```text
  --experts vram=59%,ram=41%
  --experts vram=60%,ram=25%,ssd=15%
  --experts vram=14745,ram=6144
  --experts vram=all
  ```

  Experts are ranked from the saved session state (`--expert-state`), else a model's calibrated
  order, else spread across layers. The `vram` count is the frame ceiling; startup fails with the
  VRAM ledger if it does not fit.
- **`--expert-placement FILE`.** CSV assigning `(layer, expert)` pairs to tiers: `vram` rows are
  pinned (never eviction victims), `ram` rows fill the RAM tier, and `ssd` or unlisted experts read
  from the artifact on use. Overrides `--experts`. Export a live placement with
  `GET /admin/expert-placement?format=csv` (`layer,expert,tier[,uses]`, highest ranked first).

  ```text
  # infernix expert placement v1
  # tier is vram, ram or ssd; unlisted experts are ssd
  0,5,vram
  3,212,ram
  ```

- **`--expert-ram-mib N|auto` / `--expert-pin-mib N|auto`.** Byte-level control of the RAM tier
  and of how much of it is page-locked. Cannot be combined with `--experts` or
  `--expert-placement`.
- **`--expert-swap off`.** Freezes pool contents at the startup seed (misses still read and
  compute).
- **`--expert-state FILE|off`.** Saves per-expert usage counts to `<artifact>.expert-state` on
  shutdown and every 10 minutes between requests for warm starts; `off` starts cold and saves
  nothing (used by cold benchmarks).

## Runtime switching (`/admin/expert-placement`)

`POST /admin/expert-placement` switches tiers between decode rounds while requests keep running.
Only experts whose tier changes move, and freed VRAM and RAM return to the OS. Without
`--api-key`, mutating `POST` requests require a loopback client without cross-origin headers.

```bash
curl -s localhost:8000/admin/expert-placement
curl -s 'localhost:8000/admin/expert-placement?format=csv' > placement.csv
curl -s -X POST 'localhost:8000/admin/expert-placement?dry_run=1' -d '{"vram":"50%","ram":"50%"}'
curl -s -X POST localhost:8000/admin/expert-placement -d '{"vram":"50%","ram":"50%"}'
curl -s -X POST localhost:8000/admin/expert-placement -d '{"file":"/path/to/placement.csv"}'
```

The request body accepts `{"vram": N|"N%"|"all", "ram": ..., "ssd": ...}` or `{"file": PATH}`.
`dry_run=1` previews counts, predicted bytes, remaining free VRAM, and fit without moving data.
`GET` returns per-tier counts, bytes, KV bytes, free VRAM/RAM, backfill progress, swap counters,
and `last_switch`. A switch that cannot reach its target (for example, a grow while another process
holds VRAM) stops cleanly, reports the reason in `last_switch`, and keeps serving.

RAM is far faster than SSD for experts that leave VRAM (see each model's T3 placement table).

## RAM and SSD tiers

When a placement does not hold every expert in VRAM or RAM, the remainder stay in the artifact:

- Startup pins RAM slots for the RAM share and populates them before serving (minimum 1,024 slots
  plus control lists).
- On a miss, decode and verification serve RAM/SSD records through PCIe staging and the CPU expert
  engine in parallel; prefill streams missing records ahead of compute. Contiguous artifact records
  coalesce into single unbuffered 4 KiB-aligned reads.
- A read error fails only the active round's requests and clears the prefix cache while keeping the
  server alive. A silent CPU expert worker or SSD read agent (> 10 s heartbeat timeout) stops the
  server with that cause.
- **Second drive (`--expert-stripe FILE`).** Splits the tail of every expert record onto a second
  NVMe drive so SSD-tier reads issue heads and tails in parallel. Unused when all experts fit in
  VRAM + RAM.

  ```bash
  python -m tools.artifact.expert_stripe <artifact part 1> <second-drive>/<model>.stripe
  python -m tools.artifact.expert_stripe <artifact part 1> <second-drive>/<model>.stripe --verify
  infernix-serve <artifact part 1> --expert-stripe <second-drive>/<model>.stripe ...
  ```

- **Filesystem note.** Unbuffered 4 KiB-aligned reads can amplify on ZFS datasets with the default
  128 KiB `recordsize`; `recordsize=16K` or less avoids excess reads (Linux ext4/XFS and Windows
  NTFS are unaffected).

### Windows page-locking limit

On Windows, the GPU reads RAM experts only from page-locked memory capped by the adapter's shared
system memory. The RAM ledger queries that limit at startup, keeps 1 GiB below it, pins
non-expert buffers first (embedding, prefix Host tier, Program buffers), and places any excess
expert RAM in **unpinned records** kept resident via `VirtualLock`. Decode/verify serve unpinned
records in place on the CPU; prefill streams them through pinned bounce slots. `--expert-pin-mib N`
caps GPU page-locked expert RAM explicitly.

## VRAM and Host RAM budgets

At startup, before reading the full expert weights, the engine plans both budgets:

- **VRAM:** `min(free - fixed - headroom, budget - fixed - 64 MiB) - reserve`, where `fixed` is
  dense weights + KV pool + workspaces + staging, `reserve` is
  `max(256 MiB, 128 MiB + 4 MiB * min(graphs, 32))`, and `headroom` is `--vram-headroom-mib`
  (auto: 256 MiB headless, 512 MiB with a display and an elastic KV pool, 1,024 MiB with a display
  and a fixed/resident pool). Startup logs a one-line VRAM summary and prints the full ledger at
  `--log-level debug`. Fewer than 2,048 expert frames emits a warning.
  - On Linux, allocations are VRAM-or-fail (no silent WDDM spill). On Windows, startup verifies
    that every allocation reduced free VRAM by its size; `--vram-past-budget` optionally sizes into
    VRAM withheld by the Windows per-process budget.
  - A runtime VRAM monitor checks free memory once per second and logs pressure warnings below
    headroom without auto-shrinking the placement.
- **Host RAM:** planned against `--ram-headroom-mib` (default 2,048 MiB) covering expert banks,
  pinned embeddings, Program buffers, the prefix-cache Host tier (`--host-context-mib`), any
  pageable tables (such as Flash-Next's n-gram cache), load staging, and a 1 GiB pageable working
  set. An explicit `--expert-ram-mib` above what the ledger leaves fails startup rather than
  silently clamping.

## CPU expert offload tuning

During decode and verification, host-memory expert misses are split between GPU PCIe staging and
the CPU worker team (`src/models/offload/cpu_offload_policy.*`). Outputs are bit-exact regardless
of the split; SSD-only misses always go to CPU first up to `--cpu-expert-jobs`.

All three knobs are required and accept `auto` or manual overrides on the command line or in
`configs/*.toml`:

| Option / TOML key | Accepted values | `auto` resolution |
|---|---|---|
| `--cpu-expert-workers` (`cpu-expert-workers`) | `auto` or `0..256` (`0` disables CPU-served misses) | 14 (16 for Qwen3.8 GGUF), clamped to host hardware threads |
| `--cpu-expert-jobs` (`cpu-expert-jobs`) | `auto` or `0..512` (`0` disables CPU-served misses) | 16 per layer call |
| `--cpu-pcie-share` (`cpu-pcie-share`) | `auto`, `N` (`0..256`), `P%` (`0%..100%`), or `narrow,wide[@cols]` (e.g. `128,104@4` or `50%,40.6%@4`) | Link-tier (`>= 40 GB/s` vs `< 40 GB/s`) and format-aware defaults |

Because CPU workers and PCIe DMA read from the same host DDR5 bus, `auto` selects coarse link-tier
defaults (no runtime dynamic splitting or multi-second startup CPU probes). Keep the narrow share
at `128/256` (`50%`) or higher on partially resident placements where layers frequently see two
misses: only PCIe-copied misses land into VRAM landing frames for free, and shares below `128/256`
floor two-miss layers to zero PCIe copies. Startup logs the resolved worker count, job cap, and
PCIe share on one `CPU expert offload:` line.
