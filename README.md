# Forgekeeper GDDR Check

Standalone Windows tooling for NVIDIA GPU memory bandwidth measurement and silent corruption checks.
The C++ planner does not load CUDA or change hardware settings. The separately built CUDA benchmark
allocates and exercises GPU memory. Start with the planner; do not run a stress test alongside a
GPU-bound job. Install the CUDA Toolkit separately for the GPU benchmark. No vendor binaries are included.
### Start with the option that fits your setup

- **Planning only:** [build and run the CPU-only planner](#quick-start-planner-only). It does not load CUDA or touch GPU settings.
- **Testing a GPU:** the separate CUDA benchmark measures delivered bandwidth and checks for data corruption. It needs the CUDA Toolkit and time on an idle GPU.
- **What this is not:** an overclocking utility. The public build and planner can be tried without running a GPU stress test.

## Quick start: planner only

```powershell
cmake -S . -B build -DFORGEGPU_GDDR_BUILD_CUDA=OFF
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
.\build\Release\forgegpu_gddr_plan.exe --allocation-mib 256 --warmups 2 --repetitions 5
```

The example manifest has placeholders, not live device identifiers. Replace them locally.
Raw measurements and manifests can contain GPU identifiers and local paths; sanitize before sharing.

This is the **measurement and data-integrity half** of Forgekeeper's NVIDIA
memory-tuning work. It measures delivered bandwidth and proves that a clock
readback did not buy speed by silently corrupting memory.

It does not write clocks, voltage, power, fans, drivers, firmware, or profiles.
It must be run only after the separate control lane has a stock snapshot,
explicit target identity, candidate settings, and restore proof.

## Hard no-GPU planning surface

`forgegpu_gddr_plan.exe` is compiled from ordinary C++ only. Its CMake target
does not enable or link CUDA, NVML, NVAPI, or a vendor tuning library. This is
the deterministic metadata/dry-run surface to use while a display-reset or GPU
stability incident is open.

```powershell
forgegpu_gddr_plan.exe `
  --device-uuid GPU-EXACT-UUID `
  --pci-bus-id 0000:01:00.0 `
  --allocation-mib 512 `
  --warmups 3 `
  --repetitions 7 `
  --control-snapshot examples\candidate-control-snapshot.json `
  --control-snapshot-id candidate-001 `
  --output examples\candidate-plan.json
```

The CUDA executable also has `--dry-run`, and that branch occurs before every
CUDA API call. However, because that executable is linked to `cudart`, the
separate plan executable is the stronger route when **the process must not even
load a CUDA library**.

## Live acceptance command (do not run during the current display incident)

```powershell
forgegpu_gddr_bench.exe `
  --device-uuid GPU-EXACT-UUID `
  --pci-bus-id 0000:01:00.0 `
  --allocation-mib 512 `
  --max-allocation-mib 2048 `
  --vram-fraction-limit 0.70 `
  --warmups 3 `
  --repetitions 7 `
  --correctness-epochs 2 `
  --retention-ms 30000 `
  --control-snapshot examples\candidate-control-snapshot.json `
  --control-snapshot-id candidate-001 `
  --requested-memory-offset-khz 3000000 `
  --readback-memory-offset-khz 3000000 `
  --effective-gddr-gbps 34 `
  --output examples\candidate-result.json
```

A live run requires an exact UUID and/or PCI BDF. A mutable CUDA ordinal is
reported only as runtime metadata and is never sufficient selection authority.
If both stable selectors are supplied, they must resolve to the same one card.

## Measurements

`device_gddr` contains CUDA-event-timed, repeated on-device patterns:

- read;
- write;
- copy (one read plus one write);
- integer triad (two reads plus one write).

Each pattern reports explicit bytes read and written, individual elapsed-time
samples, decimal GB/s statistics, and efficiency relative to a clearly labeled
theoretical estimate. The estimate derives an effective per-pin rate as twice
the CUDA-reported peak memory clock. It is marked as an inference, not a board
controller readback. An exact controller readback belongs in the separately
hashed control snapshot.

`host_pcie` is a different JSON namespace. It measures pinned host-to-device
and device-to-host transfers and is never described as GDDR bandwidth.

The pointer-chain measurement uses a seed-derived, odd-stride permutation over
a power-of-two working set and reports nanoseconds per dependent access. It is
latency-sensitive evidence, not a throughput claim.

## Correctness and silent-corruption gate

The run fails with exit code `3` if any expected/actual value differs or if the
order-independent deterministic hashes disagree. Every case reports checked
bytes, error count, first failing element, actual hash, and expected hash.

The independently implemented test set includes:

- randomized counter-pattern fill, device copy, verify, and hash;
- address-as-data/address-decoder coverage;
- all 64 walking-one and walking-zero bit positions (`--quick-correctness`
  deliberately reduces this for engineering iteration and is not promotion
  evidence);
- moving inversions;
- a parallel-partitioned March C-minus sequence;
- checkerboard neighborhood/pattern-sensitive epochs;
- optional retention dwell followed by verification;
- arithmetic triad verification.

The March sequence is partitioned across CUDA workers and is therefore named
precisely; it is not claimed to be a single-thread, globally ordered DRAM-cell
March implementation. More epochs and working-set sizes can be run as separate
candidate receipts. A passing run is necessary evidence, not proof against all
possible long-duration or environmental faults.

## Allocation and sampling bounds

- default buffer: 512 MiB;
- three main device buffers;
- default declared cap: 2048 MiB per buffer;
- compiled and documented absolute parser cap: 8192 MiB per buffer;
- default aggregate device allocation may use at most 70% of free VRAM;
- caller-selectable limit may not exceed 90%;
- PCIe staging is capped at 256 MiB;
- latency working set is capped at 64 MiB;
- warmups: 0-20; repetitions: 3-100; correctness epochs: 1-20;
- retention dwell: 0-3,600,000 ms.

These bounds are visible and fail closed. There is no hidden claim that the
largest allowed value is optimal.

## Telemetry and correlation

When available, the live executable reads the already installed
`nvidia-smi.exe` before, between benchmark groups, and after the run. It records
UUID, BDF, subsystem ID, VBIOS, driver, temperatures, power, graphics/SM/memory/
video clocks, and volatile corrected/uncorrected ECC counters. Unsupported
fields remain visible as unavailable evidence; they are not rewritten to zero.

The JSON event window is suitable for the existing Forgekeeper Windows
Display/WHEA collector. This harness does not mutate hardware, so its restore
contract is explicitly `not_applicable_read_only_harness`. The surrounding
candidate-control experiment still requires its own restore proof.

## Build

```powershell
cmake -S . -B .\build `
  -G "Visual Studio 17 2022" -A x64 `
  -DFORGEGPU_GDDR_BUILD_CUDA=ON
cmake --build .\build --config Release
```

The explicit CUDA architecture list defaults to SM 89 and SM 120 for the
example Ada/Blackwell topology. It does not use `native`, so the
configure/build step does not need to probe a physical GPU.

## Multi-GPU calibration

`orchestrate.py` coordinates one exact-identity benchmark process per physical
card. Its default is plan-only and neither starts the CUDA binary nor calls
`nvidia-smi`. Live execution requires both `--execute` and
`--confirm-group` equal to the sorted, comma-joined UUID set in the manifest.

```powershell
py -3 .\orchestrate.py `
  --bench-exe .\build\Release\forgegpu_gddr_bench.exe `
  --device-manifest .\device-group.example.json `
  --group matched-pair `
  --mode concurrent `
  --output-dir .\results\matched-pair-candidate
```

Supported modes are:

- `isolated`: cards run sequentially for uncontended per-card baselines;
- `concurrent`: matched pair or all-card groups allocate on their exact UUID/BDF,
  publish ready markers, and start from one bounded release barrier.

The group receipt retains manifest placement, a live hash-bound
`nvidia-smi topo -m` snapshot, every per-device result, and separate aggregates
for `device_gddr` and `host_pcie`. It identifies cards below a configurable
fraction of the fastest peer for each same-class metric. PCIe transfer
stragglers are compared only to peer PCIe transfers; PCIe and GDDR numbers are
never averaged together. Compare the isolated group receipt with the concurrent
receipt to expose contention, topology/transfer bottlenecks, and heterogeneous
cards.

## Acceptance order

1. Display/reset incident is closed at stock.
2. Exact card UUID+BDF and baseline control snapshot are captured.
3. Stock harness run passes every correctness case.
4. One reversible tuning candidate is applied by the separate control lane.
5. Candidate harness run passes every correctness case and produces a material
   sustained-bandwidth gain, not just a displayed clock.
6. Temperature, power, clocks, ECC availability, Display/WHEA event window, and
   workload telemetry are reconciled.
7. Candidate is restored and readback/restore evidence is recorded.

## License and provenance

Source in this directory is first-party Forgekeeper code under the local MIT
license. See `PROVENANCE.md` for the clean-room boundary and external references.

## Modern public control snapshots

The owned `forgegpu control-snapshot` command captures checked public NVML
offsets for P0/P1/P2, driver and exact physical identity, power and fan controls.
Use its receipt for control provenance and `--expected` for drift rejection;
[measurement-control guidance](../../docs/MEASUREMENT_CONTROLS.md) describes the
limits. This adds no setter or implicit permission to start the CUDA harness.
