# Provenance and Clean-Room Boundary

## First-party source

All C++/CUDA, CMake, JSON schema, tests, and documentation in this directory
were written for Forgekeeper GPU Foundry. No HYDRA VANTA binary, source,
decompiled output, assets, pattern code, scheduling logic, or diagnostic
pipeline was used.

The source is covered by the repository MIT license. NVIDIA CUDA and
`nvidia-smi.exe` are separately installed operator dependencies and are not
redistributed.

## HYDRA VANTA boundary

Yuri Bubliy's public announcement is requirements evidence that a useful VRAM
qualification system should detect silent corruption, track bit failures, use
multiple test classes, and correlate live telemetry. The same announcement
states that VANTA's pattern implementations, scheduling logic, and diagnostic
pipeline are proprietary. This harness intentionally does **not** reproduce or
claim to clone any of those elements:

- [Introducing HYDRA VANTA 1.0](https://www.patreon.com/1usmus/posts/introducing-1-0-153842881)

Names in the JSON describe standard public memory-test concepts or this
project's own CUDA implementation. `proprietary_vanta_code_or_schedule_used`
is permanently emitted as `false`.

## Published technique anchors

- NVIDIA's CUDA C++ Best Practices Guide defines effective bandwidth from
  `(bytes read + bytes written) / elapsed time`, distinguishes on-device memory
  bandwidth from slower host-device transfers, recommends CUDA events for GPU
  timing, and documents pinned-memory transfer behavior:
  [CUDA C++ Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/)
- NVIDIA's CUDA Runtime API defines stable device metadata available through
  `cudaDeviceProp` and the PCI bus-ID API:
  [CUDA Runtime device properties](https://docs.nvidia.com/cuda/cuda-runtime-api/structcudaDeviceProp.html)
- PassMark's public MemTest86 user guide documents moving-inversions and
  address/pattern testing as general memory-test methods:
  [MemTest86 UEFI User Guide, test algorithms](https://www.memtest86.com/downloads/MemTest86_User_Guide_UEFI.pdf)
- A. J. van de Goor, *Testing Semiconductor Memories: Theory and Practice*,
  Wiley, 1991, is the general published anchor for March-style memory tests.

No code was copied from those references. They informed metric definitions and
algorithm names only.

## Measurement claims

- Reported `device_gddr` numbers are requested/effective kernel traffic, not
  profiler-observed DRAM transaction counters.
- Reported `host_pcie` numbers are never treated as GDDR throughput.
- The theoretical bandwidth field is an explicitly labeled calculation from
  CUDA-reported clock and bus width, not proof of an applied memory clock.
- Controller offsets, XBAR/SYS/video clocks, and NVVDD/MSVDD values are external
  control-plane evidence correlated through a hash-bound snapshot.
- A passing finite test reduces uncertainty; it does not prove indefinite
  stability or validate firmware/driver modifications.
