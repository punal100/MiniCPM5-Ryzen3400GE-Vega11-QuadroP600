# MiniCPM5-Ryzen3400GE-Vega11-QuadroP600 — Setup 3/3 (CPU + iGPU + GPU): 3-Way Heterogeneous Looped MiniCPM5-15B-A2.5B

Portable Windows x64 (`Win64 Vulkan 1.4` multi-vendor GPU + `AVX2`) deployment and verified benchmarks running **OpenBMB `MiniCPM5-15B-A2.5B`** (34-layer Looped Transformer `L12..17`, `T=2`, Lossless Set 1 BF16→F16 Coda Overlay, `think_budget=700`) simultaneously across **three distinct compute engines inside a single `llama-server` process**:

1. **AMD Radeon Vega 11 iGPU (`Vulkan1`, Primary GPU — 8,920 MiB UMA heap, `fp16=1`):** Holds `blk.0..23` including **100% of Looped `blk.12..17`** (strictly obeying the Unified-Loop rule), the `+16 MiB` Set 1 F16 coda overlay, and the `421 KB` `.loopbin` adapter.
2. **NVIDIA Quadro P600 dGPU (`Vulkan0`, Secondary GPU — 2,048 MiB dedicated 64.1 GB/s GDDR5):** Holds **3 heavy tail MoE layers (`blk.24..26`)** in **`966 MiB`** of dedicated GDDR5 VRAM (`50 °C`) with zero DDR4 contention.
3. **AMD Ryzen 5 PRO 3400GE CPU (`4C/8T Zen+ AVX2`, 35W):** Holds the final tail MoE layer (`blk.27`).

> **AMD Ryzen 5 PRO 3400GE Multi-Setup Series:**
> - **Setup 1 — CPU + iGPU (Vega 11 Vulkan `VK24`):** [punal100/MiniCPM5-Ryzen3400GE-Vega11](https://github.com/punal100/MiniCPM5-Ryzen3400GE-Vega11) (`39/42 = 92.9%`, `9.09–10.00 tok/s`, `0.0%` cycles)
> - **Setup 2 — CPU + GPU (Quadro P600 2 GB `CUDA sm_61`):** [punal100/MiniCPM5-QuadroP600-2GB](https://github.com/punal100/MiniCPM5-QuadroP600-2GB) (`28L` non-looped `10.24–11.13 tok/s`, `727 MiB` VRAM)
> - **Setup 3 — CPU + iGPU + GPU (this repo — 3-Way Heterogeneous):** [punal100/MiniCPM5-Ryzen3400GE-Vega11-QuadroP600](https://github.com/punal100/MiniCPM5-Ryzen3400GE-Vega11-QuadroP600)
> - **Engine Patches & Jetson Reference:** [punal100/MiniCPM5-Jetson-Orin-Looped-512K](https://github.com/punal100/MiniCPM5-Jetson-Orin-Looped-512K)
> - **Pre-trained Binary Adapters & Overlays:** [punalmanalan/MiniCPM5-15B-A2.5B-Jetson-Looped-Adapters](https://huggingface.co/punalmanalan/MiniCPM5-15B-A2.5B-Jetson-Looped-Adapters)

---

## Verified 3-Way Heterogeneous Benchmark Results

Running our exact zero-mutation stack (`MiniCPM5-15B-A2.5B-Q4_K_M.gguf` + `jetson_stageb_v1.loopbin` + `ovl_set1_shexp20_27_bf16.f16ovl` + `LLAMA_MINICPM5_THINK_BUDGET=700`) via `-dev Vulkan1,Vulkan0 -ts 100,0`:

| Probe / Benchmark | Placement (`Vega 11` / `P600` / `CPU`) | Prefill (`pp`) | Decode (`tg`) | Quadro P600 VRAM & Temp | Verification |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **`arith_17x23`** (62 tok) | `blk.0..23` on `Vulkan1` · `blk.24..26` on `Vulkan0` · `blk.27` on `CPU` | `11.41 tok/s` | **`10.37 tok/s`** | `966 / 2,048 MiB` (`50 °C`) | ✅ Exact `391` |
| **`math_crt_808`** (626 tok multi-step CRT) | `blk.0..23` on `Vulkan1` · `blk.24..26` on `Vulkan0` · `blk.27` on `CPU` | `14.59 tok/s` | **`8.27 tok/s`** | `966 / 2,048 MiB` (`50 °C`) | ✅ Exact `\boxed{808}` |

Raw JSON artifact: [`benchmarks/amd_3way_cpu_vega11_quadrop600_bench.json`](./benchmarks/amd_3way_cpu_vega11_quadrop600_bench.json).

---

## Why Ordering `-dev Vulkan1,Vulkan0` Matters (Cross-Vendor Unified-Loop Rule)

1. **Primary Device Order Is Critical:** Putting **Vega 11 (`Vulkan1`) FIRST** (`-dev Vulkan1,Vulkan0 -ts 100,0`) guarantees `llama.cpp` places the `421 KB` `.loopbin` adapter, the `+16 MiB` Set 1 F16 overlay, and **all 6 looped layers (`blk.12..17`)** on the same 8.9 GiB GPU — preventing the cross-backend loop corruption seen when `blk.12..17` are split across a 2 GB card and CPU.
2. **Dedicated GDDR5 Offload Without Breaking the Loop:** Explicitly routing tail routed MoE experts (`blk.24..26`) onto the NVIDIA Quadro P600 (`Vulkan0`) via `-ot "blk\.(24|25|26)\.ffn_.*_exps\.weight=Vulkan0"` uses `966 MiB` of independent 64.1 GB/s GDDR5 while keeping `blk.27` on the Ryzen 3400GE CPU — pushing burst Looped decode up to **`10.37 tok/s`** across AMD + NVIDIA + CPU simultaneously.
3. **Use `--no-mmap` with `-ot`:** On a SATA SSD host, `--no-mmap` avoids slow page-fault stalls during cross-device tensor placement (`39 s` cold load).

---

## Quick Launch (Portable Windows x64 — Zero System Installs)

```powershell
.\launch_3way_cpu_igpu_gpu.ps1 -Workspace "C:\llm_workspace" -ThinkBudget 700
```

See [`launch_3way_cpu_igpu_gpu.ps1`](./launch_3way_cpu_igpu_gpu.ps1) for full flags.
