# MiniCPM5-Ryzen3400GE-Vega11-QuadroP600 — Setup 3/3 (3-Way Hybrid): CPU + Integrated GPU + Dedicated GPU

Portable Windows x64 (`Vulkan 1.4` multi-vendor GPU + `AVX2`) deployment running **OpenBMB `MiniCPM5-15B-A2.5B`** (34-effective-layer Looped Transformer + 16 MB lossless 16-bit shared-expert overlay + 700-token reasoning budget) simultaneously across **three different processors inside a single `llama-server` process**:

1. **AMD Radeon Vega 11 Integrated GPU (`Vulkan1`, 8.7 GiB shared heap, primary device):** Holds layers 0–23—including **100% of the looped core (layers 12–17)**—plus the 16-bit overlay and looped adapter.
2. **NVIDIA Quadro P600 Dedicated GPU (`Vulkan0`, 2 GB GDDR5 at 64.1 GB/s, secondary device):** Holds **3 heavy tail MoE layers (layers 24–26)** in **`966 MiB`** of dedicated GDDR5 VRAM (`50 °C`) with zero system-RAM contention.
3. **AMD Ryzen 5 PRO 3400GE CPU (`4C/8T AVX2`, 35W):** Holds the final tail MoE layer (layer 27).

> **AMD Ryzen 5 PRO 3400GE Multi-Setup Series:**
> - **Setup 1 — CPU + Integrated GPU (Radeon Vega 11 Vulkan):** [punal100/MiniCPM5-Ryzen3400GE-Vega11](https://github.com/punal100/MiniCPM5-Ryzen3400GE-Vega11) (`40/42 = 95.2%`, `9.8–10.6 tok/s`)
> - **Setup 2 — CPU + Dedicated 2 GB GPU (Quadro P600 CUDA):** [punal100/MiniCPM5-QuadroP600-2GB](https://github.com/punal100/MiniCPM5-QuadroP600-2GB)
> - **Setup 3 — CPU + Integrated GPU + Dedicated GPU (this repo):** [punal100/MiniCPM5-Ryzen3400GE-Vega11-QuadroP600](https://github.com/punal100/MiniCPM5-Ryzen3400GE-Vega11-QuadroP600)
> - **Engine Patches & Jetson Reference Stack:** [punal100/MiniCPM5-Jetson-Orin-Looped-512K](https://github.com/punal100/MiniCPM5-Jetson-Orin-Looped-512K)
> - **Pre-trained Looped Adapters & Overlays:** [punalmanalan/MiniCPM5-15B-A2.5B-Jetson-Looped-Adapters](https://huggingface.co/punalmanalan/MiniCPM5-15B-A2.5B-Jetson-Looped-Adapters)

---

## Verified 3-Way Heterogeneous Benchmarks

Running our zero-base-mutation 4-bit Looped Transformer stack with `-dev Vulkan1,Vulkan0 -ts 100,0` (deterministic `temperature=0.0`, `max_tokens=1024`, 700-token reasoning budget):

| Benchmark | Score / Verification | Breakdown | Mean Prefill | Mean Decode (Peak) | Cycles | Quadro P600 VRAM |
|---|---|---|---:|---:|:---:|---|
| **Complete 42-Task Suite** | **`38/42` (90.5%)** | `11/12` Math · `8/10` Code · **`12/12` No-Hallucination** · `7/8` Anti-Repetition | `17.70 tok/s` | **`9.35 tok/s`** (**`11.16`**) | **`0.0%`** | `966 / 2,048 MiB` (`50 °C`) |
| **48 Unseen Validation Tasks** | **`34/48` (70.8%)** | **`21/24` (87.5%) Python Assert** · `2/4` Stdio · `5/10` Math · `6/10` QA/Abstain (`0` timeouts) | — | — | — | `966 / 2,048 MiB` (`50 °C`) |
| **Arithmetic Probe (`17 × 23`, 62 tok)** | Exact `391` | Layers 0–23 Vega 11 · Layers 24–26 Quadro P600 · Layer 27 CPU | `11.41 tok/s` | **`10.37 tok/s`** | `0.0%` | `966 / 2,048 MiB` (`50 °C`) |
| **Multi-Step CRT Math (626 tok)** | Exact `\boxed{808}` | Layers 0–23 Vega 11 · Layers 24–26 Quadro P600 · Layer 27 CPU | `14.59 tok/s` | **`8.27 tok/s`** | `0.0%` | `966 / 2,048 MiB` (`50 °C`) |

---

## Why Device Order Matters (`-dev Vulkan1,Vulkan0`)

1. **Primary GPU First Keeps the Looped Core Intact:** Listing Vega 11 (`Vulkan1`) first ensures `llama.cpp` places the looped adapter, 16-bit shared-expert overlay, and **all 6 looped layers (layers 12–17)** together on the 8.7 GiB GPU—avoiding cross-backend loop divergence.
2. **Free GDDR5 Bandwidth on Tail Experts:** Explicitly routing layers 24–26 onto the NVIDIA Quadro P600 (`-ot "blk\.(24|25|26)\.ffn_.*_exps\.weight=Vulkan0"`) utilizes `966 MiB` of independent 64.1 GB/s GDDR5 while keeping layer 27 on CPU, pushing burst Looped decode up to **`10.37 tok/s`** across AMD GPU + NVIDIA GPU + CPU simultaneously.
3. **Disable `mmap` on SATA SSD Hosts:** Adding `--no-mmap` avoids page-fault stalls during cross-device loading (`39 s` cold startup).

## Quick Launch (Portable Windows x64 — Zero System Installs)

```powershell
.\launch_3way_cpu_igpu_gpu.ps1 -Workspace "C:\llm_workspace" -ThinkBudget 700
```
