# MiniCPM5-15B-A2.5B 3-Way Hybrid (Setup 3/3: AMD CPU + Vega 11 iGPU + NVIDIA Quadro P600)

[![Hugging Face Hub (Apache-2.0)](https://img.shields.io/badge/Hugging%20Face-MiniCPM5--Looped--15B--A2.5B%20(Apache--2.0)-FFD21E?logo=huggingface&logoColor=000)](https://huggingface.co/punalmanalan/MiniCPM5-Looped-15B-A2.5B)
[![Main Core Repo](https://img.shields.io/badge/Main%20Core%20Repo-MiniCPM5--Looped--512K-1D4ED8?logo=github)](https://github.com/punal100/MiniCPM5-Looped-512K)
[![License](https://img.shields.io/badge/License-Apache%202.0-green.svg)](LICENSE)

Portable Windows x64 (`Vulkan 1.4` multi-vendor GPU + `AVX2`) deployment running **OpenBMB `MiniCPM5-15B-A2.5B`** (15B total / 2.5B active Mixture-of-Experts, 34-effective-layer Looped Transformer + `16 MiB` FP16 shared-expert overlay) simultaneously across **three processors from two GPU vendors inside one `llama-server` process**:

1. **AMD Radeon Vega 11 iGPU (`Vulkan1`, `8.7 GiB` shared heap, primary device):** Layers 0–23—including **100% of the looped core (layers 12–17)**—plus the FP16 overlay and looped adapter.
2. **NVIDIA Quadro P600 dGPU (`Vulkan0`, `2 GB` GDDR5 at `64.1 GB/s`, secondary device):** **3 tail MoE layers (layers 24–26)** in **`966 MiB`** of dedicated GDDR5 VRAM (`50 °C`) with zero system-RAM contention.
3. **AMD Ryzen 5 PRO 3400GE CPU (`4C/8T AVX2`, 35W):** Final tail MoE layer (layer 27).

- **Setup 1 — CPU + Integrated GPU (Radeon Vega 11 Vulkan):** [punal100/MiniCPM5-Ryzen3400GE-Vega11](https://github.com/punal100/MiniCPM5-Ryzen3400GE-Vega11) (`42/42` local, `38/48` unseen, `9.6–10.6 tok/s`)
- **Setup 2 — CPU + Dedicated 2 GB GPU (Quadro P600 CUDA):** [punal100/MiniCPM5-QuadroP600-2GB](https://github.com/punal100/MiniCPM5-QuadroP600-2GB) (`41/42`, `37/48`, `70/100` in `727 MiB` VRAM)
- **Setup 3 — CPU + Integrated GPU + Dedicated GPU (this repo):** [punal100/MiniCPM5-Ryzen3400GE-Vega11-QuadroP600](https://github.com/punal100/MiniCPM5-Ryzen3400GE-Vega11-QuadroP600)
- **Engine Patches, Full Zero-Overlap Benchmarks & Training Code:** [punal100/MiniCPM5-Looped-512K](https://github.com/punal100/MiniCPM5-Looped-512K)
- **Pre-trained Looped Adapters & Overlays (~24 MB total):** [punalmanalan/MiniCPM5-Looped-15B-A2.5B](https://huggingface.co/punalmanalan/MiniCPM5-Looped-15B-A2.5B) *(100% Apache-2.0)*

---

## 1. Verified 3-Way Heterogeneous Benchmarks

Running our zero-base-mutation 4-bit Looped 34-Layer stack with `-dev Vulkan1,Vulkan0 -ts 100,0` (greedy `temperature=0.0`, `700`-token thinking cap):

| Benchmark | Score / Verification | Breakdown | Mean Prefill | Mean Decode (Peak) | Repetition Loops | Quadro P600 VRAM |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| **42-Task Local Suite** | **`38/42` (90.5%)** | `11/12` Math · `8/10` Code · **`12/12` Abstention** · `7/8` Anti-Rep | `17.7 tok/s` | **`9.35 tok/s`** (**`11.16`**) | **`0.0%`** | `966 / 2,048 MiB` (`50 °C`) |
| **48 Unseen Code & Math** | **`34/48` (70.8%)** | **`21/24` (`87.5%`) Python Assert** · `2/4` Stdio · `5/10` Math · `6/10` QA/Abstain (`0` timeouts) | — | — | — | `966 / 2,048 MiB` (`50 °C`) |
| **Arithmetic Probe (`17 × 23`)** | Exact `391` | L0–23 Vega 11 · L24–26 Quadro P600 · L27 CPU | `11.4 tok/s` | **`10.37 tok/s`** | `0.0%` | `966 / 2,048 MiB` (`50 °C`) |
| **Multi-Step CRT Math** | Exact `\boxed{808}` | L0–23 Vega 11 · L24–26 Quadro P600 · L27 CPU | `14.6 tok/s` | **`8.27 tok/s`** | `0.0%` | `966 / 2,048 MiB` (`50 °C`) |

---

## 2. Model Landscape & Cross-Architecture Context

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/model_landscape_comparison_dark.png">
    <source media="(prefers-color-scheme: light)" srcset="assets/model_landscape_comparison_light.png">
    <img src="assets/model_landscape_comparison_light.png" alt="Model Landscape: Base Capability Density and Weight Footprint" width="100%">
  </picture>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/fleet_cross_device_dark.png">
    <source media="(prefers-color-scheme: light)" srcset="assets/fleet_cross_device_light.png">
    <img src="assets/fleet_cross_device_light.png" alt="Cross-Architecture Edge Fleet Verification" width="100%">
  </picture>
</p>

| Model / Precision Tier | Params (Total / Active) | Weight Size *(4-Bit)* | Fits `16 GB` Multi-Vendor PC? | Verified Standing |
| :--- | :---: | :---: | :---: | :--- |
| **Ours: `MiniCPM5-15B` 4-Bit Looped 34L (`v1.1` / `v2`)** | **`15B` / `2.5B`** MoE | **`8.58 GiB`** | **Yes** (`9.35–11.16 tok/s`, `0%` loops) | Sweeps stock 4-bit **`11–0–1`** on 12 zero-overlap benchmarks (`2.90×` Olympiads, `-29 pp` SimpleQA hallucinations); wins `4/7` at `4K` cap. |
| `MiniCPM5-15B` Original BF16 / 8-Bit (`Q8_0`) | `15B` / `2.5B` MoE | `28.0 GiB` / `14.9 GiB` | No (BF16) / CPU-bound (`Q8_0`) | Official BF16 unconstrained: `97.3%` AIME '25, `95.8%` AIME '26, `82.1%` LCB v6, `64.4` 36-bench avg. |
| `Qwen3.5-9B` / `Gemma 4 12B` *(similar size)* | `9B–12B` Dense | `18–24 GiB` (`5.5–7.5 GiB`) | Yes (`4-bit`, heavier active FLOPs) | Official BF16 36-bench avg: `53.7` (`Qwen3.5-9B`), `51.9` (`Gemma 4 12B`). |
| `Gemma 4 26B-A4B` / `Qwen3.5–3.6 35B-A3B` | `26B–35B` / `3–3.8B` MoE | `48–70 GiB` (`15–20 GiB`) | Exceeds `16 GB` RAM + OS | Official BF16 36-bench avg: `55.1` (`Gemma 4 26B`), `58.7–59.9` (`Qwen3.5/3.6 35B`). |
| `Qwen4-35B-A3B` *(Dec 2026)* / `Qwen3.8-27B` / `Gemma 4 31B` | `27B–35B` *(+20B n-gram on Qwen4)* | `54–106 GiB` (`16–20 GiB`) | No (`24–32+ GB` RAM required) | Official BF16: `86.9` GPQA & `61.8` DeepSWE (`Qwen4-35B`); `90.3` LCB v6 (`Qwen3.8-27B`); `89.2` AIME '26 (`Gemma 4 31B`). |

*See the [main core repository](https://github.com/punal100/MiniCPM5-Looped-512K) for full 12-benchmark zero-overlap tables (`700`-token & `4K` budgets) and official model-card citations.*

---

## 3. Why Device Order Matters (`-dev Vulkan1,Vulkan0`)

1. **Primary GPU First Keeps the Looped Core Intact:** Listing Vega 11 (`Vulkan1`) first ensures `llama.cpp` places the looped adapter, 16-bit shared-expert overlay, and **all 6 looped layers (layers 12–17)** together on the `8.7 GiB` GPU—preventing cross-backend loop divergence.
2. **Dedicated GDDR5 Bandwidth on Tail Experts:** Routing layers 24–26 onto the Quadro P600 (`-ot "blk\.(24|25|26)\.ffn_.*_exps\.weight=Vulkan0"`) utilizes `966 MiB` of independent `64.1 GB/s` GDDR5 while leaving only layer 27 on CPU, reaching **`11.16 tok/s` peak** across AMD GPU + NVIDIA GPU + CPU simultaneously.
3. **Disable `mmap` on SATA SSD Hosts:** Adding `--no-mmap` avoids page-fault stalls during cross-device loading (`39 s` cold startup).

## Quick Launch (Portable Windows x64 — Zero System Installs)

```powershell
.\launch_3way_cpu_igpu_gpu.ps1 -Workspace "C:\llm_workspace" -ThinkBudget 700
```

---

## Licenses & Attribution

- **Repository, Commercial-Safe Adapters (minicpm5_loop_a2_c1_s0240.loopbin, spsa_v1.loopbin), & FP16 Overlay (ovl_set1_shexp20_27_bf16.f16ovl):** [Apache License 2.0](LICENSE) — available on the main hardware-agnostic hub [**punalmanalan/MiniCPM5-Looped-15B-A2.5B**](https://huggingface.co/punalmanalan/MiniCPM5-Looped-15B-A2.5B) and core repo [**punal100/MiniCPM5-Looped-512K**](https://github.com/punal100/MiniCPM5-Looped-512K).
- **Base Model:** [OpenBMB MiniCPM5-15B-A2.5B](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B) (Apache-2.0).
- **Legacy Stage 3 Research Preview (1.1, CC-BY-NC-4.0 — Non-Commercial Research Only):** Benchmarks citing 1.1 (minicpm5_loop_rc1_opsd_r16_s400.loopbin), jetson_stageb_v1, or 
lvr_v1 refer to non-commercial research-only checkpoints archived at [punalmanalan/MiniCPM5-15B-A2.5B-Jetson-Looped-Adapters](https://huggingface.co/punalmanalan/MiniCPM5-15B-A2.5B-Jetson-Looped-Adapters). For commercial deployments, use the 100% Apache-2.0 Stage 4 stack from [punalmanalan/MiniCPM5-Looped-15B-A2.5B](https://huggingface.co/punalmanalan/MiniCPM5-Looped-15B-A2.5B).
