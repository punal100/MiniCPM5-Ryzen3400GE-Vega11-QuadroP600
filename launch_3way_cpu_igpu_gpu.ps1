param(
    [string]$Workspace = "C:\llm_workspace",
    [string]$PrimaryIgpu = "Vulkan1",
    [string]$SecondaryGpu = "Vulkan0",
    [int]$Threads = 8,
    [int]$ThinkBudget = 700,
    [int]$Port = 8080
)

$env:LLAMA_MINICPM5_LOOP_ADAPTER = Join-Path $Workspace "checkpoints\minicpm5_loop_12_18_t2_best.loopbin"
$env:LLAMA_WSP_F16_OVERLAY = Join-Path $Workspace "overlays\ovl_set1_shexp20_27_bf16.f16ovl"
$env:LLAMA_MINICPM5_LOOP_HARD_EE_COS = "0.0"
$env:LLAMA_MINICPM5_LOOP_HARD_EE_THINK_ONLY = "1"
if ($ThinkBudget -gt 0) {
    $env:LLAMA_MINICPM5_THINK_BUDGET = "$ThinkBudget"
} else {
    Remove-Item Env:LLAMA_MINICPM5_THINK_BUDGET -ErrorAction SilentlyContinue
}

# 3-WAY HETEROGENEOUS UNIFIED-LOOP PLACEMENT (CPU + AMD Vega 11 iGPU + NVIDIA Quadro P600 2 GB):
# - Primary GPU ($PrimaryIgpu = Vulkan1, AMD Vega 11 UMA, 8,920 MiB heap): holds blk.0..23 including 100% of Looped blk.12..17 + Set 1 BF16->F16 overlay + Loop adapter
# - Secondary GPU ($SecondaryGpu = Vulkan0, NVIDIA Quadro P600, 64.1 GB/s dedicated GDDR5): holds 3 heavy tail MoE layers blk.24..26 (~966 MiB VRAM, zero DDR4 contention)
# - CPU (AMD Ryzen 5 PRO 3400GE, 8 threads): holds final tail MoE layer blk.27
& (Join-Path $Workspace "bin-vulkan\llama-server.exe") `
    -m (Join-Path $Workspace "models\MiniCPM5-15B-A2.5B-Q4_K_M.gguf") `
    -a MiniCPM5-15B-A2.5B --host 127.0.0.1 --port $Port `
    -dev "$PrimaryIgpu,$SecondaryGpu" -ngl 99 -t $Threads `
    -b 256 -ub 128 -c 4096 -ctk q8_0 -ctv q8_0 -fa on -fit off -np 1 --no-mmap `
    -ts "100,0" `
    -ot "blk\.(24|25|26)\.ffn_.*_exps\.weight=$SecondaryGpu" `
    -ot "blk\.27\.ffn_.*_exps\.weight=CPU" `
    --cache-ram 0 --ctx-checkpoints 0 --min-p 0 --jinja
