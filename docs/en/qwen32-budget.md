# Qwen2.5-32B-Instruct memory plan

[Polski](../qwen32-budget.md)

This tool accompanies [the guide to Qwen2.5 32B with IQ1_M weights, in Polish](../qwen2-iq32.md).

[The calculator](../../tools/qwen4/qwen32_budget.py) models one session of the specific `Qwen2.5-32B-Instruct.i1-IQ1_M.gguf` profile. It runs without a weights file, GPU driver or network access. From the repository root on Windows, run the following command.

~~~bat
python tools/qwen4/qwen32_budget.py --windows --context 256 --ubatch 16 --gpu-layers 32 48 56 64
~~~

`--windows` samples available physical RAM and remaining system commit at that instant. Omit it on other platforms. JSON output uses bytes. Add `--tensors` for the name, type, GGUF dimensions, expected offset, size and proposed owner of all 771 tensors.

The file is 7,932,161,440 B including 7,926,181,888 B of tensors. Each FP16 KV position takes 256 KiB. At 256 positions the total is 7,999,270,304 B before working buffers. Set `--context` to the actual allocated capacity, including any padding required by the backend.

* `--gpu-layers 56` places layers 8–63 and their KV on the GPU. Input embeddings always stay on the CPU. The default `--head gpu` places the Q5_K output and final norm on the GPU. Use `--head cpu` for CPU placement. Check the actual assignment in the backend log.
* Arc shares system RAM. Adding `cpu_bytes` and `gpu_bytes` gives `combined_bytes`. Count host runtime (`--host-extra`), transfer buffers (`--staging`) and driver and GPU workspace (`--gpu-extra`) peaks once each. Supply these independently for each placement, KV capacity and effective microbatch (`--ubatch`). The calculator does not guess the costs. Proposed thresholds require at least 10 GiB available before the trial and 1.5 GiB spare after allocation.
* `--commit-required` is the estimated peak additional commit charge. Assess this separately from physical memory, especially for mapped files. A value too small for the KV cache or the transfer buffers is an error. Manual `--ram-available` and `--commit-available` replace the Windows snapshot.
* Supply `--wddm-budget` and `--wddm-usage` from the same DXGI query for the target process, adapter and segment. Do not add segment budgets. Check device `--max-allocation` against `--largest-allocation` from the actual buffer plan. The calculator assumes unsplit tensors. The output alone needs 535,265,280 B, and the backend may group multiple matrices into one allocation.

`insufficient` flags exceeded limits. `unknown` indicates missing measurements. The `min_*` fields include only known costs. `fits_estimate` means the supplied assumptions fit the limits. This is a preliminary estimate. Independently check the model, allocation plan and current residency before launch. Exit code 0 indicates successful calculation of the report.
