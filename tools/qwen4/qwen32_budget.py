"""Plan one Qwen2.5-32B-Instruct i1-IQ1_M context on a shared-memory GPU.

All sizes are integer bytes. This is arithmetic on one fixed GGUF profile.
No model file, GPU runtime, allocation probe or network connection is used.
"""
import argparse
from collections import Counter
import ctypes as c
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
from math import prod
import sys


FILE = "Qwen2.5-32B-Instruct.i1-IQ1_M.gguf"
SHA256 = "f844733912ba8e3f70f5ad3e95e913f6e65c4803c66578a4adab487ec8e7e334"
GGUF = 7_932_161_440
PAYLOAD = 7_926_181_888
LAYERS, WIDTH, FFN, VOCAB = 64, 5120, 27648, 152064
KV_WIDTH = 8 * 128
# Proposed laptop policy. Both thresholds concern physical RAM, including Arc.
MIN_AVAILABLE, RESERVE = 10 << 30, 1536 << 20
# Elements and bytes per complete GGML block.
BLOCKS = {"F32": (1, 4), "IQ1_M": (256, 56), "IQ2_XXS": (256, 66),
          "Q2_K": (256, 84), "Q4_K": (256, 144), "Q5_K": (256, 176)}


@dataclass(frozen=True)
class Tensor:
    name: str
    kind: str
    shape: tuple[int, ...]  # GGUF order, contiguous dimension first
    layer: int | None = None

    @property
    def size(self):
        elements, width = BLOCKS[self.kind]
        if self.shape[0] % elements:
            raise ValueError(f"Incomplete block in {self.name}")
        return prod(self.shape) // elements * width


def tensors():
    """Expected physical GGUF order. Layers are numeric, roles are lexical."""
    yield Tensor("output.weight", "Q5_K", (WIDTH, VOCAB))
    yield Tensor("output_norm.weight", "F32", (WIDTH,))
    yield Tensor("token_embd.weight", "Q2_K", (WIDTH, VOCAB))
    for i in range(LAYERS):
        prefix = f"blk.{i}."
        yield Tensor(prefix + "attn_k.bias", "F32", (KV_WIDTH,), i)
        yield Tensor(prefix + "attn_k.weight", "IQ1_M", (WIDTH, KV_WIDTH), i)
        yield Tensor(prefix + "attn_norm.weight", "F32", (WIDTH,), i)
        yield Tensor(prefix + "attn_output.weight", "IQ2_XXS", (WIDTH, WIDTH), i)
        yield Tensor(prefix + "attn_q.bias", "F32", (WIDTH,), i)
        yield Tensor(prefix + "attn_q.weight", "IQ1_M", (WIDTH, WIDTH), i)
        yield Tensor(prefix + "attn_v.bias", "F32", (KV_WIDTH,), i)
        yield Tensor(prefix + "attn_v.weight", "Q4_K", (WIDTH, KV_WIDTH), i)
        yield Tensor(prefix + "ffn_down.weight", "Q2_K" if i < 8 else "IQ1_M", (FFN, WIDTH), i)
        yield Tensor(prefix + "ffn_gate.weight", "IQ1_M", (WIDTH, FFN), i)
        yield Tensor(prefix + "ffn_norm.weight", "F32", (WIDTH,), i)
        yield Tensor(prefix + "ffn_up.weight", "IQ1_M", (WIDTH, FFN), i)


@dataclass(frozen=True)
class Limits:
    ram_available: int | None = None
    commit_available: int | None = None
    commit_required: int | None = None
    host_extra: int | None = None
    staging: int | None = None
    gpu_extra: int | None = None
    wddm_budget: int | None = None
    wddm_usage: int | None = None
    max_allocation: int | None = None
    largest_allocation: int | None = None

    def __post_init__(self):
        for key, value in asdict(self).items():
            if value is not None and (type(value) is not int or value < 0):
                raise ValueError(f"{key} must be a nonnegative byte count")
        if self.commit_required == 0:
            raise ValueError("commit_required must cover the process and its runtime")


def _assess(combined, device, largest, limits, ubatch):
    """Evaluate independent bounds without treating missing costs as free."""
    required = ["ram_available", "host_extra", "staging", "commit_available", "commit_required"]
    if device:
        required += ["gpu_extra", "wddm_budget", "wddm_usage", "max_allocation",
                     "largest_allocation"]
    unknown = [key for key in required if getattr(limits, key) is None]
    if ubatch is None:
        unknown.append("ubatch")
    # Known lower bounds can rule out a placement even with incomplete data.
    gpu_extra = (limits.gpu_extra or 0) if device else 0
    gpu_min = device + gpu_extra
    host_extra = (limits.host_extra or 0) + (limits.staging or 0)
    ram_min = max(MIN_AVAILABLE, combined + gpu_extra + host_extra + RESERVE)
    failures = []
    if limits.ram_available is not None and limits.ram_available < ram_min:
        failures.append("physical_ram")
    if (limits.commit_available is not None and limits.commit_required is not None
            and limits.commit_available < limits.commit_required):
        failures.append("commit")
    if device:
        if limits.wddm_budget is not None and limits.wddm_budget < gpu_min + (limits.wddm_usage or 0):
            failures.append("wddm")
        # A backend may group many complete tensors in a single buffer.
        planned = limits.largest_allocation
        if planned is not None and (planned < largest or (limits.gpu_extra is not None and planned > gpu_min)):
            raise ValueError("largest_allocation inconsistent with unsplit tensors or GPU total")
        if limits.max_allocation is not None and limits.max_allocation < max(largest, planned or 0):
            failures.append("single_allocation")
    decision = "unknown" if unknown else "fits_estimate"
    return dict(decision="insufficient" if failures else decision,
                failures=failures, missing=unknown, min_ram_available=ram_min, min_gpu_budget_free=gpu_min)


def _check_commit(limits, kv):
    """The KV cache and upload buffers are private memory, so their larger peak bounds the commit."""
    least = max(kv, limits.staging or 0)
    if limits.commit_required is not None and limits.commit_required < least:
        raise ValueError(f"commit_required below {least} bytes cannot hold the KV cache and upload buffers")


def placement(gpu_layers, context=256, head="gpu", limits=Limits(), *, ubatch=None, details=False):
    """Assign the last N transformer layers and their FP16 KV to the GPU."""
    if type(gpu_layers) is not int or not 0 <= gpu_layers <= LAYERS:
        raise ValueError("Expected 0..64 GPU layers")
    if type(context) is not int or not 1 <= context <= 32768:
        raise ValueError("Expected 1..32768 allocated positions for this profile")
    if ubatch is not None and (type(ubatch) is not int or not 1 <= ubatch <= context):
        raise ValueError("Effective microbatch must fit the allocated context")
    if head not in ("cpu", "gpu"):
        raise ValueError("Expected cpu or gpu for the output and final norm")
    first = LAYERS - gpu_layers
    weights = {"cpu": 0, "gpu": 0}
    kv_per_layer = context * 2 * KV_WIDTH * 2  # K and V in FP16
    largest = 0
    records = []
    offset = GGUF - PAYLOAD  # All tensors of this profile are multiples of 32 bytes.
    for t in tensors():
        if t.layer is None:
            owner = "cpu" if t.name == "token_embd.weight" else head
        else:
            owner = "gpu" if t.layer >= first else "cpu"
        size = t.size
        weights[owner] += size
        if owner == "gpu":
            largest = max(largest, size)
        if details:
            records.append(dict(name=t.name, shape=t.shape, kind=t.kind,
                                offset=offset, bytes=size, owner=owner))
        offset += size
    if sum(weights.values()) != PAYLOAD:
        raise ValueError("Profile disagrees with GGUF payload size")
    # Keep index, metadata and padding on CPU. On UMA, device pages contribute
    # once to physical RAM. Commit is a separate charge, especially with mmap.
    cpu_kv, gpu_kv = first * kv_per_layer, gpu_layers * kv_per_layer
    _check_commit(limits, cpu_kv + gpu_kv)
    cpu = weights["cpu"] + GGUF - PAYLOAD + cpu_kv
    gpu = weights["gpu"] + gpu_kv
    result = dict(gpu_layers=gpu_layers, gpu_range=f"{first}..63" if gpu_layers else None,
                  cpu_range=f"0..{first - 1}" if first else None, ubatch=ubatch,
                  embedding="cpu", head_and_final_norm=head,
                  cpu_weights=weights["cpu"], gpu_weights=weights["gpu"],
                  kv_per_layer=kv_per_layer, cpu_kv=cpu_kv, gpu_kv=gpu_kv, largest_gpu_weight=largest,
                  cpu_bytes=cpu, gpu_bytes=gpu, combined_bytes=cpu + gpu,
                  **_assess(cpu + gpu, gpu, largest, limits, ubatch))
    if details:
        result["tensors"] = records
    return result


def windows_snapshot():
    """System-wide available physical memory and commit, without device queries."""
    if sys.platform != "win32":
        raise OSError("--windows requires Windows")

    class Performance(c.Structure):
        _fields_ = ([("cb", c.c_uint32)]
                    + [(name, c.c_size_t) for name in (
                        "CommitTotal", "CommitLimit", "CommitPeak", "PhysicalTotal", "PhysicalAvailable",
                        "SystemCache", "KernelTotal", "KernelPaged", "KernelNonpaged", "PageSize")]
                    + [("counts", c.c_uint32 * 3)])

    info = Performance(cb=c.sizeof(Performance))
    read = c.WinDLL("kernel32", use_last_error=True).K32GetPerformanceInfo
    read.argtypes = [c.POINTER(Performance), c.c_uint32]
    read.restype = c.c_int
    if not read(c.byref(info), info.cb):
        raise c.WinError(c.get_last_error())
    page = info.PageSize
    if not page or not info.PhysicalTotal or info.PhysicalAvailable > info.PhysicalTotal:
        raise OSError("Invalid system memory counters")
    return dict(utc=datetime.now(timezone.utc).isoformat(),
                ram_total=info.PhysicalTotal * page, ram_available=info.PhysicalAvailable * page,
                commit_limit=info.CommitLimit * page, commit_used=info.CommitTotal * page,
                commit_available=max(0, info.CommitLimit - info.CommitTotal) * page)


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("--windows", action="store_true", help="Read current host RAM and commit")
    cli.add_argument("--context", type=int, default=256, help="Allocated FP16 KV positions per layer")
    cli.add_argument("--ubatch", type=int, help="Effective microbatch for the supplied peak costs")
    cli.add_argument("--gpu-layers", nargs="+", type=int, default=[32, 48, 56, 64], help="GPU suffix lengths")
    cli.add_argument("--head", choices=("cpu", "gpu"), default="gpu", help="Place output and final norm")
    cli.add_argument("--tensors", action="store_true", help="Include every assumed tensor and its owner")
    for key, description in (
        ("ram-available", "Available physical RAM"),
        ("commit-available", "Remaining Windows commit"),
        ("commit-required", "Estimated peak additional commit charge"),
        ("host-extra", "Peak host runtime and scratch excluding upload buffers"),
        ("staging", "Peak host upload buffers, counted once"),
        ("gpu-extra", "Additional resident GPU bytes including driver and scratch"),
        ("wddm-budget", "DXGI Budget for the target adapter and segment"),
        ("wddm-usage", "DXGI CurrentUsage for that same process and segment"),
        ("max-allocation", "Device limit for one allocation"),
        ("largest-allocation", "Largest planned GPU allocation including grouped buffers"),
    ):
        cli.add_argument("--" + key, type=int, metavar="BYTES", help=description)
    args = cli.parse_args(argv)
    if args.windows and (args.ram_available is not None or args.commit_available is not None):
        cli.error("--windows cannot be combined with manual RAM or commit availability")
    try:
        snapshot = windows_snapshot() if args.windows else None
        if snapshot:
            args.ram_available = snapshot["ram_available"]
            args.commit_available = snapshot["commit_available"]
        limits = Limits(**{key: getattr(args, key) for key in asdict(Limits())})
        scenarios = [placement(n, args.context, args.head, limits, ubatch=args.ubatch, details=args.tensors)
                     for n in args.gpu_layers]
    except (ValueError, OSError) as exc:
        cli.error(str(exc))
    report = dict(scope="Static profile only. No local GGUF, placement or runtime verification.",
                  scratch="Supply extra peaks for this placement, context, microbatch and backend. "
                          "Unknown costs are excluded from lower bounds and block fits_estimate.",
                  file=FILE, expected_sha256=SHA256, gguf_bytes=GGUF, payload_bytes=PAYLOAD,
                  metadata_and_padding_bytes=GGUF - PAYLOAD,
                  tensor_counts=Counter(t.kind for t in tensors()),
                  fp16_kv_positions=args.context, fp16_kv_per_position=LAYERS * 2 * KV_WIDTH * 2,
                  physical_floor=MIN_AVAILABLE, physical_reserve=RESERVE,
                  windows=snapshot, inputs_bytes=asdict(limits), placements=scenarios)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
