"""Build the opt-in SmolLM2 bridge and verify its local, path-free manifest."""

from hashlib import sha256
import json
import os
from pathlib import Path
import struct
import subprocess
from tempfile import TemporaryDirectory, gettempdir

from tools.qwen4.atomic import publish, write_report


# A build earns this pin by passing the full 109-case GPU comparison.
VERIFIED_DLL = '7a54dfabe0bff15c887557a15894dae63b297d4bb7b07cfa9384ae2ff17aa667'
_DENSE_DLL = 'fe3cf24d280d4e9b0690238ab8982989c95733879f1bd33993b4ce1ee6d59e01'
_REBUILD = "Incompatible SYCL library. Run build and prepare again in a new directory."
RUNTIMES = {
    "ur_win_proxy_loader.dll": "9c0786f102931c9440c19f14220cce30fd847703182edc83575973d2105156ba",
    "sycl9.dll": "e45704fae985fe0d0f90031a52cc55626c1e5475725de10c8d62d719d0f9c8e3",
    "ur_adapter_level_zero_v2.dll": "d1fc2978dfd6bb7144394587767cb89c72e65ac2023beeda3a9827167fca52c5",
    "ur_adapter_level_zero.dll": "08a221c8a4c33cc029549bb169e3ccc178c554bd16383e592513b527be60d83d",
}
COMPILER = "DPC++ compiler 7.2.1"
# Expand the source directory only in the compiler command. The manifest
# stays independent of the checkout path, as does the resulting library.
FLAGS = ("-fsycl", "-O3", "-Werror", "-std=c++17", "-ffp-contract=off", "-fno-fast-math",
         "-shared", "-ffile-prefix-map=<source>=.", "-Xlinker", "/Brepro")
KERNELS = Path(__file__).resolve().with_name("sycl_kernels")
ENTRY = "smol_sycl_stream49.cpp"
SOURCES = (
    ENTRY, "smol_sycl_batch46.cpp", "smol_sycl_prompt45.cpp", "smol_sycl_project43.cpp",
    "smol_sycl_weighted41.cpp", "smol_sycl_unified.cpp", "smol_sycl_block.cpp",
    "smol_project46.h", "smol_attention46.h", "smol_sycl_project43.h",
    "smol_sycl_layout.h", "smol_sycl_attention.h",
)


def _digest(path):
    digest = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def manifest_path(dll: Path) -> Path:
    return dll.with_name(dll.name + ".json")


def _inputs(runtime_dir):
    for name, digest in RUNTIMES.items():
        if _digest(runtime_dir / name) != digest:
            raise ValueError(f"Unexpected DPC++ runtime checksum for {name}")
    return dict(schema="smol-sycl-build-v2", compiler=COMPILER, flags=list(FLAGS),
                sources={name: _digest(KERNELS / name) for name in SOURCES},
                runtimes=dict(RUNTIMES))


def validate(dll: Path, runtime_dir: Path, *, unverified: bool = False) -> bool:
    """An explicit override only waives the 109-case pin, never manifest checks."""
    manifest = manifest_path(dll)
    if manifest.stat().st_size > 16384:
        raise ValueError("Invalid SYCL manifest size")
    record = json.loads(manifest.read_bytes())
    digest = _digest(dll)
    if digest == _DENSE_DLL or (isinstance(record, dict) and record.get("schema") == "smol-sycl-build-v1"):
        raise ValueError(_REBUILD)
    if record != dict(_inputs(runtime_dir), library={dll.name: digest}):
        raise ValueError("Invalid SYCL build manifest or changed library, runtime or sources. " + _REBUILD)
    if digest == VERIFIED_DLL:
        return True
    if unverified is not True:
        raise ValueError("This library has not passed the full GPU comparison. "
                         "Use --unverified-build only for a trusted local build.")
    return False


def _check_environment():
    env = os.environ
    if (os.name != "nt" or struct.calcsize("P") != 8
            or env.get("VisualStudioVersion") != "17.0"
            or env.get("VSCMD_ARG_TGT_ARCH") != "x64"
            or not all(env.get(k) for k in ("VCToolsInstallDir", "WindowsSdkDir",
                                             "WindowsSDKVersion", "INCLUDE", "LIB"))):
        raise ValueError("Use the x64 Native Tools Command Prompt for VS 2022 "
                         "with Windows SDK and 64-bit Python")
    vc = Path(env["VCToolsInstallDir"])
    sdk, version = Path(env["WindowsSdkDir"]), env["WindowsSDKVersion"]
    for path in (vc / "include/vector", vc / "bin/Hostx64/x64/link.exe",
                 sdk / "Include" / version / "um/Windows.h",
                 sdk / "Lib" / version / "um/x64/kernel32.lib"):
        if not path.is_file():
            raise ValueError(f"Incomplete VS 2022 x64 or Windows SDK installation ({path.name})")


def _compiler(runtime_dir):
    compiler = runtime_dir.resolve() / "clang++.exe"
    if not compiler.is_file():
        raise ValueError("Point --runtime-dir at the DPC++ 7.2.1 bin directory")
    banner = subprocess.run([compiler, "--version"], stdout=subprocess.PIPE, check=False)
    lines = banner.stdout.decode("utf-8", errors="replace").splitlines()
    if (banner.returncode or not lines or not lines[0].startswith(COMPILER + " ")
            or "Target: x86_64-pc-windows-msvc" not in lines):
        raise ValueError("Expected DPC++ 7.2.1 for x86_64-pc-windows-msvc")
    return compiler


def _workspace(parent):
    # llvm-foreach cannot reliably handle non-ASCII temporary or output names.
    # Prefer the output volume, then try the system temporary directory.
    for candidate in (parent, None):
        try:
            root = (candidate if candidate is not None else Path(gettempdir())).resolve()
            if str(root).isascii():
                return TemporaryDirectory(prefix="smol-", dir=root)
        except OSError:
            continue
    raise ValueError("DPC++ requires a writable ASCII directory. Set TMP and TEMP "
                     "to an existing ASCII directory or change the --dll directory.")


def build(dll: Path, runtime_dir: Path) -> dict:
    """Compile in a clean ASCII directory. Publish the manifest last."""
    if dll.suffix.lower() != ".dll" or dll.name.lower() in RUNTIMES:
        raise ValueError("Choose a new .dll filename for the SYCL bridge")
    manifest = manifest_path(dll)
    if os.path.lexists(dll) or os.path.lexists(manifest):
        raise FileExistsError("Library or manifest already exists. Run build and prepare again in a new directory.")
    _check_environment()
    compiler = _compiler(runtime_dir)
    inputs = _inputs(runtime_dir)
    dll.parent.mkdir(parents=True, exist_ok=True)
    with _workspace(dll.parent) as tmp:
        # The PE export table includes the DLL basename. Keep it constant
        # even when the caller chooses a different name for the final file.
        target = Path(tmp) / "smol.dll"
        # The linker can emit .lib/.exp siblings and DPC++ may use large temporaries.
        flags = [flag.replace("<source>", str(KERNELS)) for flag in FLAGS]
        command = [compiler, *flags, KERNELS / ENTRY, "-o", target]
        result = subprocess.run(command, cwd=tmp, env=dict(os.environ, TMP=tmp, TEMP=tmp))
        if result.returncode or not target.is_file() or not target.stat().st_size:
            raise ValueError("DPC++ failed to build the SmolLM2 library")
        if _inputs(runtime_dir) != inputs:
            raise ValueError("Sources or runtime changed during compilation")
        data = target.read_bytes()
        record = dict(inputs, library={dll.name: sha256(data).hexdigest()})
        publish(dll, data)
        write_report(manifest, record)
        return record
