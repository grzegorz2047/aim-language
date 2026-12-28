"""Opt-in local Qwen measurement, synthetic data only. No installation or external endpoints."""
import argparse
import ctypes
from hashlib import sha256
from http.client import HTTPConnection, HTTPException
import json
import os
from pathlib import Path
import platform
import random
import secrets
import socket
import subprocess
from threading import Timer
import time

HERE = Path(__file__).resolve().parent
NOTES = HERE/"notatki.tsv"
HOST = "127.0.0.1"
LIMIT = 350


def peak_kib(proc):
    if os.name == "nt":
        from ctypes import wintypes as w

        class Counters(ctypes.Structure):
            _fields_ = [("cb", w.DWORD), ("faults", w.DWORD)] + [
                ("n"+str(i), ctypes.c_size_t) for i in range(8)]
        c = Counters()
        c.cb = ctypes.sizeof(c)
        if ctypes.windll.psapi.GetProcessMemoryInfo(w.HANDLE(int(proc._handle)), ctypes.byref(c), c.cb):
            return c.n0 // 1024
    elif Path(f"/proc/{proc.pid}/status").exists():
        for line in Path(f"/proc/{proc.pid}/status").read_text().splitlines():
            if line.startswith("VmHWM:"):
                return int(line.split()[1])
    return None


def local(port, key, path, body=None, timeout=1):
    conn = HTTPConnection(HOST, port, timeout=timeout)
    try:
        headers = {"Authorization": "Bearer "+key, "Content-Type": "application/json"}
        conn.request("GET" if body is None else "POST", path,
                     None if body is None else json.dumps(body).encode(), headers)
        res = conn.getresponse()
        raw = res.read(65537)
        if len(raw) > 65536:
            raise ValueError("Odpowiedź przekracza 64 KiB.")
        return res.status, raw
    finally:
        conn.close()


def fingerprint(file):
    digest = sha256()
    with file.open("rb") as stream:
        while chunk := stream.read(1024**2):
            digest.update(chunk)
    return digest.hexdigest()


def bench(binary, model, prior=None):
    if not binary.is_file() or not model.is_file() or model.suffix.lower() != ".gguf":
        raise ValueError("Podaj zaufany lokalny program llama-server i plik GGUF.")
    script = """import {requestFor} from '../../site/lab13-core.mjs';
import {readFileSync} from 'node:fs';
console.log(JSON.stringify(readFileSync('notatki.tsv','utf8').trim().split(/\\r?\\n/).map(s=>
requestFor('llama',s.split('\\t')[1]).body)));"""
    raw = subprocess.check_output(["node", "--input-type=module", "-e", script], cwd=HERE, timeout=30)
    requests = json.loads(raw)
    if len(requests) != 100:
        raise ValueError("Oczekiwano 100 notatek.")
    report = dict(gguf_sha256=fingerprint(model), server_sha256=fingerprint(binary),
                  prompts_sha256=sha256(raw).hexdigest(), bytes=model.stat().st_size,
                  os=platform.system(), cpu=platform.processor(), limit_s=LIMIT, threads=1,
                  max_tokens=96, seed=13, trials=[])
    order = list(range(100))
    random.Random(14).shuffle(order)
    if prior:
        if (any(prior.get(key) != value for key, value in report.items() if key != "trials")
                or [row["id"] for row in prior["trials"]] != [i+1 for i in order[:len(prior["trials"])]]):
            raise ValueError("Inna wersja próby lub kolejność. Nie można wznowić.")
        report["trials"] = prior["trials"].copy()
        if len(report["trials"]) == len(order):
            raise ValueError("Pomiar jest już zakończony.")
    taken = len(report["trials"])
    with socket.socket() as sock:
        sock.bind((HOST, 0))
        port = sock.getsockname()[1]
    key = secrets.token_hex(24)
    env = {k:v for k,v in os.environ.items() if not k.startswith(("LLAMA_", "GGML_", "HF_"))}
    env.update(LLAMA_API_KEY=key, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    cmd = [str(binary.resolve()), "-m", str(model.resolve()), "-a", "qwen", "--host", HOST,
           "--port", str(port), "--offline", "--device", "none", "-ngl", "0", "-t", "1",
           "-tb", "1", "--threads-http", "1", "-np", "1", "-c", "2048", "--no-webui",
           "--no-kv-offload", "--no-op-offload", "--cache-ram", "0"]
    start = time.monotonic()
    stop = start + LIMIT
    proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                            env=env, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    watchdog = Timer(LIMIT, proc.kill)
    watchdog.start()
    try:
        while proc.poll() is None and time.monotonic() < start+45:
            try:
                if local(port, key, "/health")[0] == 200:
                    break
            except (OSError, HTTPException):
                pass
            time.sleep(.2)
        else:
            raise ValueError("Nie uruchomiono prywatnego serwera llama.cpp.")
        if local(port, "invalid", "/v1/models")[0] not in (401, 403):
            raise ValueError("Serwer nie wymaga klucza. Przerwano bez wysyłania notatek.")
        report["startup_ms"] = round((time.monotonic()-start)*1000, 1)
        for i in order[taken:]:
            t = time.monotonic()
            if stop-t < 1:
                break
            body = dict(requests[i], max_tokens=report["max_tokens"])
            try:
                status, raw = local(port, key, "/v1/chat/completions", body, stop-t)
                if status != 200:
                    raise ValueError("Błąd serwera "+str(status))
                answer = json.loads(raw)
                choice = answer["choices"][0]
                elapsed = round((time.monotonic()-t)*1000, 1)
                report["trials"].append(dict(id=i+1, ms=elapsed, content=choice["message"]["content"],
                                              tokens=answer["usage"]["completion_tokens"],
                                              finish=choice["finish_reason"]))
                report["peak_kib"] = peak_kib(proc)
            except (OSError, HTTPException):
                if time.monotonic() >= stop-1:
                    break
                raise
            if len(report["trials"]) % 10 == 0:
                print(len(report["trials"]), "po", round(time.monotonic()-start,1), "s", flush=True)
    finally:
        watchdog.cancel()
        if proc.poll() is None:
            proc.kill()
        proc.wait(timeout=5)
    report["elapsed_s"] = round(time.monotonic()-start, 2)
    report["runs"] = ([] if not prior else prior["runs"]) + [
        dict(startup_ms=report["startup_ms"], elapsed_s=report["elapsed_s"],
             completed=len(report["trials"])-taken, peak_kib=report.get("peak_kib"))]
    report["elapsed_s"] = round(sum(s["elapsed_s"] for s in report["runs"]), 2)
    report["peak_kib"] = max((s["peak_kib"] for s in report["runs"] if s["peak_kib"]), default=None)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--server", required=True, type=Path)
    p.add_argument("--model", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--resume", type=Path, help="wznów zakończony limitem pomiar")
    args = p.parse_args()
    if args.out.exists():
        p.error("Podaj nową nazwę pliku.")
    previous = json.loads(args.resume.read_text("utf8")) if args.resume else None
    if previous and "runs" not in previous:
        previous["runs"] = [dict(startup_ms=previous["startup_ms"], elapsed_s=previous["elapsed_s"],
                                 completed=len(previous["trials"]), peak_kib=previous.get("peak_kib"))]
    measurements = bench(args.server, args.model, previous)
    with args.out.open("x", encoding="utf-8", newline="\n") as out:
        json.dump(measurements, out, ensure_ascii=False, indent=2)
        out.write("\n")
    print("Zakończono", len(measurements["trials"]), "pomiarów.")
