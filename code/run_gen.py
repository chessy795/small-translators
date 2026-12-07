"""Run the extension companion, its private child, and sequential warm HTTP trials."""
import argparse
import hashlib
import json
import os
import platform
import importlib.metadata
import re
import socket
import subprocess
import sys
import time
import urllib.request
import threading
import zipfile
from concurrent.futures import ThreadPoolExecutor
import winreg
from pathlib import Path

import psutil


ROOT = Path(__file__).resolve().parent
RUN = ROOT / "run_gen"
OUT = ROOT / "outputs"
SERVER = Path("companion/server.py")
F_MT = Path(r"models/")
# run name -> (companion key, gguf path)
SPEC = {  # run name -> (companion key in the snapshot, gguf path)
    "plamo-2b-b12987": ("plamo-2b", Path("models/plamo3-2b-gguf/plamo-3-translate-2b-Q4_K_M.gguf")),
    "hy-mt2-q4": ("hy-mt2", F_MT / "Hy-MT2-1.8B-Q4_K_M.gguf"),
    "hy-mt3-1.8b": ("hy-mt3", Path("models/hymt3/Hy-MT3-1.8B-Q4_K_M.gguf")),
    "translategemma-4b": ("translategemma-4b", Path("models/translategemma-4b/translategemma-4b-it-Q4_K_M.gguf")),
    "plamo-8b": ("plamo-8b", Path("models/plamo3-8b-gguf/plamo-3-translate-8b-Q4_K_M.gguf")),
    "hy-mt2-7b": ("hy-mt2-7b", Path("models/hymt2-7b/Hy-MT2-7B-Q4_K_M.gguf")),
    "lfm3-1.7b": ("lfm3-1.7b", Path("models/general/LFM3-1.7B-Q4_K_M.gguf")),
    "minicpm5-2b": ("minicpm5-2b", Path("models/general/MiniCPM5-2B-Q4_K_M.gguf")),
    "gemma4-e2b": ("gemma4-e2b", Path("models/general/gemma-4-E2B-it-Q4_K_M.gguf")),
    "gemma4-e4b": ("gemma4-e4b", Path("models/general/gemma-4-E4B-it-Q4_K_M.gguf")),
    "hy-mt3-7b": ("hy-mt3-7b", Path("models/hymt3/Hy-MT3-7B-Q4_K_M.gguf")),
    "minicpm5-15b": ("minicpm5-15b", Path("models/general/MiniCPM5-15B-A2.5B-Q4_K_M.gguf")),
    "qwen3.8-27b": ("qwen3.8-27b", Path("models/qwen3.8/Qwen3.8-27B-UD-Q3_K_XL.gguf")),
    "gemma4-31b": ("gemma4-31b", Path("models/general/gemma-4-31B-it-Q3_K_M.gguf")),
    "inkling2-mini": ("inkling2-mini", Path("models/general/Inkling-2-Mini-llama_cpp-Q3_K_M-14.5GB.gguf")),
    "gemma4-26b": ("gemma4-26b", Path("models/general/gemma-4-26B-A4B-it-UD-Q4_K_M.gguf")),
    "translategemma-12b": ("translategemma-12b", F_MT / "translategemma-12b/translategemma-12b-it.Q4_K_M.gguf"),
    "index-35b": ("index-35b", F_MT / "index-translate-35b/Index-Translate-35B-A3B-preview.i1-IQ3_S.gguf"),
    "hy-mt3-30b": ("hy-mt3-30b", Path("models/hymt3/Hy-MT3-30B-A3B-Q4_K_M.gguf")),
    "plamo-31b": ("plamo-31b", F_MT / "plamo3-31b/plamo-3-translate-31b.i1-IQ2_M.gguf"),
}
MODEL_CONC = {
    "hy-mt2-q4": 6, "hy-mt3-1.8b": 6, "translategemma-4b": 6, "plamo-8b": 6,
    "hy-mt2-7b": 6, "hy-mt3-7b": 6, "translategemma-12b": 6,
    "index-35b": 4, "hy-mt3-30b": 4, "plamo-31b": 4,
}
MODELS = {k: v[1] for k, v in SPEC.items()}
KEY = {k: v[0] for k, v in SPEC.items()}
PORT, LLAMA_PORT = 8811, 8812
PER_DIR = int(os.environ.get("PER_DIR", "200"))
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def env_for_run():
    tmp = RUN / "tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    paths = {"TEMP": tmp, "TMP": tmp, "TMPDIR": tmp, "HF_HOME": RUN / "hf",
             "TORCH_HOME": RUN / "torch", "MPLCONFIGDIR": RUN / "matplotlib",
             "XDG_CACHE_HOME": RUN / "cache", "LLAMA_CACHE": RUN / "llama-cache",
             "LOCALAPPDATA": RUN / "localappdata", "APPDATA": RUN / "appdata",
             "NUMBA_CACHE_DIR": RUN / "numba", "TORCHINDUCTOR_CACHE_DIR": RUN / "inductor"}
    for key, path in paths.items():
        path.mkdir(parents=True, exist_ok=True)
        env[key] = str(path)
    env.update(YT_STUDY_PORT=str(PORT), YT_STUDY_PLAMO_PORT=str(LLAMA_PORT),
               YT_STUDY_MT_PRELOAD="0", YT_STUDY_MT_DEVICE="gpu",
               LLAMA_ARG_ENDPOINT_METRICS="1", LLAMA_ARG_OFFLINE="1",
               LLAMA_ARG_LOG_FILE=str(RUN / "llama.log"),
               AMD_SHADER_DISK_CACHE="0", MESA_SHADER_CACHE_DISABLE="true",
               LLAMA_ARG_THREADS=os.environ.get("LLAMA_ARG_THREADS", "4"),
               HF_HUB_OFFLINE="1", YT_STUDY_MT_DIR_R=str(F_MT), YT_STUDY_HYMT2_GGUF=str(F_MT / "Hy-MT2-1.8B-Q4_K_M.gguf"), TRANSFORMERS_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1")
    return env


def request(port, route, payload=None, timeout=240):
    data = None if payload is None else json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(f"http://127.0.0.1:{port}/{route}", data=data,
                                 headers={"Content-Type": "application/json"})
    with OPENER.open(req, timeout=timeout) as resp:
        body = resp.read().decode("utf-8")
    return body if route == "metrics" else json.loads(body)


def used(port):
    with socket.socket() as s:
        s.settimeout(0.25)
        return s.connect_ex(("127.0.0.1", port)) == 0


def append(path, data):
    with path.open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(data, ensure_ascii=False) + "\n")


def rows(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def translate(model, row):
    payload = dict(model=KEY.get(model, model), target_lang=row["target_lang"], text=row["source"])
    t = time.perf_counter()
    reply = request(PORT, "translate_text", payload, timeout=600)
    seconds = time.perf_counter() - t
    if reply.get("ok") is not True or "translation" not in reply or reply.get("model") != KEY.get(model, model):
        raise RuntimeError(f"Unexpected route/result for {row.get('id')}: {reply!r}")
    return reply, seconds


def counters():
    metrics = request(LLAMA_PORT, "metrics")
    return {name: float(val) for name, val in re.findall(r"^(llamacpp:[\w]+)\s+([\d.eE+-]+)$", metrics, re.M)}


def fingerprint(server):
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [server, *(server.parent / f for f in ("model_manager.py", "companion_v090.py", "media_catalogue.py", "media_discovery.py", "pdf_tools.py"))]}


def record_hardware():
    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
        cpu_name=winreg.QueryValueEx(key,"ProcessorNameString")[0].strip()
    details = dict(companion=request(PORT, "hardware"), platform=platform.platform(),
                   processor=cpu_name, logical_cpus=psutil.cpu_count(),
                   ram_bytes=psutil.virtual_memory().total, python=sys.version,
                   packages={p:importlib.metadata.version(p) for p in
                             ("fastapi","uvicorn","psutil","opencc-python-reimplemented")})
    (RUN / "hardware.json").write_text(json.dumps(details, indent=2), encoding="utf-8")


def inspect_model(parent, model):
    health = request(PORT, "health")
    props = request(LLAMA_PORT, "props")
    models = request(LLAMA_PORT, "v1/models")
    children = [p for p in parent.children(recursive=True) if p.name().lower() == "llama-server.exe"]
    own = [p for p in children if "--port" in p.cmdline() and p.cmdline()[p.cmdline().index("--port")+1] == str(LLAMA_PORT)]
    if not own:
        raise RuntimeError(f"Private llama child not found under {parent.pid}")
    child = next((p for p in own if any(c.status == "LISTEN" and c.laddr.port == LLAMA_PORT for c in p.net_connections(kind="tcp"))), own[-1])
    cmd = child.cmdline()
    filename = Path(cmd[cmd.index("-m")+1])
    expected = MODELS[model]
    assert filename.samefile(expected) and health["active_mt_model"] == KEY[model] and health["mt_device"] == "gpu", (cmd,health)
    assert props.get("model_path") and Path(props["model_path"]).samefile(expected), props.get("model_path")
    assert "--device" in cmd and cmd[cmd.index("--device")+1] != "none" and int(cmd[cmd.index("-ngl")+1]) > 0
    # Windows WDDM exposes per-process local/dedicated memory independent of llama's requested flags.
    ps = ("$p=Get-CimInstance Win32_PerfFormattedData_GPUPerformanceCounters_GPUProcessMemory "
          f"-Filter \"Name LIKE 'pid_{child.pid}[_]%'\"; "
          "$p | Select-Object Name,DedicatedUsage,LocalUsage,SharedUsage | ConvertTo-Json -Compress")
    try:
        mem = subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", ps],
                             capture_output=True, timeout=35, creationflags=subprocess.CREATE_NO_WINDOW)
        memory = json.loads(mem.stdout.decode("utf-8-sig").strip() or "[]")
    except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
        memory = {"error": str(exc)}
    return dict(model=model, companion_pid=parent.pid, llama_pid=child.pid, command=cmd, gguf_bytes=expected.stat().st_size,
                device=health["mt_device"], gpu=health["gpu_backend"], error=health["mt_error"],
                model_path=props["model_path"], model_info=models, gpu_process_memory=memory,
                slots=props.get("total_slots"), build=props.get("build_info"), counters=counters())


def run_model(parent, model):
    path = OUT / (model + ".jsonl")
    complete = {(r["direction"], r["id"]): r for r in (rows(path) if path.exists() else [])}
    if len(complete) >= 5 * PER_DIR:
        return
    translate(model, {"source": "The curtains opened before the first rehearsal.", "target_lang": "zh-hant"})
    audit = inspect_model(parent, model)
    append(RUN / "models.jsonl", audit)
    print("GPU", model, audit["gpu"], "pid", audit["llama_pid"], flush=True)
    for filename in ["forward.jsonl", "reverse.jsonl"]:
        corpus = rows(ROOT / "data" / filename)
        for direction in dict.fromkeys(r["direction"] for r in corpus):
            group = [r for r in corpus if r["direction"] == direction]
            assert len(group) == len(set(r["id"] for r in group)) == 200
            todo = [r for r in group[:PER_DIR] if (direction, r["id"]) not in complete]
            if not todo:
                continue
            target = group[0]["target_lang"]
            warm = "開門後請在入口等候。" if target == "en" else "Please wait by the entrance after the doors open."
            translate(model, dict(source=warm, target_lang=target))
            start = counters()
            # Quality pass: fill llama-server's parallel slots (small models get 4, models >= 6 GB get 1).
            # wall_s is then NOT batch-1 latency; speed comes from the separate np=1 timing pass.
            conc = int(os.environ["CONC"]) if "CONC" in os.environ else MODEL_CONC.get(model, 1 if MODELS[model].stat().st_size >= 6_000_000_000 else 4)
            lock, done_n = threading.Lock(), [0]

            def one(row):
                reply, elapsed = translate(model, row)
                with lock:
                    append(path, {**row, "requested_model": model, "served_model": reply["model"],
                                  "translation": reply["translation"], "wall_s": elapsed, "conc": conc,
                                  "response": reply, "llama_pid": audit["llama_pid"]})
                    done_n[0] += 1
                    if done_n[0] % 50 == 0:
                        print(model, direction, done_n[0], "/", len(todo), flush=True)

            with ThreadPoolExecutor(conc) as ex:
                list(ex.map(one, todo))
            end = counters()
            append(RUN / "metrics.jsonl", dict(model=model, direction=direction, served=len(todo),
                   start=start, end=end, first_id=todo[0]["id"], last_id=todo[-1]["id"]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", choices=list(MODELS), default=list(MODELS))
    parser.add_argument("--companion-dir", type=Path, default=SERVER.parent,
                        help="Use the live repo (default) or the recorded source snapshot.")
    args = parser.parse_args()
    env = env_for_run()
    server = (args.companion_dir / "server.py").resolve(strict=True)
    env["YT_STUDY_LLAMA"] = "llama/llama-server.exe"
    if server != SERVER:
        env["YT_STUDY_LLAMA"] = r"models/llamacpp\llama-server.exe"
    OUT.mkdir(exist_ok=True)
    if any(used(p) for p in (PORT, LLAMA_PORT)):
        raise RuntimeError("Private ports already occupied before launch")
    before = fingerprint(server)
    archive = RUN / "companion-source.zip"
    if not archive.exists():
        with zipfile.ZipFile(archive, "x", zipfile.ZIP_DEFLATED) as z:
            for name, expected in before.items():
                content = (server.parent / name).read_bytes()
                assert hashlib.sha256(content).hexdigest() == expected
                z.writestr(name, content)
    # -I excludes the script directory. Restore just its trusted sibling-import directory.
    code = "import sys,runpy; from pathlib import Path; p=Path(sys.argv[1]); sys.path.insert(0,str(p.parent)); runpy.run_path(str(p),run_name='__main__')"
    with (RUN / "companion.log").open("ab") as log:
        srv = subprocess.Popen([sys.executable, "-I","-B","-X","utf8","-c",code,str(server)],
                    cwd=ROOT, env=env, stdout=log, stderr=log, creationflags=subprocess.CREATE_NO_WINDOW | 0x00004000)
        parent = psutil.Process(srv.pid)
        append(RUN / "sessions.jsonl", dict(event="start", pid=srv.pid, files=before, python=sys.executable, time=time.time()))
        try:
            for _ in range(120):
                if srv.poll() is not None:
                    raise RuntimeError("Companion exited during startup; see run/companion.log")
                if used(PORT):
                    break
                time.sleep(0.5)
            record_hardware()
            for model in args.models:
                try:
                    run_model(parent, model)
                except Exception as exc:
                    print("SKIP", model, repr(exc)[:300], flush=True)
        finally:
            # Only terminate descendants of the companion launched by this process.
            owned = parent.children(recursive=True) if parent.is_running() else []
            for child in reversed(owned):
                try:
                    child.terminate()
                except psutil.NoSuchProcess:
                    pass
            srv.terminate()
            srv.wait(timeout=15)
            _, live = psutil.wait_procs(owned, timeout=10)
            for child in live:
                child.kill()
            psutil.wait_procs(live, timeout=5)
            listeners = {str(p): used(p) for p in (PORT, LLAMA_PORT)}
            append(RUN / "sessions.jsonl", dict(event="stop", pid=srv.pid, children=[p.pid for p in owned],
                   listeners=listeners, files=fingerprint(server), time=time.time()))
            assert not any(listeners.values()), listeners


if __name__ == "__main__":
    main()
