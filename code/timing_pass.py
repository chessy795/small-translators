"""Clean single-stream timing pass: np=1, batch=1, warm-up first, 100 segments per model (20/direction).

Writes outputs/timing_np1.jsonl (resumable per model via 'summary' records).
Uses companion/server.py with llama-b12987 and BELOW_NORMAL priority.
"""
import argparse, hashlib, json, os, statistics, subprocess, sys, time, urllib.request
from pathlib import Path
import psutil

ROOT = Path(__file__).resolve().parent
RUN = ROOT / "run_gen"
OUT = ROOT / "outputs"
SERVER = Path("companion/server.py")
LLAMA = "llama/llama-server.exe"
F_MT = Path(r"models/")
PORT, LLAMA_PORT, SOTTO_PORT = 8811, 8812, 8831
BELOW_NORMAL = 0x00004000
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))

COMPANION_KEY = {
    "hy-mt2-q4": "hy-mt2",
    "translategemma-4b": "translategemma-4b",
    "plamo-8b": "plamo-8b",
    "hy-mt2-7b": "hy-mt2-7b",
    "plamo-2b-b12987": "plamo-2b",
    "hy-mt3-1.8b": "hy-mt3",
    "hy-mt3-7b": "hy-mt3-7b",
    "translategemma-12b": "translategemma-12b",
    "plamo-31b": "plamo-31b",
    "index-35b": "index-35b",
    "hy-mt3-30b": "hy-mt3-30b",
}
DEFAULT_MODELS = [
    "sotto-1.7b", "hy-mt2-q4", "hy-mt3-1.8b", "translategemma-4b",
    "plamo-8b", "hy-mt2-7b", "hy-mt3-7b", "translategemma-12b",
]


def load_rows(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def used(port):
    return any(c.status == "LISTEN" and c.laddr.port == port for c in psutil.net_connections(kind="tcp"))


def request(port, route, payload=None, timeout=600):
    data = None if payload is None else json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(f"http://127.0.0.1:{port}/{route}", data=data,
                                 headers={"Content-Type": "application/json"})
    with OPENER.open(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8")) if route != "metrics" else resp.read().decode("utf-8")


def append(path, obj):
    with open(path, "a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")
        f.flush()


def env_for_timing():
    tmp = RUN / "tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    for k, p in {"TEMP": tmp, "TMP": tmp, "TMPDIR": tmp, "HF_HOME": RUN / "hf",
                 "XDG_CACHE_HOME": RUN / "cache", "LLAMA_CACHE": RUN / "llama-cache"}.items():
        p.mkdir(parents=True, exist_ok=True)
        env[k] = str(p)
    env.update(
        YT_STUDY_PORT=str(PORT), YT_STUDY_PLAMO_PORT=str(LLAMA_PORT),
        YT_STUDY_MT_PRELOAD="0", YT_STUDY_MT_DEVICE="gpu",
        YT_STUDY_PLAMO_SLOTS="1", YT_STUDY_LLAMA=LLAMA,
        YT_STUDY_MT_DIR_R=str(F_MT),
        YT_STUDY_HYMT2_GGUF=str(F_MT / "Hy-MT2-1.8B-Q4_K_M.gguf"),
        LLAMA_ARG_ENDPOINT_METRICS="1", LLAMA_ARG_OFFLINE="1",
        LLAMA_ARG_THREADS=os.environ.get("LLAMA_ARG_THREADS", "4"),
        AMD_SHADER_DISK_CACHE="0", MESA_SHADER_DISK_CACHE="true",
        MESA_SHADER_CACHE_DISABLE="true", HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1",
    )
    return env


def counters():
    out = {}
    for line in request(LLAMA_PORT, "metrics").splitlines():
        if line.startswith("llamacpp:tokens_predicted_total"):
            out["tok_out"] = float(line.split()[-1])
        elif line.startswith("llamacpp:tokens_predicted_seconds_total"):
            out["tok_s"] = float(line.split()[-1])
    return out


def time_sotto(corpus, out_path):
    import importlib.util
    spec = importlib.util.spec_from_file_location("run_sotto", str(ROOT / "run_sotto.py"))
    rs = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rs)
    if used(SOTTO_PORT):
        raise RuntimeError(f"Port {SOTTO_PORT} occupied")
    sub = [r for r in corpus if r["direction"] == "en-zh_TW"]
    log = open(RUN / "timing-sotto-server.log", "w")
    srv = subprocess.Popen(
        [LLAMA, "-m", rs.MODELS["sotto-1.7b"], "-c", "2048", "-ngl", "99",
         "--port", str(SOTTO_PORT), "-np", "1",
         "-t", os.environ.get("LLAMA_ARG_THREADS", "4"), "--prio", "-1"],
        stdout=log, stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW | BELOW_NORMAL,
    )
    try:
        for _ in range(120):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{SOTTO_PORT}/health", timeout=2)
                break
            except Exception:
                time.sleep(1)
        rs.translate(sub[0]["source"])  # warmup
        walls = []
        for r in sub:
            t0 = time.time()
            rs.translate(r["source"])
            dt = time.time() - t0
            walls.append(dt)
            append(out_path, {"type": "seg", "model": "sotto-1.7b", "direction": r["direction"], "id": r["id"], "wall_s": round(dt, 4)})
        summary = {"type": "summary", "model": "sotto-1.7b", "n": len(walls),
                   "total_s": round(sum(walls), 2), "mean_wall_s": round(statistics.mean(walls), 3),
                   "median_wall_s": round(statistics.median(walls), 3)}
        append(out_path, summary)
        print("TIMING", summary, flush=True)
    finally:
        srv.terminate(); srv.wait(timeout=15)


def time_companion(models, samples_by_dir, out_path):
    if any(used(p) for p in (PORT, LLAMA_PORT)):
        raise RuntimeError(f"Ports {PORT}/{LLAMA_PORT} already occupied")
    env = env_for_timing()
    code = "import sys,runpy; from pathlib import Path; p=Path(sys.argv[1]); sys.path.insert(0,str(p.parent)); runpy.run_path(str(p),run_name='__main__')"
    with (RUN / "timing-companion.log").open("ab") as log:
        srv = subprocess.Popen(
            [sys.executable, "-I", "-B", "-X", "utf8", "-c", code, str(SERVER)],
            cwd=ROOT, env=env, stdout=log, stderr=log,
            creationflags=subprocess.CREATE_NO_WINDOW | BELOW_NORMAL,
        )
        parent = psutil.Process(srv.pid)
        try:
            for _ in range(120):
                if srv.poll() is not None:
                    raise RuntimeError("Companion exited on startup")
                if used(PORT):
                    break
                time.sleep(0.5)
            for m in models:
                key = COMPANION_KEY[m]
                # Warm load + warmup request per target script
                request(PORT, "translate_text", {"text": "Please wait by the entrance after the doors open.", "target_lang": "zh-hant", "model": key}, timeout=600)
                request(PORT, "translate_text", {"text": "開門後請在入口等候。", "target_lang": "en", "model": key}, timeout=600)
                c0 = counters()
                walls = []
                for d, segs in samples_by_dir.items():
                    for r in segs:
                        t0 = time.time()
                        request(PORT, "translate_text", {"text": r["source"], "target_lang": r["target_lang"], "model": key}, timeout=600)
                        dt = time.time() - t0
                        walls.append(dt)
                        append(out_path, {"type": "seg", "model": m, "direction": d, "id": r["id"], "wall_s": round(dt, 4)})
                c1 = counters()
                dtok = c1.get("tok_out", 0) - c0.get("tok_out", 0)
                dsec = c1.get("tok_s", 0) - c0.get("tok_s", 0)
                summary = {
                    "type": "summary", "model": m, "n": len(walls),
                    "total_s": round(sum(walls), 2),
                    "mean_wall_s": round(statistics.mean(walls), 3),
                    "median_wall_s": round(statistics.median(walls), 3),
                    "decode_tok_s": round(dtok / max(dsec, 1e-6), 2) if dsec > 0 else None,
                }
                append(out_path, summary)
                print("TIMING", summary, flush=True)
        finally:
            owned = parent.children(recursive=True) if parent.is_running() else []
            for ch in reversed(owned):
                try: ch.terminate()
                except psutil.NoSuchProcess: pass
            srv.terminate(); srv.wait(timeout=15)
            _, live = psutil.wait_procs(owned, timeout=10)
            for ch in live: ch.kill()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", choices=list(COMPANION_KEY) + ["sotto-1.7b"], default=DEFAULT_MODELS)
    ap.add_argument("--per-dir", type=int, default=20, help="Segments per direction (default 20 = 100 total)")
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True); RUN.mkdir(exist_ok=True)
    out_path = OUT / "timing_np1.jsonl"
    done_models = set()
    if out_path.exists():
        for r in load_rows(out_path):
            if r.get("type") == "summary":
                done_models.add(r["model"])
    todo = [m for m in args.models if m not in done_models]
    if not todo:
        print("All timing_np1 models already done.", flush=True)
        return
    all_rows = load_rows(ROOT / "data/forward.jsonl") + load_rows(ROOT / "data/reverse.jsonl")
    by_dir = {}
    for r in all_rows:
        lst = by_dir.setdefault(r["direction"], [])
        if len(lst) < args.per_dir:
            lst.append(r)
    if "sotto-1.7b" in todo:
        time_sotto([r for d in ("en-zh_TW",) for r in by_dir[d]], out_path)
    comp = [m for m in todo if m != "sotto-1.7b"]
    if comp:
        time_companion(comp, by_dir, out_path)


if __name__ == "__main__":
    main()
