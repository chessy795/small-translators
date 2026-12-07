"""GPU speed probe: python -I -X utf8 speedprobe.py <gguf> [extra llama-server args...]
Starts llama-server alone (c 4096, np 1, fa on, ngl 99 unless overridden), sends 6 benchmark sources
(one per direction + 1), prints decode/prompt tok/s and VRAM vs shared memory. Speed only, not quality."""
import concurrent.futures, json, subprocess, sys, time, urllib.request
from pathlib import Path
ROOT = Path(__file__).resolve().parent
LS = "llama/llama-server.exe"
PORT = 8833
gguf, raw_extra = sys.argv[1], sys.argv[2:]
conc = 1
plamo_mode = False
extra = []
i = 0
while i < len(raw_extra):
    if raw_extra[i] == "--conc" and i + 1 < len(raw_extra):
        conc = int(raw_extra[i + 1]); i += 2
    elif raw_extra[i] == "--plamo":
        plamo_mode = True; i += 1
    else:
        extra.append(raw_extra[i]); i += 1
args = []
if "-ngl" not in extra and "-fit" not in extra and "--fit" not in extra: args += ["-ngl", "99"]
if "-c" not in extra: args += ["-c", "4096"]
if "-np" not in extra: args += ["-np", "1"]
if "-t" not in extra: args += ["-t", "4"]
if "--prio" not in extra: args += ["--prio", "-1"]
jinja = [] if "--no-jinja" in extra else ["--jinja"]
cmd = [LS, "-m", gguf, "--device", "Vulkan0", *args, "-fa", "on", *jinja, "--port", str(PORT), *extra]
log = open(ROOT / "run" / "speedprobe-server.log", "w")
srv = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, creationflags=0x00004000)
def get(u, body=None, t=600):
    r = urllib.request.Request(f"http://127.0.0.1:{PORT}{u}", data=json.dumps(body).encode() if body else None,
                               headers={"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=t))
try:
    t0 = time.time()
    while True:
        try:
            if get("/health", t=3).get("status") == "ok": break
        except Exception: pass
        if srv.poll() is not None or time.time() - t0 > 300: raise SystemExit("server failed, see run/speedprobe-server.log")
        time.sleep(1)
    load = time.time() - t0
    rows = [json.loads(l) for l in open(ROOT / "data/forward.jsonl", encoding="utf8")]
    rows += [json.loads(l) for l in open(ROOT / "data/reverse.jsonl", encoding="utf8")]
    by = {}
    for r in rows: by.setdefault(r["direction"], []).append(r)
    pick = [g[120 + k] for k in range(3) for g in by.values()]
    names = {"zh-hant": "Traditional Chinese", "ja": "Japanese", "ko": "Korean", "es": "Spanish", "en": "English"}
    def call(r):
        if plamo_mode:
            return get("/v1/chat/completions", {"messages": [
                {"role": "system", "content": f"[plamo-translate]\ntarget_lang={r['target_lang']}"},
                {"role": "user", "content": r["source"]}],
                "max_tokens": 256, "temperature": 0, "stop": ["<|plamo:tag|>", "<|plamo:bos|>"]})
        return get("/v1/chat/completions", {"messages": [{"role": "user", "content":
            f"Translate into {names[r['target_lang']]}. Output only the translation.\n\n{r['source']}"}],
            "max_tokens": 256, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}})
    call(pick[0])  # warmup
    n_req = 5 if conc == 1 else max(8, conc * 3)
    batch = pick[1:1 + n_req]
    dec = []; pp = []; ntok = 0
    t_all = time.time()
    if conc <= 1:
        for r in batch:
            d = call(r)
            tm = d.get("timings", {})
            dec.append(tm.get("predicted_per_second", 0)); pp.append(tm.get("prompt_per_second", 0))
            ntok += tm.get("predicted_n", 0)
    else:
        with concurrent.futures.ThreadPoolExecutor(conc) as ex:
            for d in ex.map(call, batch):
                tm = d.get("timings", {})
                dec.append(tm.get("predicted_per_second", 0)); pp.append(tm.get("prompt_per_second", 0))
                ntok += tm.get("predicted_n", 0)
    wall_all = time.time() - t_all
    mem = subprocess.run(["powershell", "-NoProfile", "-Command",
        f"$s=Get-CimInstance Win32_PerfFormattedData_GPUPerformanceCounters_GPUProcessMemory | ? Name -like 'pid_{srv.pid}_*';"
        "'{0:N1} GB VRAM, {1:N1} GB shared' -f (($s|Measure DedicatedUsage -Sum).Sum/1e9),(($s|Measure SharedUsage -Sum).Sum/1e9)"],
        capture_output=True, text=True).stdout.strip()
    tag = f"{' '.join(extra)}" + (f" [conc={conc}]" if conc > 1 else "")
    agg = f" | agg {ntok/max(wall_all,1e-6):.1f} tok/s" if conc > 1 else ""
    print(f"{Path(gguf).name} {tag} | load {load:.1f}s | {mem} | decode {sum(dec)/len(dec):.1f} tok/s{agg} | prompt {sum(pp)/len(pp):.0f} tok/s | {wall_all/len(batch):.2f}s/seg")
finally:
    subprocess.run(["taskkill", "/T", "/F", "/PID", str(srv.pid)], capture_output=True)
