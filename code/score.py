"""Compute offline reference-based WMT22-COMET-DA in FP32 on the CPU."""
import hashlib
import importlib.metadata
import json
import os
import sqlite3
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parent
RUN = ROOT / "run"
OUT = ROOT / "outputs"
CKPT = Path("models/comet-wmt22-da/checkpoints/model.ckpt")
ENC = Path("models/xlm-roberta-large")
MODELS = sys.argv[1:]


def setup():
    for key, name in {"TEMP":"tmp", "TMP":"tmp", "TMPDIR":"tmp", "HF_HOME":"hf",
                      "TORCH_HOME":"torch", "MPLCONFIGDIR":"matplotlib", "XDG_CACHE_HOME":"cache",
                      "LOCALAPPDATA":"localappdata", "APPDATA":"appdata", "NUMBA_CACHE_DIR":"numba",
                      "TORCHINDUCTOR_CACHE_DIR":"inductor"}.items():
        p = RUN / name
        p.mkdir(parents=True, exist_ok=True)
        os.environ[key] = str(p)
    thr = os.environ.get("COMET_THREADS", "8")
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
                      MKL_NUM_THREADS=thr, OMP_NUM_THREADS=thr, HF_HUB_DISABLE_TELEMETRY="1")


def read(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    setup()
    import numpy as np
    import torch
    from comet.models import str2model
    from sacrebleu.metrics import CHRF
    torch.set_num_threads(int(os.environ.get("COMET_THREADS", "8")))
    torch.set_num_interop_threads(1)
    source_rows = read(ROOT / "data/forward.jsonl") + read(ROOT / "data/reverse.jsonl")
    keys = {(r["direction"],r["id"]): r for r in source_rows}
    assert len(keys) == len(source_rows) == 1000
    all_rows = []
    for name in MODELS:
        raw = read(OUT / (name + ".jsonl"))
        ks = {(r["direction"],r["id"]) for r in raw}
        assert len(ks) == len(raw) and ks <= keys.keys(), name
        for r in raw:
            base = keys[r["direction"],r["id"]]
            assert all(r[k] == v for k,v in base.items()) and r["requested_model"] == name
            assert isinstance(r["translation"], str) and r["wall_s"] > 0
            r["served_model"] = name
        print(name, len(raw), "rows", flush=True)
        all_rows.extend(raw)
    checkpoint_hash = digest(CKPT)
    versions = {p: importlib.metadata.version(p) for p in
                ["unbabel-comet","torch","transformers","pytorch-lightning","sacrebleu","numpy"]}
    enc_hashes = {p.name: digest(p) for p in ENC.iterdir() if p.is_file()}
    model = str2model["regression_metric"].load_from_checkpoint(
        checkpoint_path=str(CKPT), pretrained_model=str(ENC), load_pretrained_weights=False,
        local_files_only=True, map_location="cpu", strict=False)
    saved = torch.load(CKPT, map_location="cpu", weights_only=True, mmap=True)["state_dict"]
    missing_parameters = sorted(set(dict(model.named_parameters()))-saved.keys())
    extra_keys = sorted(saved.keys()-model.state_dict().keys())
    assert not missing_parameters and all(k.endswith(".position_ids") for k in extra_keys), (missing_parameters,extra_keys)
    del saved
    model.eval()
    model.freeze()

    # COMET's regression forward pass encodes three strings independently, then calls estimate().
    # Reuse an embedding for identical text, including the shared sources/references across systems.
    texts = sorted({r[k] for r in all_rows for k in ("source","reference","translation")})
    tokenizer = model.encoder.tokenizer
    token_lengths = [len(x) for x in tokenizer(texts, verbose=False)["input_ids"]]
    limit = model.encoder.max_positions - 2
    cache_key = hashlib.sha256(json.dumps([checkpoint_hash, enc_hashes, versions, "fp32"],
                                          sort_keys=True).encode()).hexdigest()
    con = sqlite3.connect(RUN / "comet-embeddings.sqlite")
    con.execute("CREATE TABLE IF NOT EXISTS embeddings (config TEXT, text TEXT, vec BLOB, PRIMARY KEY(config,text))")
    embeddings = {s: torch.from_numpy(np.frombuffer(vec, dtype=np.float32).copy())
                  for s,vec in con.execute("SELECT text,vec FROM embeddings WHERE config=?", (cache_key,))}
    todo = sorted((i for i,t in enumerate(texts) if t not in embeddings), key=lambda i: token_lengths[i])
    print("COMET", versions, len(texts), "unique strings,", len(todo), "to encode", flush=True)
    done = 0
    started = time.monotonic()
    with torch.inference_mode():
        while done < len(todo):
            indices = todo[done:done+16]
            # Bound padding/working memory while preserving the checkpoint's own truncation.
            while len(indices) > 1 and len(indices)*min(limit,token_lengths[indices[-1]]) > 1000:
                indices.pop()
            batch = [texts[i] for i in indices]
            tensors = model.encoder.prepare_sample(batch)
            vecs = model.get_sentence_embedding(**tensors).cpu().contiguous()
            assert vecs.dtype == torch.float32 and torch.isfinite(vecs).all()
            con.executemany("INSERT OR REPLACE INTO embeddings VALUES(?,?,?)",
                            [(cache_key,t,v.numpy().tobytes()) for t,v in zip(batch,vecs)])
            con.commit()
            embeddings.update(zip(batch, vecs.unbind()))
            done += len(batch)
            if done // 250 != (done-len(batch)) // 250 or done == len(todo):
                print("encoded", done, "/", len(todo), f"{time.monotonic()-started:.0f}s", flush=True)
        results = []
        chrf = CHRF()
        for i in range(0,len(all_rows),64):
            batch = all_rows[i:i+64]
            args = [torch.stack([embeddings[r[k]] for r in batch]) for k in ("source","translation","reference")]
            pred = model.estimate(*args).score.tolist()
            for r, value in zip(batch, pred):
                results.append(dict(model=r["served_model"], direction=r["direction"], id=r["id"],
                                    comet=value, sentence_chrf=chrf.sentence_score(r["translation"], [r["reference"]]).score))

        # Use different segment IDs across model/direction cells, then include long inputs.
        directions = list(dict.fromkeys(r["direction"] for r in source_rows))
        positions = []
        for mi,name in enumerate(MODELS):
            for di,direction in enumerate(directions):
                group_ids=[i for i,r in enumerate(all_rows) if r["served_model"]==name and r["direction"]==direction]
                if not group_ids: continue
                positions.append(group_ids[(17*mi+29*di+9)%len(group_ids)])
        positions.extend([max(range(len(all_rows)), key=lambda i: len(all_rows[i][k])) for k in ("source","translation","reference")])
        errors = []
        for j in range(0,len(positions),2):
            ids = positions[j:j+2]
            inp = [dict(src=all_rows[i]["source"], mt=all_rows[i]["translation"], ref=all_rows[i]["reference"]) for i in ids]
            scores = model(**model.prepare_sample(inp,stage="predict")).score.tolist()
            errors.extend(abs(v-results[i]["comet"]) for v,i in zip(scores,ids))
        assert max(errors) < 0.0001, max(errors)
    con.close()
    public_ids = positions[::len(directions)][:len(MODELS)]
    public_sample = [dict(src=all_rows[i]["source"], mt=all_rows[i]["translation"], ref=all_rows[i]["reference"])
                     for i in public_ids]
    public = model.predict(public_sample, batch_size=2, gpus=0, accelerator="cpu", num_workers=0, progress_bar=False)
    public_error = max(abs(v-results[i]["comet"]) for v,i in zip(public.scores,public_ids,strict=True))
    assert public_error < 0.0001, public_error
    audit = {}
    for mp in (RUN / "models.jsonl", ROOT / "run_gen" / "models.jsonl"):
        if mp.exists():
            audit.update({r["model"]: r for r in read(mp)})
    by_model = {m: [] for m in MODELS}
    for r in results:
        by_model.setdefault(r["model"], []).append(r)
    for m in MODELS:
        m_rows = by_model.get(m, [])
        tmp = OUT / f"scores-{m}.part"
        with tmp.open("w", encoding="utf-8", newline="\n") as f:
            for r in m_rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        tmp.replace(OUT / f"scores-{m}.jsonl")
        model_hashes = {m: digest(Path(audit[m]["model_path"]))} if m in audit else {}
        info = dict(python=sys.version, versions=versions, checkpoint=str(CKPT), checkpoint_sha256=checkpoint_hash,
                    encoder=str(ENC), encoder_files=enc_hashes, unique_strings=len(texts), token_limit=limit,
                    unique_strings_over_limit=sum(n>limit for n in token_lengths), crosschecks=len(errors),
                    max_forward_error=max(errors), public_predict_checks=len(public_ids), max_predict_error=public_error,
                    threads=torch.get_num_threads(), precision="FP32", rows=len(m_rows),
                    missing_learned_parameters=missing_parameters, unused_checkpoint_buffers=extra_keys,
                    gguf_sha256=model_hashes, llama_exe_sha256=None)
        (RUN / f"scoring-{m}.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print("scored", len(results), "rows across", len(MODELS), "models; maximum forward difference", max(errors), flush=True)


if __name__ == "__main__":
    main()
