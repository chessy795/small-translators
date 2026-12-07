# Can a home computer translate as well as the cloud?

Code, model outputs and scores for: Peter Pang (2026). *Can a home computer translate as well as the cloud? Small open translation models against frontier models on quality, regional variety and speed.*

**Links**
- Preprint (Zenodo): https://doi.org/10.5281/zenodo.24925492
- Archived release (Zenodo): https://doi.org/10.5281/zenodo.24925484
- Author: Peter Pang, Independent Researcher, Hong Kong, ORCID [0009-0006-5503-0604](https://orcid.org/0009-0006-5503-0604)

The study translates the same 1,000 segments with 23 systems (13 open translation models on one consumer GPU, four cloud language models, Google Cloud Translation, and older or general models) and reports COMET-22 quality, script and variety errors for Taiwan Mandarin, and speed.

## Contents

- `paper/` holds the preprint (Markdown and PDF) and its figures.
- `data/` holds the sampled test segments with their manifests. `forward.jsonl` is 200 English segments from WMT24++ and `reverse.jsonl` is 200 Taiwan Mandarin news segments from NTREX-128.
- `outputs/` holds one JSONL file of translations per system and one `scores-*.jsonl` file of segment COMET scores. `outputs/first_pass/` holds the five systems of the first pass (PLaMo 3 Translate 0.8B and 2B, Hy-MT2 1.8B Q8_0, Index-Translate 2B and 9B) with their scores, flags and hand-review file.
- `results/` holds the paper tables, the quality summary, hardware details, the second timing pass, the cloud replies that were retried as malformed, and segment scores for the game-dialogue check (line identifiers and scores only).
- `code/` holds the scripts.

## Reproduce

Scoring and tables run from the released outputs.

```
python code/score.py        # COMET-22 per segment
python code/flags.py        # script and Cantonese flags
python code/paper_tables.py # tables and bootstrap intervals
python code/make_figs.py    # figures
```

The `run_*.py` scripts produced the translations. They expect local model files under `models/` and, for the open translators, a local translation server at `companion/server.py`, which is the companion service of a browser extension and is not part of this repository. The cloud runners call the providers' command-line agents, and `run_google.py` reads its key from the environment variable `GOOGLE_TRANSLATE_API_KEY`.

## Licences

Code is MIT. Outputs, scores and flags are CC BY-SA 4.0. Source and reference segments keep the licences of WMT24++ (Apache 2.0) and NTREX-128 (CC BY-SA 4.0). See `LICENSE-DATA.md`.
