# subjective_workfootprint

The WorkTwins **WorkFootPrint generator**: it turns work episodes (groups of WorkAtoms) into WorkStories,
capabilities and pinned MiniLM capability vectors, then builds the upload body for the semantizer
(`POST /workfootprints/submit`).

This repo is a **byte-for-byte copy** of `pipeline/workfootprint` in
[worktwins_app](https://github.com/Subjective-Technologies/worktwins_app). That copy stays the master. It is
the generator the WorkTwins desktop runs. Company servers use this repo (as a git submodule) to build the
WorkFootPrints of AI users, so they never depend on the desktop app's code.

Do not edit `workfootprint/` here. Change it in worktwins_app, then copy it again:

```bash
./sync_from_worktwins_app.sh                 # copy from /subjective/worktwins/worktwins_app/pipeline/workfootprint
./sync_from_worktwins_app.sh <SOURCE_DIR>    # copy from another checkout
./sync_from_worktwins_app.sh --check         # compare only; exit 1 when the files differ
```

The script only reads worktwins_app. It copies the seven files, checks them with `cmp`, and records the
source commit and the SHA-256 of each file in `SOURCE`.

## Files

| File | Role |
|---|---|
| `workfootprint/__main__.py` | CLI. One JSON object per stdout line, logs on stderr |
| `workfootprint/generator.py` | `WorkFootPrintGenerator`: normalize, sessions, threads, stories, embed, cluster, weigh, report, vectors |
| `workfootprint/_threads.py` | Work-thread reconstruction |
| `workfootprint/_text.py` | Redaction (`sanitize`), action evidence rules, JSON extraction |
| `workfootprint/_runtime.py` | Model manifest, local inference lock, `QwenTextModel`, `MiniLMEmbedder` |
| `workfootprint/models.json` | Pinned models: `sentence-transformers/all-MiniLM-L6-v2` revision `1110a243…` (384 dims, mean pooling, L2) |
| `workfootprint/__init__.py` | Package marker |

The package has no network access, except `install-embedding-model`. `generate` forces Hugging Face offline.
It uses relative imports only, and needs `numpy`, `torch` and `transformers`.

## CLI

Run from the repo root (the folder that contains `workfootprint/`):

```bash
export WORK_FOOT_PRINT_PATH=<output dir>      # snapshots, jobs/, exports/
export WORKTWINS_HOME=<dir>                   # locks/local-inference.lock
python -m workfootprint install-embedding-model
python -m workfootprint status
python -m workfootprint generate --input "$WORK_FOOT_PRINT_PATH/jobs/<id>/input.json" --options <options.json> --job-id <id>
python -m workfootprint submission --exclude "" [--share-text]
```

The `generate` input must live under `$WORK_FOOT_PRINT_PATH/jobs/`.

## Text model

`WorkFootPrintGenerator(llm=…, embedder=…)` accepts any `llm` with
`complete(system, user, max_new_tokens) -> str`. `ensure_loaded()`, `device` and `fallback_reason` are
optional. The CLI defaults to the local Qwen model, which is meant for human desktops, where screenshots must
stay on the device. Company servers pass their own `llm`, which goes through the company CLIProxy, and run
no local language model.
