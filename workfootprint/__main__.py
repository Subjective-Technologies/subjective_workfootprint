"""Thin CLI around WorkFootPrintGenerator. Protocol: one JSON object per stdout line.

    python -m workfootprint generate --input <jobs/<id>/input.json> [--options <file>] [--job-id <id>]
    python -m workfootprint status
    python -m workfootprint export --exclude cap_a,cap_b [--include cap_c,...]
    python -m workfootprint submission --exclude cap_a,cap_b [--include cap_c,...] [--share-text]
    python -m workfootprint install-embedding-model

Model and library logs go to stderr so stdout stays machine-readable.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import threading
from pathlib import Path


def _protocol_stream():
    out = os.fdopen(os.dup(1), "w", buffering=1, encoding="utf-8")
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    return out


def _within(path: Path, root: Path) -> bool:
    path, root = path.resolve(), root.resolve()
    return path == root or root in path.parents


def _read_episodes(path: Path) -> list:
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".jsonl":
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    data = json.loads(text)
    return data.get("episodes", []) if isinstance(data, dict) else data


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="workfootprint")
    sub = parser.add_subparsers(dest="command", required=True)
    gen = sub.add_parser("generate")
    gen.add_argument("--input", required=True)
    gen.add_argument("--options")
    gen.add_argument("--job-id")
    gen.add_argument("--output-dir")
    sub.add_parser("status")
    exp = sub.add_parser("export")
    exp.add_argument("--exclude", default="")
    exp.add_argument("--include")
    submission = sub.add_parser("submission")
    submission.add_argument("--exclude", default="")
    submission.add_argument("--include")
    submission.add_argument("--share-text", action="store_true")
    sub.add_parser("install-embedding-model")
    args = parser.parse_args(argv)

    out = _protocol_stream()

    def send(obj):
        out.write(json.dumps(obj, ensure_ascii=False) + "\n")
        out.flush()

    from .generator import WorkFootPrintGenerator as G
    from . import _runtime as R

    if args.command == "status":
        status = G.model_status()
        current = G.load_current()
        status["current_snapshot"] = ({"snapshot_id": current["snapshot_id"], "generated_at": current["generated_at"],
                                       "status": current["status"]} if current else None)
        status["output_dir"] = str(R.default_output_dir())
        status["accelerator"] = R.accelerator_status()
        send({"event": "status", **status})
        return 0

    if args.command == "install-embedding-model":
        send({"event": "start", "phase": "install_embedding_model"})
        try:
            info = G.install_embedding_model()
        except Exception as exc:
            send({"event": "error", "code": "install_failed", "message": str(exc)[:300]})
            return 2
        send({"event": "done", "phase": "install_embedding_model", "embedding": info})
        return 0 if info.get("installed") else 2

    if args.command in ("export", "submission"):
        current = G.load_current()
        if not current:
            send({"event": "error", "code": "no_snapshot", "message": "Generate a WorkFootPrint first."})
            return 2
        excluded = [s for s in args.exclude.split(",") if s]
        included = [s for s in args.include.split(",") if s] if args.include is not None else None
        projected = G.apply_exclusions(current, excluded, included)
        if args.command == "submission":
            body = G.build_submission(projected, share_representative_text=args.share_text)
            if not body["capability_records"]:
                send({"event": "error", "code": "nothing_included", "message": "No capability is included."})
                return 2
            gen_obj = G(llm=object(), embedder=object(), use_lock=False)
            path = gen_obj._atomic_write(f"exports/{current['snapshot_id']}-submission.json", body)
            send({"event": "done", "phase": "submission", "path": str(path), "snapshot_id": body["snapshot_id"],
                  "records": len(body["capability_records"]), "compatibility_id": body["compatibility_id"]})
            return 0
        export = dict(projected["export_preview"])
        export["records"] = [{**rec, "embedding": next(v["embedding"] for v in projected["vector_records"]
                                                      if v["record_id"] == rec["record_id"])}
                             for rec in export["records"]]
        export["snapshot_id"] = current["snapshot_id"]
        gen_obj = G(llm=object(), embedder=object(), use_lock=False)
        rel = f"exports/{current['snapshot_id']}-export.json"
        path = gen_obj._atomic_write(rel, export)
        send({"event": "done", "phase": "export", "path": str(path), "records": len(export["records"])})
        return 0

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    root = Path(args.output_dir) if args.output_dir else R.default_output_dir()
    input_path = Path(args.input)
    if not _within(input_path, root / "jobs") or not input_path.is_file():
        send({"event": "error", "code": "input_not_allowed", "message": "Input must be a file under the jobs folder."})
        return 2
    options = {}
    if args.options:
        options_path = Path(args.options)
        if not _within(options_path, root / "jobs"):
            send({"event": "error", "code": "input_not_allowed", "message": "Options must be under the jobs folder."})
            return 2
        options = json.loads(options_path.read_text(encoding="utf-8"))
    if args.job_id:
        options["job_id"] = args.job_id

    cancel = threading.Event()

    def on_signal(*_):
        cancel.set()

    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)

    try:
        episodes = _read_episodes(input_path)
    except (OSError, ValueError) as exc:
        send({"event": "error", "code": "input_invalid", "message": str(exc)[:200]})
        return 2
    generator = G(output_dir=root, capture_timezone=options.pop("capture_timezone", None))
    try:
        result = generator.generate(episodes, options, progress_callback=send, cancellation=cancel)
    except G.Error as err:
        if err.code != "cancelled":
            send({"event": "error", "code": err.code, "message": err.message[:300]})
        return 130 if err.code == "cancelled" else 2
    send({"event": "result", "snapshot_id": result["snapshot_id"], "status": result["status"],
          "saved_path": result.get("saved_path"), "warnings": result["warnings"], "run": result["run"],
          "source_stats": {k: v for k, v in result["source_stats"].items() if not isinstance(v, dict)}})
    return 0


if __name__ == "__main__":
    sys.exit(main())
