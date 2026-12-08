#!/usr/bin/env bash
# Copy the WorkFootPrint generator from worktwins_app into this repo, byte for byte.
#
#   ./sync_from_worktwins_app.sh [SOURCE_DIR]          copy, then verify hashes
#   ./sync_from_worktwins_app.sh --check [SOURCE_DIR]  only compare; exit 1 when they differ
#
# SOURCE_DIR defaults to /subjective/worktwins/worktwins_app/pipeline/workfootprint.
# worktwins_app is only read: files are copied from it and `git log` is run in it.
set -euo pipefail

FILES=(__init__.py __main__.py generator.py _threads.py _text.py _runtime.py models.json)
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEST="$HERE/workfootprint"

CHECK=0
if [[ "${1:-}" == "--check" ]]; then CHECK=1; shift; fi
SRC="${1:-/subjective/worktwins/worktwins_app/pipeline/workfootprint}"

[[ -d "$SRC" ]] || { echo "source not found: $SRC" >&2; exit 2; }
for f in "${FILES[@]}"; do
  [[ -f "$SRC/$f" ]] || { echo "missing in source: $f" >&2; exit 2; }
done

differ=0
for f in "${FILES[@]}"; do
  a="$(sha256sum "$SRC/$f" | cut -d' ' -f1)"
  b="$( [[ -f "$DEST/$f" ]] && sha256sum "$DEST/$f" | cut -d' ' -f1 || echo missing)"
  if [[ "$a" != "$b" ]]; then
    differ=1
    if (( CHECK )); then echo "differs: $f"; fi
  fi
done

if (( CHECK )); then
  if (( differ )); then exit 1; fi
  echo "in sync with $SRC"; exit 0
fi

mkdir -p "$DEST"
for f in "${FILES[@]}"; do cp -p "$SRC/$f" "$DEST/$f"; done

# Provenance: the worktwins_app commit the copy came from, and the file hashes.
{
  echo "source_repo: Subjective-Technologies/worktwins_app"
  echo "source_path: pipeline/workfootprint"
  if git -C "$SRC" rev-parse --git-dir >/dev/null 2>&1; then
    echo "source_commit: $(git -C "$SRC" log -1 --format=%H -- .)"
    dirty="$(git -C "$SRC" status --porcelain -- . | wc -l)"
    echo "source_uncommitted_changes: $dirty"
  fi
  echo "sha256:"
  for f in "${FILES[@]}"; do echo "  $f: $(sha256sum "$DEST/$f" | cut -d' ' -f1)"; done
} > "$HERE/SOURCE"

for f in "${FILES[@]}"; do
  cmp -s "$SRC/$f" "$DEST/$f" || { echo "copy failed: $f" >&2; exit 1; }
done
echo "copied ${#FILES[@]} files from $SRC"
