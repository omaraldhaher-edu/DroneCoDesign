#!/usr/bin/env bash
# Build drone_rl_code.zip with only what Colab needs (rl/ + sim/ Python, cell data); no MuJoCo, no results.
# Usage (repo root):  bash rl/make_colab_zip.sh  -> ./drone_rl_code.zip ; upload it to Google Drive "MyDrive/".
set -euo pipefail
cd "$(dirname "$0")/.."
out="${1:-drone_rl_code.zip}"
rm -f "$out"
{ git rev-parse --short HEAD 2>/dev/null || echo unknown; git status --porcelain rl sim | head -20; } > rl/VERSION
python3 - "$out" <<'EOF'
import sys, zipfile, pathlib
out = sys.argv[1]
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
    for pattern in ("rl/*.py", "rl/VERSION", "rl/data/*.json", "sim/__init__.py", "sim/codesign_sim/*.py"):
        for p in sorted(pathlib.Path(".").glob(pattern)):
            z.write(p)
print(out, sum(1 for _ in zipfile.ZipFile(out).namelist()), "files")
EOF
