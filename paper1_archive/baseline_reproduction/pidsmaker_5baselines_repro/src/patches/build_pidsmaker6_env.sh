#!/usr/bin/env bash
set -euo pipefail

ROOT="/mnt/datadisk/yby/mstc/pidsmaker_5baselines_repro"
DEST="$ROOT/envs/pidsmaker6"
SRC="$ROOT/src/PIDSMaker-6.0.0"

# Exact equal-length staging path in /dev/shm (65 chars == len($DEST))
STAGE="/dev/shm/yby_pm6_stage_env_00000000000000000000000000000000000000"
BUILD_TMP="/dev/shm/yby_pm6_build_tmp"
XDG_RUNTIME="/dev/shm/yby_pm6_xdg"

if [ "${#STAGE}" -ne "${#DEST}" ]; then
  echo "ERROR: prefix length mismatch: STAGE=${#STAGE} != DEST=${#DEST}" >&2
  exit 1
fi

cleanup() {
  rm -rf "$STAGE" "$BUILD_TMP"
}
trap cleanup EXIT

rm -rf "$STAGE" "$BUILD_TMP"
mkdir -p "$BUILD_TMP"/{conda_pkgs,mamba_root,pip,uv,tmp,xdg} "$XDG_RUNTIME/pidsmaker/nltk_data"
chmod 755 "$XDG_RUNTIME" "$XDG_RUNTIME/pidsmaker" "$XDG_RUNTIME/pidsmaker/nltk_data"

export CONDA_PKGS_DIRS="$BUILD_TMP/conda_pkgs"
export MAMBA_ROOT_PREFIX="$BUILD_TMP/mamba_root"
export PIP_CACHE_DIR="$BUILD_TMP/pip"
export UV_CACHE_DIR="$BUILD_TMP/uv"
export TMPDIR="$BUILD_TMP/tmp"
export TEMP="$BUILD_TMP/tmp"
export TMP="$BUILD_TMP/tmp"
export XDG_CACHE_HOME="$BUILD_TMP/xdg"
export HF_HOME="$ROOT/cache/hf"
export TORCH_HOME="$ROOT/cache/torch"
export PYTHONDONTWRITEBYTECODE=1

MICROMAMBA="/home/yby/mstc/tools/micromamba"
UV="/home/yby/mstc/tools/uv/uv"

echo ">>> [1/5] Creating Python 3.12 base env in $STAGE via micromamba..."
"$MICROMAMBA" create -y -p "$STAGE" -c conda-forge python=3.12 pip

echo ">>> [2/5] Installing PIDSMaker 6.0.0 pinned dependencies via uv pip..."
# Install dependencies directly from pyproject.toml (plus standard tools), without installing editable egg on fuseblk
"$STAGE/bin/python" - "$SRC/pyproject.toml" "$BUILD_TMP/reqs.txt" <<'PY'
import sys, tomllib
from pathlib import Path
data = tomllib.loads(Path(sys.argv[1]).read_text())
deps = data["project"]["dependencies"]
Path(sys.argv[2]).write_text("\n".join(deps) + "\n")
print(f"Extracted {len(deps)} dependencies from pyproject.toml")
PY

"$UV" pip install --python "$STAGE/bin/python" --requirement "$BUILD_TMP/reqs.txt"

# Add .pth file pointing to isolated PIDSMaker 6.0.0 source (zero fuseblk egg-info issues, live patches!)
SITE_PKGS=$("$STAGE/bin/python" -c "import site; print(site.getsitepackages()[0])")
echo "$SRC" > "$SITE_PKGS/pidsmaker_repro.pth"

echo ">>> [3/5] Downloading NLTK punkt_tab into POSIX $XDG_RUNTIME (0755) and backing up to data disk..."
NLTK_ALLOW_PROXIED_URLOPEN=1 XDG_CACHE_HOME="$XDG_RUNTIME" "$STAGE/bin/python" - <<'PY'
import os, nltk
nltk_dir = os.path.join(os.environ["XDG_CACHE_HOME"], "pidsmaker", "nltk_data")
os.makedirs(nltk_dir, mode=0o755, exist_ok=True)
os.chmod(nltk_dir, 0o755)
nltk.data.path.insert(0, nltk_dir)
ok = nltk.download("punkt_tab", download_dir=nltk_dir, quiet=False)
assert ok, "nltk.download('punkt_tab') returned False"
p = nltk.data.find("tokenizers/punkt_tab")
print("Verified NLTK punkt_tab at:", p)
print("Tokenize smoke:", nltk.word_tokenize("/usr/bin/bash -c 'echo hello'"))
PY
tar -C "$XDG_RUNTIME/pidsmaker" -czf "$ROOT/cache/nltk_punkt_tab.tar.gz" nltk_data
ls -lh "$ROOT/cache/nltk_punkt_tab.tar.gz"

echo ">>> [4/5] Rewriting equal-length prefix $STAGE -> $DEST..."
"$STAGE/bin/python" - "$STAGE" "$DEST" <<'PY'
import os, sys
old, new = sys.argv[1].encode(), sys.argv[2].encode()
assert len(old) == len(new), f"Length mismatch: {len(old)} != {len(new)}"
patched = 0
for root, _, files in os.walk(sys.argv[1]):
    rel_root = os.path.relpath(root, sys.argv[1])
    for fn in files:
        p = os.path.join(root, fn)
        if os.path.islink(p):
            target = os.readlink(p)
            if sys.argv[1] in target:
                os.unlink(p)
                os.symlink(target.replace(sys.argv[1], sys.argv[2]), p)
                patched += 1
            continue
        is_candidate = (
            rel_root == "bin"
            or rel_root.startswith("conda-meta")
            or rel_root.endswith("pkgconfig")
            or fn.startswith("_sysconfigdata")
            or fn.endswith((".pth", ".cfg", ".json", ".pc", ".sh", ".csh", ".fish", ".py"))
        )
        if not is_candidate:
            continue
        try:
            data = open(p, "rb").read()
        except Exception:
            continue
        if old in data:
            if data[:4] == b"\x7fELF":
                continue
            with open(p, "wb") as f:
                f.write(data.replace(old, new))
            patched += 1
print(f"Patched {patched} prefix references.")
PY

echo ">>> [5/5] Copying $STAGE -> $DEST (fuseblk-safe, 0 chmod calls)..."
rm -rf "$DEST"
"$STAGE/bin/python" - "$STAGE" "$DEST" <<'PY'
import os, shutil, sys
from pathlib import Path

src = Path(sys.argv[1])
dst = Path(sys.argv[2])
n_files = 0
n_links = 0
for root, dirs, files in os.walk(src):
    rel = Path(root).relative_to(src)
    (dst / rel).mkdir(parents=True, exist_ok=True)
    # Also handle symlinked directories if any
    for d in list(dirs):
        sdp = Path(root) / d
        if sdp.is_symlink():
            os.symlink(os.readlink(sdp), dst / rel / d)
            dirs.remove(d)
            n_links += 1
    for fn in files:
        sp = Path(root) / fn
        dp = dst / rel / fn
        if sp.is_symlink():
            os.symlink(os.readlink(sp), dp)
            n_links += 1
        else:
            shutil.copyfile(sp, dp)
            n_files += 1
print(f"Synced {n_files} files and {n_links} symlinks to {dst}")
PY

# Ensure cache/pip and cache/conda_pkgs stay empty as instructed
rm -rf "$ROOT/cache/pip"/* "$ROOT/cache/conda_pkgs"/* 2>/dev/null || true

echo "=== ENV BUILD COMPLETE ==="
du -sh "$DEST"
df -h / /mnt/datadisk /dev/shm
