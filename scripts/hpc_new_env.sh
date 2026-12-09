#!/usr/bin/env bash
# One-off environment setup on the new HPC account (dsaa2012_056).
# System python is 3.8, which is too old for torch 2.11, so install a private
# python 3.10 venv from miniconda and the cu128 torch build that the A6000 uses.
set -euo pipefail
export PATH=/usr/local/bin:/usr/bin:/bin:/opt/slurm/bin:$PATH
ROOT="$HOME"
VENV="$ROOT/venvs/dcr"
MINI="$ROOT/miniconda3"
SH="/tmp/miniconda_${USER}.sh"

if [ ! -x "$VENV/bin/python" ]; then
  if [ ! -x "$MINI/bin/conda" ]; then
    echo "[env] downloading miniconda"
    /usr/bin/python3 - <<'PY'
import urllib.request
url = "https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh"
urllib.request.urlretrieve(url, "/tmp/miniconda.sh")
print("[env] downloaded")
PY
    bash /tmp/miniconda.sh -b -p "$MINI"
  fi
  echo "[env] creating python 3.10 venv at $VENV"
  "$MINI/bin/conda" create -y -p "$VENV" python=3.10 >/dev/null
fi

echo "[env] python: $("$VENV/bin/python" -V 2>&1)"
if ! "$VENV/bin/python" -c "import torch" >/dev/null 2>&1; then
  echo "[env] installing torch 2.11.0+cu128"
  "$VENV/bin/pip" install --no-input --index-url https://download.pytorch.org/whl/cu128 torch==2.11.0
fi
echo "[env] installing numpy/pandas/pyarrow"
"$VENV/bin/pip" install --no-input numpy pandas pyarrow
echo "[env] versions:"
"$VENV/bin/python" - <<'PY'
import torch, numpy, pandas, pyarrow
print("torch", torch.__version__, "cuda", torch.version.cuda,
      "flex", hasattr(torch.nn.attention, "flex_attention"))
print("numpy", numpy.__version__, "pandas", pandas.__version__,
      "pyarrow", pyarrow.__version__)
PY
echo "[env] DONE"
