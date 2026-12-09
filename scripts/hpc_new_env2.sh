#!/usr/bin/env bash
# Continue the new-account environment setup after the Anaconda TOS prompt.
set -euo pipefail
export PATH=/usr/local/bin:/usr/bin:/bin:$PATH
MINI="$HOME/miniconda3"
VENV="$HOME/venvs/dcr"

"$MINI/bin/conda" tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main
"$MINI/bin/conda" tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r

if [ ! -x "$VENV/bin/python" ]; then
  echo "[env] creating python 3.10 env"
  "$MINI/bin/conda" create -y -p "$VENV" python=3.10
fi
echo "[env] python: $("$VENV/bin/python" -V 2>&1)"
"$VENV/bin/pip" install --no-input --index-url https://download.pytorch.org/whl/cu128 torch==2.11.0
"$VENV/bin/pip" install --no-input numpy pandas pyarrow
echo "[env] versions:"
"$VENV/bin/python" - <<'PY'
import torch, numpy, pandas, pyarrow
from torch.nn.attention.flex_attention import flex_attention, create_block_mask
print("torch", torch.__version__, "cuda", torch.version.cuda)
print("numpy", numpy.__version__, "pandas", pandas.__version__, "pyarrow", pyarrow.__version__)
print("flex_attention import OK")
PY
echo "[env] DONE"
