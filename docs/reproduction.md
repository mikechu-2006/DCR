# Reproduce the DCR main results

Run the following commands from the repository root in an activated Python 3.11 virtual environment. Both commands print the seven rows from §5.3 of the [report](../Report.pdf).

## 1. CPU evaluation

```bash
python -m pip install -r requirements.txt
OPENBLAS_NUM_THREADS=2 python scripts/reproduce_report.py --output runs/report-cpu/metrics.json
```

This uses the bundled chart predictions and ordinal evaluation records in [results/report](../results/report/). It refits the Bradley–Terry feature weights and positive probability scale on validation and evaluates them on test. No model weights, score dumps or GPU are needed. Add `--ablations` to include the matched-window results and bootstrap intervals in the JSON.

## 2. Forward pass from checkpoints

Install the same requirements, a CUDA-enabled PyTorch build and the Hugging Face CLI. This example uses the Linux CUDA 12.4 wheel. Use a PyTorch build that matches your machine.

```bash
python -m pip install -r requirements.txt huggingface_hub
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124

hf download mikechu2006/DCR-beta \
  --revision 2ef95691f0cfd86919a96720a865fc631f439223 \
  --include 'manifest.json' 'ft16/*' 'ft60-selected/*' \
  --local-dir runs/DCR-beta

OPENBLAS_NUM_THREADS=2 python scripts/reproduce_forward.py \
  --bundle runs/DCR-beta --osu-dir data/osu_cache --fetch-charts \
  --device cuda --out-dir runs/report-forward
```

The downloaded branches each have one encoder and five independently fitted heads. The forward program verifies the checkpoint hashes and scores all windows of the 1,450 validation charts and 1,357 test charts from their `.osu` bodies. It replaces the two bundled DCR predictions with its own, combines the scales, refits the metadata and probability weights on validation and computes the test metrics. The comparison methods and metadata come from the bundled chart table.

The program writes the two branch predictions, the combined input table and `metrics.json` into the output directory. The JSON includes the maximum absolute difference between each regenerated branch and the bundled reference scores. Floating-point results can vary with the PyTorch build and device. Lower `--batch-windows` if GPU memory is limited. `--device cpu` also works with CPU PyTorch, with a much longer runtime.

### Chart files and revisions

Use an existing cache of `<beatmap_id>.osu` files or pass `--fetch-charts` to download missing files from osu!. The benchmark pins chart versions by checksum. If files are unavailable or the current revision differs, the program lists them in `unresolved_charts.csv`. Pass an existing dated `*_osu_files.tar.bz2` file with `--chart-archive` to recover matching chart bodies. The flag can be repeated for multiple archives. [Official osu! data index](https://data.ppy.sh/).
