"""Compare a shorter S512-L segment limit with the saved 420-second readout."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from eval_full_chart_length import Comparisons, changed_charts, merge_embeddings, paired_summary, read_manifest
from fit_full_chart_length_readouts import Head, TokenBank, full_scores


def read_scores(directory, column):
    scores = pd.read_parquet(directory / "test_scores.parquet").set_index("beatmap_id")
    return scores[column]


def beta_at(directory, column):
    metrics = json.loads((directory / "refit.json").read_text())
    return float(metrics["heads"][column]["beta"])


def fixed_scores(args, meta, reference):
    changed = meta.index[changed_charts(meta)].to_numpy()
    ids, old, new, *_ = merge_embeddings(args.v2_emb, args.patch, "test", changed)
    if set(ids) != set(reference.index):
        raise ValueError("420-second score chart IDs differ from the embeddings")
    rows = pd.Index(ids).get_indexer(changed)
    with np.load(args.reference / "linear.npz") as params:
        w, mu, sd = params["weights"], params["mu"], params["sd"]
    direction = torch.as_tensor(w / sd, dtype=torch.float32, device=args.device)
    head = Head("token_weight").to(args.device)
    head.load_state_dict(torch.load(args.reference / "token_weight.pt", map_location=args.device,
                                   weights_only=True))
    head.eval()

    def score(embeddings, policy):
        emb = embeddings[rows]
        z = (emb - mu) / sd
        base = torch.as_tensor(z @ w, dtype=torch.float32, device=args.device)
        bank = TokenBank({"test": meta}, {"test": changed},
                         args.tokens, args.patch, policy, args.device)
        r = torch.as_tensor(emb, dtype=torch.float32, device=args.device)
        has_token = r.norm(dim=1) > 0
        if not torch.any(has_token) or float((r * bank.anchor).sum(dim=1)[has_token].min()) < 0.995:
            raise ValueError(f"{policy} token states do not match judgement-pooled chart vectors")
        return full_scores(head, 0, len(changed), None, None, base, bank, direction)

    reconstructed = score(old, "split")
    err = float(np.max(np.abs(reconstructed - reference.loc[changed].to_numpy())))
    np.testing.assert_allclose(reconstructed, reference.loc[changed], rtol=2e-5, atol=2e-5)
    result = reference.copy()
    result.loc[changed] = score(new, "continuous")
    return result, err


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("fixed", "refit"), required=True)
    p.add_argument("--cap", type=int, choices=(60, 210), required=True)
    p.add_argument("--reference-cap", type=int, choices=(210, 420), default=420)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--candidate-manifest", type=Path, required=True)
    p.add_argument("--split-table", type=Path, required=True)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--v2-emb", type=Path)
    p.add_argument("--tokens", type=Path)
    p.add_argument("--patch", type=Path)
    p.add_argument("--candidate-refit", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="cpu")
    a = p.parse_args()
    if a.mode == "fixed" and not all((a.v2_emb, a.tokens, a.patch)):
        p.error("fixed evaluation requires --v2-emb, --tokens, and --patch")
    if a.mode == "refit" and a.candidate_refit is None:
        p.error("refit evaluation requires --candidate-refit")

    meta = read_manifest(a.manifest, a.candidate_manifest)["test"]
    rows = pd.read_parquet(a.split_table)
    rows = rows.loc[rows.split == "test"]
    reference = read_scores(a.reference, "token_weight").sort_index()
    comps = Comparisons.build(rows, reference.index.to_numpy())
    result = {"cap_seconds": a.cap, "reference_cap_seconds": a.reference_cap,
              "changed_test_charts": int(changed_charts(meta).sum())}
    a.out.mkdir(parents=True, exist_ok=True)
    if a.mode == "fixed":
        new, reproduction = fixed_scores(a, meta, reference)
        beta = beta_at(a.reference, "token_weight")
        result.update(beta=beta, reference_score_max_error=reproduction,
                      token_weight=paired_summary(comps, meta, reference.to_numpy(),
                                                  new.to_numpy(), beta, beta))
        pd.DataFrame({"beatmap_id": reference.index, "v2_420": reference.to_numpy(),
                      "candidate": new.to_numpy()}).to_parquet(a.out / "fixed_scores.parquet", index=False)
    else:
        for head in ("linear", "token_weight"):
            old = read_scores(a.reference, head).sort_index()
            new = read_scores(a.candidate_refit, head).sort_index()
            if not old.index.equals(reference.index) or not old.index.equals(new.index):
                raise ValueError("refitted models have different score coverage")
            result[head] = paired_summary(comps, meta, old.to_numpy(), new.to_numpy(),
                                          beta_at(a.reference, head), beta_at(a.candidate_refit, head))
    (a.out / f"{a.mode}.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
