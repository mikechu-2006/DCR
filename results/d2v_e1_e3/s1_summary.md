# E1/E3 implementation — s1 results (ATTR=a20d)

Protocol: H4c s1, 1M pair views, 300k atomic snapshot, model seed 0; ceiling 0.513483; n_strict 3,517,702.

| arm | 1M NLL | 1M captured | 300k NLL | 300k captured |
|---|---:|---:|---:|---:|
| A | 0.58434 | 0.6056 | 0.59764 | 0.5316 |
| C | 0.56989 | 0.6860 | 0.57676 | 0.6478 |
| D | 0.56775 | 0.6980 | 0.57694 | 0.6468 |
| Linear | 0.57837 | 0.6388 | — | — |

## paired deltas (a − b; negative = a better)

| budget | comparison | delta | player CI | chart CI |
|---|---|---:|---|---|
| 1m | C vs A | -0.01445 | [-0.01599, -0.01288] | [-0.02193, -0.00719] |
| 1m | C vs Linear | -0.00848 | [-0.01011, -0.00695] | [-0.01612, -0.00031] |
| 1m | D vs A | -0.01660 | [-0.01816, -0.01495] | [-0.02443, -0.00953] |
| 1m | D vs C | -0.00214 | [-0.00318, -0.00114] | [-0.00766, +0.00320] |
| 1m | D vs Linear | -0.01063 | [-0.01220, -0.00901] | [-0.01931, -0.00315] |
| 300k | C vs A | -0.02088 | [-0.02351, -0.01840] | [-0.03187, -0.01096] |
| 300k | D vs A | -0.02070 | [-0.02285, -0.01857] | [-0.03171, -0.01081] |
| 300k | D vs C | +0.00018 | [-0.00084, +0.00122] | [-0.00528, +0.00567] |

## GPU hours

C 1M run 2.467 GPU-h, D 1M run 2.225 GPU-h (incl. both score passes); A 2.160; pretrain 1.609; Linear 0.644; canary 0.319; track-B 0.792; total 10.216 GPU-h (see gpu_budget.md).

## Notes

- D−C at 1M = −0.00214 (player CI excludes 0, chart CI crosses 0); at 300k ≈ +0.0002. Teacher gain is much smaller than E3 on 8ch (−0.0132) and below the pre-registered −0.005 gate: directionally positive but small.
- C−A = −0.01445 (1M) / −0.02088 (300k): attr backbone + finetune clearly beats 8ch finetune.
- C−Linear = −0.00848 (1M): finetune beats frozen content probe; chart CI barely excludes 0.
- Linear uses full-window extract.py aggregation + train-only linear probe; C/D use 4 random windows + MLP head. Not identical aggregation.
