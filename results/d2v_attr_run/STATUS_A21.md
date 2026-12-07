# a21d


## Analysis (2026-11-26, local CPU probe)

set-P4 seed 1 (cached split, 5,204 charts / 1,159,146 comparisons):

| arm | channels | masked loss | NLL linear | NLL +ext | vs a0d | vs a20d |
|---|---:|---:|---:|---:|---:|---:|
| a0d  | 8  | 0.0588 | 0.60023 | 0.59242 | - | +0.02464/+0.02915 |
| a17d | 17 | 0.0263 | 0.59892 | 0.58704 | -0.00131/-0.00538 | +0.02334/+0.02377 |
| a20d | 20 | 0.0352 | 0.57558 | 0.56327 | -0.02464/-0.02915 | - |
| a21d (a20d + hs_presence) | 21 | 0.0295 | 0.58390 | 0.56814 | -0.01633/-0.02428 | +0.00832/+0.00487 |

C3 mapper top-1 (same 5,462-chart set): a0d 0.1340, a17d 0.1447,
a20d 0.1532, a21d 0.1553 (+0.0021 vs a20d, i.e. slightly MORE mapper
fingerprint while the rank metric got worse).
C4: hs_any_ext_frac R2 0.9765 (a20d 0.287) -> the presence channel is strongly
encoded, yet adds no difficulty signal.

Bottom line: a single "hitsound exists" channel does not buy difficulty rank
gain; it adds a small amount of mapper/style fingerprint. Not a leakage fix.
