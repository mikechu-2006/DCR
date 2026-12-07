# fixed180 D retrain + D_ext5 pipeline

- last poll: 2026-12-03 16:04:24 CST
- remote state: DONE
- local pulled: .tmp_shared/f180/pulled
- d_scores: results/unified/fixed180_a995_s1/d_scores

## pipeline log tail
[f180-v2] start Thu Dec  3 13:21:55 CST 2026
judgement-weighted chart pooling; teacher signature reused
[f180-v2] teacher signature present
[f180-v2] train done Thu Dec  3 15:56:53 CST 2026
[f180-v2] score300k done Thu Dec  3 16:03:23 CST 2026
[f180-v2] ALL DONE Thu Dec  3 16:03:23 CST 2026

## train log tail
 "bad_loss": 0,
 "bad_grad": 0,
 "checkpoint_export": "runs/d2v_e1_e3/h4c/fixed180_a995/train/D/s1/last.pt",
 "checkpoint_export_sha256": "5072a920cfa1e282389936456e45ba73c96ecc8dfb6257a150546bd891175369",
 "checkpoint_best": null,
 "checkpoint_last": "runs/d2v_e1_e3/h4c/fixed180_a995/train/D/s1/last.pt",
 "eval_max_windows": 24,
 "eval_batch_charts": 8,
 "events_qa": null
}
