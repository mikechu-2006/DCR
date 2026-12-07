# GPU-hour budget (E1/E3 implementation plan)

1 GPU per job; hours = sacct Elapsed.

| job | label | phase | elapsed h |
|---|---|---|---:|
| 14132121 | h4c_pretrain_base8_a19d_a20d | H4c pretrain | 1.609 |
| 14132122 | h4c_canary | canary | 0.319 |
| 14132127 | h4c_behaviour_A | H4c s1 behaviour | 2.160 |
| 14132124 | a20shuf_train | track B attr | 0.678 |
| 14132125 | a20shuf_extract | track B attr | 0.114 |
| 14136974 | h4c_linear_a20d | linear | 0.644 |
| 14136998 | h4c_behaviour_C | H4c s1 behaviour | 2.467 |
| 14136999 | h4c_behaviour_D | H4c s1 behaviour | 2.225 |

| phase | GPU-h |
|---|---:|
| H4c pretrain | 1.609 |
| H4c s1 behaviour | 6.852 |
| canary | 0.319 |
| linear | 0.644 |
| track B attr | 0.792 |
| **total** | **10.216** |

Pending/cancelled jobs contribute 0 until they run.
Re-run scripts/hpc_gpu_budget.sh after new jobs finish.
