# E1/E3 HPC watch: round2

- finished: Thu Nov 26 06:06:37 PM CST 2026
- sacct: results/d2v_e1_e3/sacct_round2.txt

## pretrain checkpoints
-rw-r--r-- 1 aiaa3111_l01_066 aiaa3111_l01 737M Nov 26 05:43 runs/d2v_e1_e3/h4c/pretrain/a19d/checkpoints/last.pt
-rw-r--r-- 1 aiaa3111_l01_066 aiaa3111_l01 737M Nov 26 05:44 runs/d2v_e1_e3/h4c/pretrain/a20d/checkpoints/last.pt
-rw-r--r-- 1 aiaa3111_l01_066 aiaa3111_l01 737M Nov 26 05:44 runs/d2v_e1_e3/h4c/pretrain/base8/checkpoints/last.pt

## canary
bad_batches.jsonl
checkpoint_manifest.json
config.json
d_test.parquet
d_val.parquet
last.pt
metrics.json
score_smoke
train_log.jsonl
views_2.pt
{
 "task": "teacher",
 "aux": "mean",
 "freeze": "topk",
 "init": "d2v",
 "steps": 3,
 "pair_views": 6,
 "row_views": 12,
 "best_val_nll": Infinity,
 "best_step": -1,
 "n_channels": 19,
 "channel_groups": [
  "base",
  "release",
  "tempo",
  "sv"
 ],
 "align_aux_head": true,
 "teacher_dim": 1,
 "snapshot_pair_views": 2,
 "snapshot": {
  "path": "runs/d2v_e1_e3/canary/views_2.pt",
  "step": 1,
  "pair_views": 2,
  "val_nll": null,
  "sha256": "272a5c20431dedb9f7a91b512e289fac50669adc50953e6a22bb76a90e177343"
 },
 "save_optimizer": false,
 "n_train_charts": 13575,
 "n_val_charts": 1534,
 "n_test_charts": 1362,
 "git_rev": "0158f9c",
 "elapsed_sec": 464.4,
 "bad_batches": 0,
 "bad_loss": 0,
 "bad_grad": 0,
 "checkpoint_export": "runs/d2v_e1_e3/canary/last.pt",
 "checkpoint_export_sha256": "32cdd2053e4a89e31122c8c098d11ca85714dcef18bfc3809b668449f63dfc1c",
 "checkpoint_best": null,
 "checkpoint_last": "runs/d2v_e1_e3/canary/last.pt",

## Track B set-P4 5-seed summaries
/home/mikechu/Documents/Projects/DCR/results/d2v_attr_d_cached/a0d/setp4_5seed/summary.csv
/home/mikechu/Documents/Projects/DCR/results/d2v_attr_d_cached/a17d/setp4_5seed/summary.csv
/home/mikechu/Documents/Projects/DCR/results/d2v_attr_d_cached/a19d/setp4_5seed/summary.csv
/home/mikechu/Documents/Projects/DCR/results/d2v_attr_d_cached/a20d/setp4_5seed/summary.csv
/home/mikechu/Documents/Projects/DCR/results/d2v_attr_d_cached/a20shuf/setp4_5seed/summary.csv
### /home/mikechu/Documents/Projects/DCR/results/d2v_attr_d_cached/a20d/setp4_5seed/summary.csv
protocol,seed,method,signal,nll,pearson,spearman,captured,ceiling_nll,n_maps,n_instances_used
p4,1,CM3P + external 线性,cm3p_linear_extra,0.5632710628271613,0.8023496637161263,0.6505128936904638,0.770073768018397,0.5244930552973883,1925,1153456
p4,2,CM3P + external 线性,cm3p_linear_extra,0.5680241022802736,0.7732841699188728,0.6506519406588592,0.8008933646949394,0.5369177949820898,1935,1195278
p4,3,CM3P + external 线性,cm3p_linear_extra,0.5690627942991592,0.7655371718513062,0.6198777409497485,0.8134019059589782,0.5405972721422928,1936,959703
p4,4,CM3P + external 线性,cm3p_linear_extra,0.5551847999970115,0.8277147243483092,0.6784825781999869,0.813696196124739,0.5235969464308131,1941,1224235
p4,5,CM3P + external 线性,cm3p_linear_extra,0.5665853603862842,0.7704332449385216,0.6431624221384112,0.8057941304583777,0.5360824721068492,1918,1056873
p4,1,CM3P 线性 (λ1e-3),cm3p_linear,0.5755856797588952,0.7779904712920442,0.6104075700337382,0.6970567759195513,0.5244930552973883,1925,1153456
p4,2,CM3P 线性 (λ1e-3),cm3p_linear,0.5761179822905819,0.7651754295854107,0.6349708109935892,0.7490856975241895,0.5369177949820898,1935,1195278
### /home/mikechu/Documents/Projects/DCR/results/d2v_attr_d_cached/a0d/setp4_5seed/summary.csv
protocol,seed,method,signal,nll,pearson,spearman,captured,ceiling_nll,n_maps,n_instances_used
p4,1,CM3P + external 线性,cm3p_linear_extra,0.5924159987455898,0.732455185408125,0.5666318762766777,0.5972072653464756,0.5244767914682866,1925,1153456
p4,2,CM3P + external 线性,cm3p_linear_extra,0.600061646604893,0.7112997299687107,0.5840774178555365,0.5957344868636925,0.536893789145406,1935,1195278
p4,3,CM3P + external 线性,cm3p_linear_extra,0.5938761838457264,0.69834000017353,0.5310255312034807,0.6506495083790093,0.5405750269875297,1936,959703
p4,4,CM3P + external 线性,cm3p_linear_extra,0.578176713088714,0.7587180611612262,0.5896653148588684,0.67806655495254,0.5235908639543011,1941,1224235
p4,5,CM3P + external 线性,cm3p_linear_extra,0.5939139983366587,0.6902371844214685,0.5293107394000465,0.6317321814508521,0.5360660864871609,1918,1056873
p4,1,CM3P 线性 (λ1e-3),cm3p_linear,0.6002278494376243,0.6927803521533179,0.501138544248415,0.5508929671812571,0.5244767914682866,1925,1153456
p4,2,CM3P 线性 (λ1e-3),cm3p_linear,0.6087591857081416,0.6878316050019287,0.5453257070840554,0.5400714447721833,0.536893789145406,1935,1195278
### /home/mikechu/Documents/Projects/DCR/results/d2v_attr_d_cached/a19d/setp4_5seed/summary.csv
protocol,seed,method,signal,nll,pearson,spearman,captured,ceiling_nll,n_maps,n_instances_used
p4,1,CM3P + external 线性,cm3p_linear_extra,0.5701813679268092,0.7990766746947615,0.6485481816322938,0.729030230471065,0.5244767914682866,1925,1153456
p4,2,CM3P + external 线性,cm3p_linear_extra,0.5740515188649977,0.7691043910886435,0.6541432444006295,0.762195691349748,0.536893789145406,1935,1195278
p4,3,CM3P + external 线性,cm3p_linear_extra,0.5714158037244949,0.7638639149570865,0.6321269941995286,0.7978610381066218,0.5405750269875297,1936,959703
p4,4,CM3P + external 线性,cm3p_linear_extra,0.5566994905949627,0.8211695051720544,0.6699157409303086,0.8047337468549403,0.5235908639543011,1941,1224235
p4,5,CM3P + external 线性,cm3p_linear_extra,0.5749097513157712,0.7661851712240358,0.6179750151551477,0.7527158500015806,0.5360660864871609,1918,1056873
p4,1,CM3P 线性 (λ1e-3),cm3p_linear,0.5834947254898231,0.7673056118252857,0.5938323426173894,0.6500990224818597,0.5244767914682866,1925,1153456
p4,2,CM3P 线性 (λ1e-3),cm3p_linear,0.5858679033415019,0.7440530585796875,0.6177069851555738,0.6865724721061072,0.536893789145406,1935,1195278
### /home/mikechu/Documents/Projects/DCR/results/d2v_attr_d_cached/a17d/setp4_5seed/summary.csv
protocol,seed,method,signal,nll,pearson,spearman,captured,ceiling_nll,n_maps,n_instances_used
p4,1,CM3P + external 线性,cm3p_linear_extra,0.5870370451757864,0.7324124127526656,0.5570031894816515,0.629097590606118,0.5244767914682866,1925,1153456
p4,2,CM3P + external 线性,cm3p_linear_extra,0.5878138688747614,0.719370169277344,0.5882999344075386,0.6741185630060038,0.536893789145406,1935,1195278
p4,3,CM3P + external 线性,cm3p_linear_extra,0.5948242886595484,0.7040290421560976,0.5229448838196697,0.6444353677798074,0.5405750269875297,1936,959703
p4,4,CM3P + external 线性,cm3p_linear_extra,0.575017247036018,0.7635110286470415,0.5804685394214906,0.6967002815865311,0.5235908639543011,1941,1224235
p4,5,CM3P + external 线性,cm3p_linear_extra,0.5910345837582989,0.6882993567794383,0.5185879882663815,0.6500629334446321,0.5360660864871609,1918,1056873
p4,1,CM3P 线性 (λ1e-3),cm3p_linear,0.5989216088637253,0.6810499120753969,0.4676455502916452,0.5586373055973451,0.5244767914682866,1925,1153456
p4,2,CM3P 线性 (λ1e-3),cm3p_linear,0.5992588883838261,0.6852712899758702,0.5255161070048584,0.6008720279679184,0.536893789145406,1935,1195278
### /home/mikechu/Documents/Projects/DCR/results/d2v_attr_d_cached/a20shuf/setp4_5seed/summary.csv
protocol,seed,method,signal,nll,pearson,spearman,captured,ceiling_nll,n_maps,n_instances_used
p4,1,CM3P + external 线性,cm3p_linear_extra,0.5657736078962856,0.8072042211998252,0.656888022308583,0.7552354409675266,0.5244930552973883,1925,1153456
p4,2,CM3P + external 线性,cm3p_linear_extra,0.5731742421564399,0.7651532133313037,0.657647974921417,0.767928120306906,0.5369177949820898,1935,1195278
p4,3,CM3P + external 线性,cm3p_linear_extra,0.575684065365047,0.7604648469589073,0.6192994298099278,0.7699979397778904,0.5405972721422928,1936,959703
p4,4,CM3P + external 线性,cm3p_linear_extra,0.554375297881663,0.8178767688762791,0.6773259984561197,0.8184706048391029,0.5235969464308131,1941,1224235
p4,5,CM3P + external 线性,cm3p_linear_extra,0.5708477098063048,0.7750332690093816,0.645036069552053,0.7786565929300566,0.5360824721068492,1918,1056873
p4,1,CM3P 线性 (λ1e-3),cm3p_linear,0.579568062955673,0.7830630048029568,0.6053714358387255,0.6734440525985053,0.5244930552973883,1925,1153456
p4,2,CM3P 线性 (λ1e-3),cm3p_linear,0.5804676970215308,0.7588197787602657,0.6291936248319908,0.7212438500070892,0.5369177949820898,1935,1195278

## a20shuf
/home/mikechu/Documents/Projects/DCR/results/d2v_attr_d_cached/a20shuf/setp4_5seed/logs/p4_s1_linear_extra.log
/home/mikechu/Documents/Projects/DCR/results/d2v_attr_d_cached/a20shuf/setp4_5seed/logs/p4_s1_eval.log
/home/mikechu/Documents/Projects/DCR/results/d2v_attr_d_cached/a20shuf/setp4_5seed/logs/p4_s1_linear.log
/home/mikechu/Documents/Projects/DCR/results/d2v_attr_d_cached/a20shuf/setp4_5seed/logs/p4_s5_eval.log
/home/mikechu/Documents/Projects/DCR/results/d2v_attr_d_cached/a20shuf/setp4_5seed/logs/p4_s2_linear.log
/home/mikechu/Documents/Projects/DCR/results/d2v_attr_d_cached/a20shuf/setp4_5seed/logs/p4_s3_eval.log
/home/mikechu/Documents/Projects/DCR/results/d2v_attr_d_cached/a20shuf/setp4_5seed/logs/p4_s5_linear.log
/home/mikechu/Documents/Projects/DCR/results/d2v_attr_d_cached/a20shuf/setp4_5seed/logs/p4_s4_linear_extra.log
/home/mikechu/Documents/Projects/DCR/results/d2v_attr_d_cached/a20shuf/setp4_5seed/logs/p4_s3_linear.log
/home/mikechu/Documents/Projects/DCR/results/d2v_attr_d_cached/a20shuf/setp4_5seed/logs/p4_s5_linear_extra.log

## job states
14136974|dcr-h4c-linear|COMPLETED|0:0|00:38:38
14136974.batch|batch|COMPLETED|0:0|00:38:38
14136974.extern|extern|COMPLETED|0:0|00:38:38
14136998|dcr-h4c-beh|COMPLETED|0:0|02:28:02
14136998.batch|batch|COMPLETED|0:0|02:28:02
14136998.extern|extern|COMPLETED|0:0|02:28:02
14136999|dcr-h4c-beh|COMPLETED|0:0|02:13:31
14136999.batch|batch|COMPLETED|0:0|02:13:31
14136999.extern|extern|COMPLETED|0:0|02:13:31
14137000|dcr-h4c-eval|TIMEOUT|0:0|00:29:20
14137000.batch|batch|CANCELLED|0:15|00:29:22
14137000.extern|extern|COMPLETED|0:0|00:29:21
14137001|dcr-h4c-eval|CANCELLED by 0|0:0|00:00:00
14137002|dcr-h4c-eval|COMPLETED|0:0|00:28:06
14137002.batch|batch|COMPLETED|0:0|00:28:06
14137002.extern|extern|COMPLETED|0:0|00:28:06
14137003|dcr-h4c-eval|CANCELLED by 0|0:0|00:00:00
