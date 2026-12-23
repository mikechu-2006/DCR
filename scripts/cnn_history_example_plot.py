#!/usr/bin/env python3
"""Generate an offline validation-only comparison of E's pooling and local support.

After cnn_history_examples.py, cnn_history_input_grad.py and cnn_history_coverage.py
(seed 0), run from the repository root with
OMP_NUM_THREADS=2 python scripts/cnn_history_example_plot.py.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.special import expit
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dcr.cnn_history import CNNHistory  # noqa: E402
from dcr.cnn_history_data import _rasterize  # noqa: E402
from scripts.cnn_history_examples import EXP, RUN, incidence, validation  # noqa: E402
from scripts.cnn_history_coverage import GRID, describe, gradient, intervals, roots  # noqa: E402

OUT = ROOT / "docs/plans/2026-12-13_cnn_history_examples.html"
RULES = ("p2_0.1", "p1_0.01", "p2_0.2", "p2_0.3", "p2_0.4")


@torch.no_grad()
def chart_data():
    examples = json.loads((EXP / "examples.json").read_text())
    input_grad = json.loads((EXP / "input_grad.json").read_text())["0"]
    selection = json.loads((EXP / "pool_groups_seed0.json").read_text())
    ids = selection["arms"]["E"]["exclude"]["gain"]["removed"]
    if len(ids) != 5 or ids[0] != 4962170 or list(map(int, examples)) != ids:
        raise ValueError("Unexpected set or ranking of E validation examples")
    if any(f["selected"]["E"] != "p1_0.01" for f in selection["folds"]):
        raise ValueError("The selected pooling rule has changed")

    checkpoint = RUN / "0/joint/E/final.pt"
    pool = EXP / "pool_cpu/0/joint"
    meta = json.loads((pool / "E.json").read_text())
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != meta["checkpoint_sha256"]:
        raise ValueError("E weights disagree with the recorded validation run")
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = CNNHistory("E", 0, state["config"]["query_chunk"]).eval()
    model.load_state_dict(state["model"])

    val = validation(legacy=True)
    checks = pd.read_csv(ROOT / "manifests/report_charts.csv.gz").set_index("beatmap_id").checksum
    table = pd.read_csv(pool / "E.csv", index_col=0).loc[val.ids]
    scores_grid = pd.read_csv(EXP / "coverage_0.csv", index_col=0).loc[val.ids]
    probabilities = {}
    for key in RULES:
        scores = scores_grid[key].to_numpy()
        if key in table:
            np.testing.assert_allclose(scores, table[key], atol=1e-4, rtol=0)
        beta = val.evaluate(scores_grid[key].to_dict())["beta"]
        probabilities[key] = expit(beta * (scores[val.ib] - scores[val.ia]))

    output = []
    for bid in ids:
        idx = val.pos[bid]
        row = examples[str(bid)]
        path = ROOT / "data/osu_cache" / f"{bid}.osu"
        if hashlib.md5(path.read_bytes(), usedforsecurity=False).hexdigest() != checks.at[bid]:
            raise ValueError(f"Wrong chart revision {bid}")
        x, hist, mass = _rasterize(path)
        n = x.shape[-1]
        frames = (n + 19) // 20 * 20
        inputs = [F.pad(torch.as_tensor(a, dtype=torch.float32)[None], (0, size - a.shape[-1]))
                  for a, size in ((x, frames), (hist, frames), (mass, frames // 2))]
        d, details = model(*inputs, torch.tensor([n]), return_details=True)
        r = details["r"][0].numpy()
        p = inputs[2][0].numpy()
        g2 = details["w"][0].numpy()
        start = int(np.convolve(g2, np.ones(50), mode="valid").argmax())
        span = slice(start, start + 50)
        locations = np.flatnonzero(p)
        x, w = r[locations].astype(float), p[locations].astype(float)
        scores = roots(x, w)
        grads, rules = [], []
        for key in RULES:
            power, param = GRID[key]
            root = scores[key]
            np.testing.assert_allclose(root, scores_grid.at[bid, key], rtol=0, atol=1e-4)
            g = gradient(x, w, key, root)
            observed = input_grad[str(bid)][key]
            for field, value in describe(locations, w, g, n).items():
                np.testing.assert_allclose(value, observed[field], atol=1e-6)
            left, right = intervals(2 * locations[g > 0], n)
            np.testing.assert_allclose(np.stack((left, right), axis=1)/100, observed["intervals_s"])
            residual = np.average(np.maximum(0, x-root) ** power, weights=w)
            np.testing.assert_allclose([residual, g.sum()], [param**power, 1.0], atol=1e-7)
            gfull = np.zeros_like(r, dtype=float)
            gfull[locations] = g
            grads.append(gfull)
            label = ("平方" if power == 2 else "线性") + f" {param:g}"
            rules.append(dict(label=label, score=root, pred=incidence(val, idx, probabilities[key]),
                              share=float(gfull[span].sum()), **observed))
        np.testing.assert_allclose(grads[0], g2, atol=1e-6)
        np.testing.assert_allclose(scores["p2_0.1"], d.item(), atol=1e-5)
        g1 = grads[1]
        involved = (val.ia == idx) | (val.ib == idx)
        computed = dict(
            seconds=n / 100, notes=int(p.sum()), pairs=int(involved.sum()),
            start_1s=start / 50, notes_1s=int(p[span].sum()),
            peak_1s_mass=float(g2[span].sum()), linear_mass_same_1s=float(g1[span].sum()),
            max_grad=float(g2.max()), active_tokens=int((g2 > 0).sum()),
            linear_active_tokens=int((g1 > 0).sum()), lower_acc=incidence(val, idx, val.y),
        )
        for name, value in computed.items():
            np.testing.assert_allclose(value, row[name], atol=1e-6, err_msg=f"{bid} {name}")
        for key, rule in zip(("original", "linear"), rules[:2]):
            np.testing.assert_allclose(rule["pred"], row["predicted"][key], atol=1e-6)

        # Export aggregate output per nonempty 20 ms token only. No raw chart,
        # per-lane pattern, individual outcome, account or comparison ID is exported.
        points = [[int(i), round(float(r[i]), 6), *(round(float(g[i]), 9) for g in grads)]
                  for i in locations]
        output.append(dict(title=row["title"], rules=rules, points=points, **computed))
        print(row["title"], [(k, a["n_active"], a["seconds"], a["notes"])
                             for k, a in zip(RULES, rules)], flush=True)
    return output


PAGE = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'">
<title>落点如何影响整谱分数 · DCR</title>
<style>
:root{--ink:#172d39;--muted:#536978;--grid:#dce4e7;--red:#bb4926;--sea:#00776d;--bg:#f4f6f5}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.55 system-ui,"PingFang SC","Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
main{margin:auto;max-width:1270px;padding:30px 32px 20px}
header,.row,.spread,.legend{display:flex;align-items:center;gap:14px}
header,.spread{justify-content:space-between}
header{margin-bottom:21px;flex-wrap:wrap}
.selectors{display:flex;align-items:end;gap:12px;max-width:100%;flex-wrap:wrap}
#method{width:148px;color:var(--sea);border-color:#86b9af}
h1,h2,p{margin:0}h1{font-size:clamp(23px,2.8vw,32px);letter-spacing:.02em;font-weight:680;margin:4px 0}
h2{font-size:16px;font-weight:670}
.eyebrow{font-size:12px;letter-spacing:.09em;color:#435c67;font-weight:640}
.sub,small,.label{color:var(--muted);font-size:13px}.label{display:block;margin-bottom:5px}
select,button{font:inherit;color:inherit;cursor:pointer;border:1px solid #c9d4d8;border-radius:7px;background:white;max-width:100%}
select{width:302px;padding:10px 13px;font-weight:620}
button{padding:5px 11px;font-size:13px;white-space:nowrap}
button[aria-pressed="true"]{background:var(--ink);border-color:var(--ink);color:#fff}
button:hover{border-color:#384f5e}
:focus-visible{outline:3px solid #589ec0;outline-offset:3px}
.grid{display:grid;grid-template-columns:minmax(0,1fr) 314px;gap:15px;align-items:stretch}
article,aside{background:white;border:1px solid var(--grid);border-radius:14px;min-width:0}
article{padding:18px 19px 14px}aside{padding:19px 20px}
.controls{display:flex;gap:5px}
.legend{flex-wrap:wrap;gap:4px 21px;font-size:13px;margin:13px 0 3px}
.legend span{display:flex;align-items:center;gap:6px}
.red{color:var(--red)}.sea{color:var(--sea)}
.rule{display:inline-block;width:22px;border-top:2px solid currentColor}.dashed{border-top-style:dashed}
.dot{background:#8495a4;width:7px;height:7px;border-radius:50%}
.key{display:inline-block;background:#fdf1cf;width:12px;height:12px;border-left:2px solid #dab460}
.area{display:inline-block;background:#d7eee8;width:15px;height:12px;border:1px solid #a6d5ca}
.coverage{margin-top:16px;border-top:1px solid var(--grid);padding-top:12px}
.coverage .spread{gap:6px}
.coverage th:first-child{width:47%}
.coverage th:not(:first-child),.coverage td{width:26.5%;font-size:14px}
.coverage table{margin:8px 0}
.coverage td{font-weight:600}
.coverage th:first-child{font-size:13px}
.coverage .sea{background:#f1faf7}
.coverage td,.coverage th{padding:5px 8px}
#plot{display:block;width:100%;height:414px;touch-action:pan-y;cursor:crosshair}
#plot text{font-size:11.5px;fill:var(--muted)}
#plot .caption{font-size:12px;font-weight:600;fill:var(--ink)}
#readout{display:flex;align-items:baseline;justify-content:space-between;gap:4px 12px;flex-wrap:wrap;padding:9px 12px;border-radius:6px;background:#f1f5f5;font-size:13px}
#readout b{font-size:15px}
.hint{font-size:12px;color:var(--muted);margin-top:8px}
hr{border:0;border-top:1px solid var(--grid);margin:18px 0}
#focusTime{font-size:22px;font-weight:650;margin:6px 0 0;letter-spacing:-.02em}
table{width:100%;border-collapse:collapse;font-size:13px;margin:12px 0 9px}
th,td{text-align:right;padding:4px 0;font-weight:560}
td{font-size:16px;font-weight:640}th:first-child{text-align:left;color:var(--muted);font-weight:460}
tbody tr{border-top:1px solid #e5ebee}
#bars{margin:13px 0}
.bar{display:grid;grid-template-columns:55px 1fr 55px;align-items:center;gap:8px;margin:8px 0;font-size:13px}
.bar b{text-align:right;font-size:15px}
.track{height:10px;border-radius:2px;background:#f1f4f6;position:relative}
.fill{height:100%;background:currentColor;border-radius:2px}
.track:after{position:absolute;left:var(--ref);width:1px;height:18px;top:-4px;background:#263e4a;content:""}
.captionline{font-size:13px;margin:7px 0 0}
details{font-size:13px;color:var(--muted);margin:13px 0 0;padding:10px 0;border-top:1px solid #d5dfe3}
summary{cursor:pointer;font-weight:620;color:var(--ink)}
details p{margin-top:8px}
.note{padding:13px 2px 0;font-size:13px;color:var(--muted)}.note strong{color:var(--ink)}
@media(max-width:960px){
 .grid{grid-template-columns:100%}aside{display:grid;grid-template-columns:1fr 1fr;gap:27px}aside hr{display:none}
 main{padding:22px 20px}
}
@media(max-width:670px){
 header{display:block}header label{display:block;margin-top:13px}select,#method{width:100%}
 .selectors{display:block}.coverage td,.coverage th{padding:5px 2px}
 .coverage th:not(:first-child),.coverage td{font-size:12.5px}
 main{padding:17px 11px}aside{display:block}aside hr{display:block}article,aside{padding:14px 12px}
 .spread{align-items:start;flex-direction:column;gap:9px}
 #plot{height:394px}.legend{gap:3px 13px;font-size:12px}
 #readout{display:grid;grid-template-columns:auto auto;gap:3px 10px}
 .hint{line-height:1.6}
}
</style>
</head>
<body>
<main>
<header>
 <div>
  <div class="eyebrow">DCR　/　历史模型 E　/　种子 0　/　验证集</div>
  <h1>落点如何影响整谱分数</h1>
  <p class="sub">固定同一组网络权重，只改变整谱聚合公式，再分别校准预测概率。</p>
 </div>
 <div class="selectors">
  <label><span class="label">切换谱面</span><select id="choice" aria-label="选择验证谱面"></select></label>
  <label><span class="label">对照聚合</span><select id="method" aria-label="选择对照聚合"></select></label>
 </div>
</header>
<div class="grid">
<article>
 <div class="spread">
  <div><h2>逐落点输出与直接梯度</h2><p id="stats" class="sub"></p></div>
  <div class="controls"><button id="all" aria-pressed="true">全谱</button><button id="peak" aria-pressed="false">放大峰值附近</button></div>
 </div>
 <div class="legend">
  <span><i class="dot"></i>瞬时输出 rᵢ</span>
  <span class="red"><i class="rule"></i>平方 0.1　D = <b id="d2"></b></span>
  <span class="sea"><i class="rule dashed"></i><b id="compareTitle"></b>　D = <b id="d1"></b></span>
  <span><i class="area"></i>对照的局部感受野</span>
 </div>
 <svg id="plot" xmlns="http://www.w3.org/2000/svg" tabindex="0" role="slider"
  aria-label="查看当前窗口中的落点及两种直接梯度，可按左右键逐个移动" aria-valuemin="1"></svg>
 <div id="readout"></div>
 <p class="hint">移动指针或轻触查看落点。聚焦图表后，用 ← → 逐点查看，按 Home 或 End 跳到两端。</p>
 <section class="coverage">
  <div class="spread"><h2>局部 CNN 能看到多少</h2><span class="sub">全谱统计 · 已合并重叠窗口</span></div>
  <table>
   <thead><tr><th>每个位置最多覆盖 5.17 秒</th><th class="red">平方 0.1</th><th class="sea" id="areaTitle"></th></tr></thead>
   <tbody id="support"></tbody>
  </table>
  <p class="hint">浅绿色标示对照聚合所有活跃位置的局部感受野并集。这是局部路径可能影响分数的范围上界。实际输入梯度可能集中在其中一小部分。历史分支另有更早的信息。</p>
 </section>
</article>
<aside>
 <section>
  <h2><span class="key"></span>　原聚合下梯度最集中的 1 秒</h2>
  <div id="focusTime"></div>
  <p class="sub" id="peakNotes"></p>
  <table>
   <thead><tr><th>直接梯度</th><th class="red">原聚合</th><th class="sea">对照</th></tr></thead>
   <tbody>
    <tr><th>这一秒占比</th><td id="share2"></td><td id="share1"></td></tr>
    <tr><th>全谱单点最大值</th><td id="max2"></td><td id="max1"></td></tr>
    <tr><th>全谱非零位置数</th><td id="count2"></td><td id="count1"></td></tr>
   </tbody>
  </table>
  <p class="sub">每种聚合的全谱直接梯度之和为 100%。占比越高，整谱分数对该处输出的小幅变化越敏感。</p>
 </section>
 <hr>
 <section>
  <h2>本谱 ACC 更低的比例</h2>
  <p id="pairs" class="captionline"></p>
  <div id="bars"></div>
  <p id="gap" class="captionline"></p>
  <p class="hint">同一玩家在同一时段内比较两张谱。实际平局计半，预测取平均概率。三行均按记录加权，竖线表示实际比例。</p>
 </section>
</aside>
</div>
<p class="note"><strong>解读范围</strong>　这 5 张谱是在看到验证结果后，按对加权 NLL 改善的贡献挑选的。它们不能代表平均表现。数据只有整谱成绩，无法确定玩家在哪些落点失误。</p>
<details>
 <summary>聚合公式、计数和选择方法</summary>
 <p>每 20 毫秒为一个位置。上图只画有按下事件的位置，同一位置的多押共用一个 rᵢ。rᵢ = dᵢ + sᵢ，已包含历史修正。nᵢ 为该位置的按下数，长按只计头。两条横线标出各自的整谱分数 D，分数越高表示模型认为谱面越难。</p>
 <p>聚合名称中的数字是参数 a。平方聚合求解 ∑ nᵢ max(rᵢ − D, 0)² / ∑ nᵢ = a²。原模型取 a = 0.1。线性聚合把幂次改为 1，右侧改成 a。直接梯度 ∂D/∂rᵢ 在平方聚合中正比于 nᵢ max(rᵢ − D, 0)，在线性聚合中，超过阈值时正比于 nᵢ，低于或等于阈值时取零。两条梯度图共用纵轴刻度。放大时保留全谱归一化的结果。</p>
 <p>黄色区间按 20 毫秒步长搜索原平方聚合下直接梯度总和最大的一秒，并列时取最早的一段。两种聚合都在这一秒内统计。由于卷积和记忆会传播影响，这个量不能直接表示删掉该段后分数会下降多少。</p>
 <p>每个直接梯度非零的位置向前后各延伸 258 个 10 毫秒输入帧，并截到谱面边界。计数时合并重叠窗口，按落点的中心帧统计并集内按键数。局部输入梯度由整谱分数对每帧 20 维输入求导，再取每帧的欧氏范数。从谱首起每秒分组，末尾不足一秒也计一组。将各组的范数之和从大到小累加到全谱的 90%，统计所需组数。入选的秒可以不连续。</p>
 <p>谱面排序依据验证集内按玩家账号五折交叉拟合的损失改善。图中概率另用完整验证集分别拟合正尺度，再计算涉及本谱的加权平均。每对权重为 2/(n−1)，n 是该玩家时段内可比的谱面数。模型输出在 CPU 上按 FP32 复算。</p>
</details>
</main>
<script id="series" type="application/json">__POINT_DATA__</script>
<script>
"use strict";
const $=id=>document.getElementById(id);
const series=JSON.parse($("series").textContent), plot=$("plot");
const fmt=n=>n.toLocaleString("en-US");
const pct=(x,d=1)=>Math.abs(x-1)<1e-7?"100%":x===0?"0%":(100*x).toFixed(d)+"%";
const red="#bb4926", sea="#00776d";
let row, baseRule, compare, zoom=false, displayed=[], selected, width, left, right, lo, hi, sy;
const cx=t=>left+(t-lo)/(hi-lo)*(right-left);
const time=a=>a[0]/50;
const line=(x,y,X,Y,c,w=1,dash="")=>
 '<line x1="'+x+'" y1="'+y+'" x2="'+X+'" y2="'+Y+'" stroke="'+c+'" stroke-width="'+w+'" stroke-dasharray="'+dash+'"/>';
const text=(x,y,s,anchor="start",cls="")=>
 '<text x="'+x+'" y="'+y+'" text-anchor="'+anchor+'" class="'+cls+'">'+s+'</text>';
const dot=(x,y,r,color,extra="")=>
 '<circle cx="'+x+'" cy="'+y+'" r="'+r+'" fill="'+color+'" '+extra+'/>';
function updateSelection(i){
 selected=Math.max(0,Math.min(i,displayed.length-1));
 const point=displayed[selected], x=cx(time(point)), y=sy(point[1]);
 $("cursor").innerHTML=line(x,22,x,372,"#385364",1.1,"3,3")+
  dot(x,y,5,"white",'stroke="#172d39" stroke-width="1.5"')+dot(x,y,2,"#172d39");
 const parts=[[time(point).toFixed(2)+" 秒",""],["rᵢ",point[1].toFixed(3)],
              [baseRule.label,pct(point[2],2),"red"],[compare.label,pct(point[3],2),"sea"]];
 $("readout").innerHTML=parts.map(([s,v,c])=>'<span class="'+(c||"")+'">'+s+' <b>'+v+'</b></span>').join("");
 plot.setAttribute("aria-valuenow",selected+1);
 plot.setAttribute("aria-valuetext",$("readout").innerText);
}
function draw(){
 const start=row.start_1s;
 lo=zoom?Math.max(0,start-2.5):0;
 hi=zoom?Math.min(row.seconds,start+3.5):row.seconds;
 displayed=row.points.filter(p=>time(p)>=lo && time(p)<hi);
 width=plot.getBoundingClientRect().width;
 left=45;right=width-13;
 plot.setAttribute("viewBox","0 0 "+width+" 408");
 plot.setAttribute("preserveAspectRatio","none");
 plot.setAttribute("aria-valuemax",displayed.length);
 const values=row.points.map(p=>p[1]);
 const low=Math.floor(Math.min(...values,baseRule.score,compare.score)), top=Math.ceil(Math.max(...values));
 const tick=Math.max(1,Math.ceil((top-low)/5));
 const bottom=Math.floor(low/tick)*tick, high=Math.ceil(top/tick)*tick;
 sy=r=>23+155*(high-r)/(high-bottom);
 let svg="";
 for(const [a,b] of compare.intervals_s){
  if(a>=hi || b<=lo)continue;
  const x=cx(Math.max(a,lo)), end=cx(Math.min(b,hi));
  svg+='<rect x="'+x+'" y="18" width="'+(end-x)+'" height="354" fill="#e1f4ee"/>';
 }
 svg+='<rect x="'+cx(start)+'" y="18" width="'+Math.max(1,cx(start+1)-cx(start))+'" height="354" fill="#fdf1cf"/>';
 svg+=text(left,13,"瞬时输出 rᵢ","start","caption");
 for(let y=bottom;y<=high;y+=tick){
  svg+=line(left,sy(y),right,sy(y),"#dce4e7")+text(left-8,sy(y)+4,y,"end");
 }
 for(const p of displayed){
  const fill=p[2]>0?red:p[3]>0?sea:"#8598a9";
  const radius=p[2]+p[3]>0?3.25:zoom?2.55:1.6;
  svg+=dot(cx(time(p)),sy(p[1]),radius,fill,p[2]+p[3]>0?"":'fill-opacity=".68"');
 }
 svg+=line(left,sy(baseRule.score),right,sy(baseRule.score),red,1.55)+line(left,sy(compare.score),right,sy(compare.score),sea,1.7,"5,4");
 const maxGrad=Math.max(...row.points.flatMap(p=>[p[2],p[3]]));
 const cap=[.05,.1,.2,.4,.6,.8,1].find(k=>k>=maxGrad-1e-7);
 for(const [idx,base,color,title] of [[2,277,red,baseRule.label+" 直接梯度"],[3,372,sea,compare.label+" 直接梯度"]]){
  svg+=text(left,base-72,title,"start","caption");
  for(const t of [0,.5,1]){
   const y=base-57*t, label=t===0?"0":Number((100*cap*t).toFixed(1))+"%";
   svg+=line(left,y,right,y,"#dce4e7")+text(left-8,y+4,label,"end");
  }
  for(const p of displayed){
   if(!p[idx])continue;
   const x=cx(time(p)),y=base-57*p[idx]/cap;
   svg+=line(x,base,x,y,color,zoom?3:1.8)+dot(x,y,zoom?3:2.4,color);
  }
 }
 const step=[.5,1,2,5,10,15,20,30,40,60,90,120,180].find(k=>k>=(hi-lo)*53/(right-left));
 for(let t=Math.ceil(lo/step)*step;t<hi;t+=step){
  const x=cx(t);
  if(x<right-14)svg+=text(x,392,t,"middle");
 }
 svg+=text(right,405,"时间（秒）","end");
 plot.innerHTML=svg+'<g id="cursor"></g>';
 const peak=displayed.filter(p=>p[0]>=Math.round(start*50)&&p[0]<Math.round(start*50)+50)
                     .reduce((a,b)=>b[2]>a[2]?b:a);
 updateSelection(displayed.indexOf(peak));
 $("all").setAttribute("aria-pressed",!zoom);
 $("peak").setAttribute("aria-pressed",zoom);
}
function change(){
 const src=series[Number($("choice").value)], k=Number($("method").value);
 baseRule=src.rules[0];compare=src.rules[k];
 row={...src,points:src.points.map(p=>[p[0],p[1],p[2],p[k+2]])};
 $("stats").textContent=row.seconds.toFixed(2)+" 秒 · "+fmt(row.notes)+" 个音符 · "+fmt(row.points.length)+" 个落点位置";
 $("d2").textContent=baseRule.score.toFixed(3); $("d1").textContent=compare.score.toFixed(3);
 $("compareTitle").textContent=$("areaTitle").textContent=compare.label;
 const fields=[
  ["直接梯度非零位置",r=>fmt(r.n_active)+" 个"],
  ["感受野并集",r=>r.seconds.toFixed(2)+" 秒 · "+r.segments+" 段"],
  ["占全谱时长",r=>pct(r.time_share)],
  ["覆盖的按键起点",r=>fmt(r.notes)+" · "+pct(r.note_share)],
  ["累计 90% 局部输入梯度所需的 1 秒组",r=>r.top90_one_second_bins+" 组"]
 ];
 $("support").innerHTML=fields.map(([s,f])=>'<tr><th>'+s+'</th><td class="red">'+f(baseRule)+
  '</td><td class="sea">'+f(compare)+'</td></tr>').join("");
 $("focusTime").textContent=row.start_1s.toFixed(2)+"–"+(row.start_1s+1).toFixed(2)+" 秒";
 $("peakNotes").textContent="区间内共 "+row.notes_1s+" 个音符";
 $("share2").textContent=pct(row.peak_1s_mass);
 $("share1").textContent=pct(compare.share);
 $("max2").textContent=pct(row.max_grad);
 $("max1").textContent=pct(compare.max_grad);
 $("count2").textContent=row.active_tokens;
 $("count1").textContent=compare.n_active;
 $("pairs").textContent="涉及本谱的 "+fmt(row.pairs)+" 次玩家内比较";
 const actual=row.lower_acc, p2=baseRule.pred, p1=compare.pred;
 $("bars").style.setProperty("--ref",(100*actual)+"%");
 $("bars").innerHTML=[["实际",actual,""],["原聚合",p2,"red"],["对照",p1,"sea"]].map(([s,v,c])=>
  '<div class="bar '+c+'"><span>'+s+'</span><div class="track"><div class="fill" style="width:'+
  (v*100)+'%"></div></div><b>'+pct(v)+'</b></div>').join("");
 $("gap").textContent="原聚合与对照的绝对偏差分别为 "+(100*Math.abs(p2-actual)).toFixed(1)+
  " 和 "+(100*Math.abs(p1-actual)).toFixed(1)+" 个百分点。";
 draw();
}
function pointAt(evt){
 const t=lo+(evt.clientX-plot.getBoundingClientRect().left-left)/(right-left)*(hi-lo);
 let a=0,b=displayed.length-1;
 while(a<b){let m=(a+b)>>1;if(time(displayed[m])<t)a=m+1;else b=m}
 if(a && Math.abs(time(displayed[a-1])-t)<Math.abs(time(displayed[a])-t))a--;
 updateSelection(a);
}
series.forEach((row,i)=>$("choice").add(new Option(row.title,i)));
series[0].rules.slice(1).forEach((rule,i)=>$("method").add(new Option(rule.label,i+1)));
$("method").onchange=change;
$("choice").onchange=change;
$("all").onclick=()=>{zoom=false;draw()};
$("peak").onclick=()=>{zoom=true;draw()};
plot.onpointermove=plot.onpointerdown=pointAt;
plot.onkeydown=e=>{
 const m={ArrowLeft:selected-1,ArrowRight:selected+1,Home:0,End:displayed.length-1};
 if(Object.hasOwn(m,e.key)){e.preventDefault();updateSelection(m[e.key])}
};
window.addEventListener("resize",draw);
change();
</script>
</body>
</html>
"""


if __name__ == "__main__":
    torch.set_num_threads(2)
    data = json.dumps(chart_data(), ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    OUT.write_text(PAGE.replace("__POINT_DATA__", data.replace("<", r"\u003c")), encoding="utf-8")
    print(OUT)
