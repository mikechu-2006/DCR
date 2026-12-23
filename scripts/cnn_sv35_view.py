"""Build the offline SV35 duration comparison after all 15 endpoints are scored."""

from __future__ import annotations

import csv
import hashlib
import json
from math import isclose
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs/cnn_p4_sv35/length"
OUTPUT = ROOT / "docs/plans/2026-12-17_cnn_sv35_length.html"
ARMS = ["M", "L", "XL", "H60", "R60"]
REFERENCES = ["DCR", "Sunny"]
GROUPS = ("SS", "SM", "SL", "MM", "ML", "LL", "all")
STEPS = ("original", "kept", "reweighted", "both_legacy_sv35", "current", "excluded")


def difference(row, left, right, seeds):
    """Return signed estimates for either orientation of a saved contrast."""
    key = f"{left}-{right}"
    reverse = key not in row["delta"]
    if reverse:
        key = f"{right}-{left}"
    sign = -1 if reverse else 1
    delta = sign * row["delta"][key]
    if not isclose(delta, row["nll"][left] - row["nll"][right], abs_tol=1e-12):
        raise ValueError(f"Incorrect contrast {key}")
    low, high = row["ci95"][key]
    loo = row["loo"][key]
    if not low <= high:
        raise ValueError(f"Incorrect interval for {key}")
    seed_gaps = [sign * x for x in row["seed_gaps"].get(key, [])]
    if left in ARMS or right in ARMS:
        if len(seed_gaps) != len(seeds) or not isclose(
            sum(seed_gaps) / len(seeds), delta, abs_tol=1e-12
        ):
            raise ValueError(f"Incomplete or inconsistent matched seeds for {key}")
    return dict(
        delta=delta,
        ci=[-high, -low] if reverse else [low, high],
        seeds=seed_gaps,
        loo=[-loo["max"], -loo["min"]] if reverse else [loo["min"], loo["max"]],
    )


def aggregate(*, references_only=False):
    """Keep only chart-pair aggregates. The reference preview is for local UI checks."""
    folder = RUN / "analysis"
    if references_only:
        folder /= "references"
    analysis = json.loads((folder / "summary.json").read_bytes())
    raw = (RUN / "reference/summary.json").read_bytes()
    reference = json.loads(raw)
    if hashlib.sha256(raw).hexdigest() != analysis["inputs_sha256"]["reference/summary.json"]:
        raise ValueError("Run scripts/cnn_sv35_length.py again after updating the references")
    if (
        reference["protocol"] != "cnn_p4_fixed180_a995_s1_sv35"
        or analysis["protocol"] != reference["protocol"]
        or analysis["primary"] != "full"
        or analysis["arms"] != ([] if references_only else ARMS)
        or analysis["references"] != REFERENCES
        or analysis["seeds"] != [0, 1, 2]
        or analysis["bootstrap"]["draws"] != 2000
    ):
        raise ValueError("Expected a complete SV35 duration comparison with paired intervals")
    models = analysis["arms"] + REFERENCES
    out = dict(models=models, seeds=analysis["seeds"])
    for mode in ("full", "dan"):
        ds = analysis[mode]
        rows = []
        for k in GROUPS:
            row = ds["groups"][k]
            comparison = reference[mode]["comparison"][k]
            if comparison["current"]["pairs"] != row["pairs"]:
                raise ValueError(f"Reference coverage changed for {mode}/{k}")
            for model in REFERENCES:
                if not isclose(
                    comparison["current"]["nll"][model], row["nll"][model], rel_tol=0, abs_tol=1e-12
                ):
                    raise ValueError(f"Inconsistent reference for {mode}/{k}/{model}")
            rows.append(
                dict(
                    pairs=row["pairs"],
                    share=row["share"],
                    nll={name: row["nll"][name] for name in models},
                    gaps={
                        f"{a}-{b}": difference(row, a, b, analysis["seeds"])
                        for a in models
                        for b in models
                        if a != b
                    },
                    sunny=[
                        {**comparison[s]["nll"], "pairs": comparison[s]["pairs"]} for s in STEPS
                    ],
                )
            )
        if (
            sum(r["pairs"] for r in rows[:-1]) != rows[-1]["pairs"]
            or rows[-1]["pairs"] != ds["test"]["pairs"]
            or not isclose(sum(r["share"] for r in rows[:-1]), 1.0, abs_tol=1e-12)
        ):
            raise ValueError(f"Duration groups do not partition {mode}")
        out[mode] = dict(
            rows=rows, accounts=ds["test"]["comparable_accounts"], charts=ds["test"]["charts"]
        )
    oracle = RUN / "oracle/weights.csv"
    fusion = RUN / "fusion/dcr.csv"
    if not references_only and oracle.exists() and fusion.exists():
        with oracle.open() as stream:
            weights = {(x["group"], x["weighting"]): x for x in csv.DictReader(stream)}
        with fusion.open() as stream:
            mix = {x["group"]: x for x in csv.DictReader(stream) if x["mode"] == "fixed_half"}
        checks = []
        for group, actual in zip(GROUPS, out["full"]["rows"], strict=True):
            anchor = weights[group, "record"]
            if (int(anchor["pairs"]) != actual["pairs"]
                    or int(mix[group]["pairs"]) != actual["pairs"]
                    or any(not isclose(float(anchor[k]), actual["nll"][k], abs_tol=1e-12)
                           for k in models)):
                raise ValueError(f"Outdated SV35 diagnostics for {group}")
            checks.append(dict(
                oracle=float(anchor["global_record_oracle"]),
                mix=[float(mix[group][k]) for k in ("H60x3", "combined", "delta")],
                weighted={kind: {k: float(weights[group, kind][k]) for k in models}
                          for kind in ("record", "group_record", "chart", "pair")},
            ))
        out["checks"] = checks
    return out


PAGE = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
<title>按谱面时长比较难度模型 · P4 SV35</title>
<style>
:root{--ink:#142d37;--quiet:#47636e;--rule:#d5e1e4;--good:#00685c;--warm:#9e4119;--pale:#eef4f5}
*{box-sizing:border-box}
body{margin:0;background:#f5f7f7;color:var(--ink);font:15px/1.6 system-ui,"PingFang SC","Microsoft YaHei",sans-serif}
main{width:min(1180px,100%);margin:auto;padding:34px 24px 55px}
header{margin:0 0 20px;border-top:4px solid var(--good);padding-top:16px}
h1,h2,p{margin:0}h1{font-size:clamp(23px,3vw,33px);line-height:1.3;letter-spacing:-.4px;margin:7px 0}
h2{font-size:19px}p{color:var(--quiet)}small{font-size:13px;color:var(--good);font-weight:700;letter-spacing:1px}
section{background:white;border:1px solid var(--rule);border-radius:14px;padding:22px 24px;margin:14px 0}
.row{display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:10px;margin-bottom:12px}
.controls{display:grid;grid-template-columns:1fr 1fr 42px 1fr;gap:12px;align-items:end}
label{display:block;min-width:0;font-weight:650;font-size:14px}
select,button{font:inherit;color:inherit;cursor:pointer;border:1px solid #9cb0b8;background:white;border-radius:7px;min-height:43px}
select{font-size:16px;max-width:100%;padding:6px 10px}
label select{width:100%;display:block;margin-top:5px}
button{font-size:20px}button:hover,button:focus{background:var(--pale)}
:focus-visible{outline:3px solid #238e82;outline-offset:3px}
#summary{font-weight:700;font-size:17px;display:flex;align-items:center;flex-wrap:wrap;gap:5px 14px;margin:16px 0 9px;font-variant-numeric:tabular-nums}
#summary span{font-size:14px;color:var(--quiet);font-weight:500}
.wrap{overflow-x:auto;max-width:100%}
table{border-collapse:separate;border-spacing:0;width:100%;white-space:nowrap;font:14px/1.5 system-ui,sans-serif;font-variant-numeric:tabular-nums}
td,th{padding:10px 9px;border-bottom:1px solid #e5ebed;text-align:right;background:#fff}
th{font-size:14px;font-weight:600}
thead th{color:var(--quiet);background:#f3f6f7}
tr>:first-child{text-align:left;position:sticky;left:0;z-index:1;border-right:1px solid #e1e8ea}
tbody tr:last-child>*{border-bottom:none;background:#eaf1f3;font-weight:700}
tbody tr:hover>*{background:#f4f7fa}
tbody td.best,tbody tr:hover td.best{background:#daf2e9;color:#00564a;font-weight:750}
td.ref,th.ref{box-shadow:inset 0 0 0 1px #b9cfd6}
.minus{color:var(--good)}.plus{color:var(--warm)}
.note,.hint{font-size:13px;line-height:1.65;color:var(--quiet);margin:10px 0 0}
.hint{display:none}
.pair{border-bottom:1px solid #e5ebed}
.pair:last-child{background:#eaf1f3;font-weight:700;border:none}
.pair,.axis{display:grid;align-items:center;grid-template-columns:64px minmax(120px,1fr) 85px 189px;gap:18px;padding:10px 8px;font-size:14px;font-variant-numeric:tabular-nums}
.axis{font-size:13px;color:var(--quiet);padding:0 8px 5px}
.axis div{display:flex;justify-content:space-between}
.pair>span:nth-child(n+3),.axis>span:nth-child(n+3){text-align:right}
.track{height:18px;background:linear-gradient(90deg,#edf7f3 50%,#fcf3ed 50%);position:relative}
.track::before{content:"";position:absolute;left:50%;height:100%;border-left:1px solid #647b83}
.whisker,.point{position:absolute;top:50%;background:currentColor}
.whisker{height:2px;transform:translateY(-50%)}
.point{height:10px;width:10px;transform:translate(-50%,-50%);border-radius:50%}
.point.zero{background:#fff;border:2px solid currentColor}
details{margin-top:16px}summary{cursor:pointer;font-weight:650;color:var(--ink);padding:4px 0}
details p{margin:9px 0;font-size:14px}
#sunNote{padding:12px 14px;margin:12px 0;background:#f0f5f6;border-radius:7px;font-size:14px}
@media(max-width:900px){.hint{display:block}main{padding:21px 12px 40px}section{padding:16px}}
@media(max-width:640px){
main{padding:16px 9px 32px}section{padding:14px 12px;border-radius:10px}
.controls{grid-template-columns:1fr 42px 1fr;gap:8px}
.controls label:first-child{grid-column:1/-1}h2{font-size:17px}
select{padding:5px}th,td{padding:9px 7px;font-size:13px}
.pair,.axis{grid-template-columns:auto 1fr auto;gap:6px;padding:9px 3px;font-size:13px}
.pair>span:nth-child(3){grid-area:1/2}.pair>span:nth-child(4){grid-area:1/3;font-size:12px}
.track{grid-column:1/-1;height:14px}
.axis div{grid-column:1/-1}.axis>span{display:none}
#summary{font-size:16px}#summary span{width:100%}
}
@media print{body{background:white}main{width:auto;padding:0}section{break-inside:avoid;padding:9px}.hint,button{display:none}
th,td{font-size:11px;padding:5px}.wrap{overflow:visible}}
</style>
</head>
<body><main>
<header><small>DCR　/　P4 · SV35　/　2026.12.17</small>
<h1>按谱面时长比较难度模型</h1>
<p>短谱 ≤ 120 秒，中谱 &gt; 120 且 ≤ 240 秒，长谱 &gt; 240 秒。每对包含两张谱，按完整的 100 Hz 输入时长分到六个互斥组。</p>
</header>
<section>
<div class="controls">
<label>比较口径<select id="mode"><option value="full">全部比较</option><option value="dan">96.5% 段位比较</option></select></label>
<label>模型<select id="left"></select></label>
<button type="button" id="swap" aria-label="交换模型与参照" title="交换模型与参照">⇄</button>
<label>参照<select id="right"></select></label>
</div>
<div id="summary" aria-live="polite"></div>
<p id="counts" class="note"></p>
</section>
<section>
<div class="row"><h2>分时长损失</h2>
<select id="display" aria-label="表格显示方式"><option value="value">NLL</option><option value="gap">相对参照的 Δ NLL</option></select></div>
<div class="wrap" tabindex="0"><table aria-label="各模型在六个时长组的损失"><thead id="head"></thead><tbody id="body"></tbody></table></div>
<p class="hint">可横向滑动查看其余列。</p>
<p class="note" id="tableNote"></p>
</section>
<section id="oracleSection" hidden>
<div class="row"><h2>离逐谱 Oracle 还有多远</h2><label>查看模型 <select id="oracleModel"></select></label></div>
<p class="note">在全量测试比较上为每张谱拟合一个自由常数，沿用同一套常数分组。只有合计行代表此目标下的乐观下界。Oracle 使用了测试标签，不参与排名。</p>
<div class="wrap" tabindex="0"><table aria-label="模型与逐谱 Oracle"><thead id="oracleHead"></thead><tbody id="oracleBody"></tbody></table></div>
<p class="note">右侧三列检验两种分数能否互补。H60 三种子先平均预测分数，再按验证集校准。将它与独立校准的 DCR 各取一半，对比仅用三种子 H60 的结果。Δ 小于零表示混合后更好。</p>
<details><summary>切换权重，观察热门谱的影响</summary>
<div class="row"><label>权重 <select id="weighting">
<option value="record">全量记录等权（主表）</option><option value="group_record">每组内记录等权</option>
<option value="chart">组内谱面等权</option><option value="pair">组内比较对等权</option>
</select></label></div>
<div class="wrap" tabindex="0"><table aria-label="权重敏感性"><thead id="weightHead"></thead><tbody id="weightBody"></tbody></table></div>
<p class="note">所有选项都保留全部合格谱、原预测和验证尺度。组内记录等权先对每条记录在该组的对手取平均。谱面等权先对一张谱涉及的所有比较取平均，再平均各谱。分组重算的各行不能按主表权重直接加总。</p>
</details>
</section>
<section>
<div class="row"><h2 id="contrast"></h2></div>
<div class="axis"><span>时长</span><div><span class="minus" id="lower"></span><span class="plus" id="higher"></span></div><span>Δ NLL</span><span>95% 配对区间</span></div>
<div id="plot"></div>
<p class="note">点表示模型减参照的 NLL，水平线是 95% 配对区间，空心点表示区间包含零。中央竖线为零，所有行共用同一刻度。每次切换模型后横轴随区间调整。</p>
<p class="note">每组按基础账号配对重采样 2,000 次，同一账号的各个时段一起抽取。区间固定了谱面池、校准尺度和训练结果，未校正多组比较。</p>
<details open id="seedDetails"><summary id="seedHeading"></summary>
<div class="wrap" tabindex="0"><table aria-label="各训练种子与谱面集敏感性"><thead id="seedHead"></thead><tbody id="seedBody"></tbody></table></div>
<p class="note" id="seedNote"></p></details>
</section>
<section>
<div class="row"><h2>过滤极端变速对 Sunny 的影响</h2>
<select id="sunGroup" aria-label="Sunny 时长组"></select></div>
<p id="sunNote"></p>
<div class="wrap" tabindex="0"><table aria-label="Sunny 的过滤与校准对照">
<thead><tr><th scope="col">评测步骤</th><th scope="col">比较对</th><th scope="col">Sunny</th><th scope="col">DCR</th><th scope="col">Sunny − DCR</th></tr></thead>
<tbody id="sunBody"></tbody></table></div>
<p class="note">前三行固定原验证集校准尺度，依次观察删谱和重算权重的变化。第四行两者都改用按 SV35 过滤的原验证集校准。最后一行 Sunny 改用 P4 SV35 验证集，DCR 沿用第四行。各行都保留模型原有评分。</p>
</section>
<section><h2>读表说明</h2>
<p class="note">同一玩家在固定的 180 天时段内，每张谱取留存的最佳平滑准度。筛谱后剩 n 张，每对权重为 2/(n−1)。段位比较只保留恰好一张达到 96.5% 的对，沿用全量权重。每个模型分别按相应口径在验证集校准，测试分组沿用同一尺度。</p>
<p class="note">SV35 按音符统计按下前一秒内是否发生明显变速，覆盖率达到 35% 时排除整谱。保留集仍包含部分变速，表内损失保留实际测量值。该测试集是已分析过的原测试集的子集。</p>
<p class="note" id="cnnNote">M、L、XL 是感受野约 16、60、120 秒的纯 CNN。H60 和 R60 在 CNN 中插入双向注意力，R60 还直连包括节拍和 Kiai 在内的 18 路原谱信息。五组都在 SV35 数据上从头训练，不输入 SV，OD 只进入读出头。每个种子独立校准，取三个种子的损失均值。</p>
<p class="note">DCR 保留原有含 SV 的 16 秒和 60 秒微调末步分数，各尺度先平均五个读出头，再按原验证集均值归一化后取均方根。未重训 DCR。模型间训练集、输入和读出方式存在差异，无法仅靠这张表区分各因素的贡献。</p>
</section>
</main>
<script>
"use strict";
const data=__DCR_SUMMARY__;
const $=id=>document.getElementById(id);
const names=["短 × 短","短 × 中","短 × 长","中 × 中","中 × 长","长 × 长","合计"];
const stages=["原测试集","保留对 · 旧权重","重算权重","共同验证集校准","本次校准"];
const models=data.models;
const num=x=>x.toLocaleString("en-US"), nll=x=>x.toFixed(5), pct=x=>(x*100).toFixed(2)+"%";
const fmt=x=>(x>0?"+":x<0?"−":"")+nll(Math.abs(x));
const tone=x=>x<0?"minus":x>0?"plus":"";
const range=r=>"["+fmt(r[0])+", "+fmt(r[1])+"]";
const header=labels=>"<tr>"+labels.map(k=>'<th scope="col">'+k+'</th>').join("")+"</tr>";
const cell=x=>'<td class="'+tone(x)+'">'+fmt(x)+'</td>';
let left=models.includes("H60")?"H60":"Sunny",right="DCR";
for(const id of ["left","right"]){
  for(const k of models) $(id).add(new Option(k==="DCR"?"DCR 双尺度":k,k));
}
names.forEach((n,i)=>$("sunGroup").add(new Option(n,String(i))));
if(data.checks){
  for(const k of models)$("oracleModel").add(new Option(k,k));
  $("oracleModel").value="H60";
  $("oracleModel").onchange=$("weighting").onchange=diagnostics;
}
function diagnostics(){
  const model=$("oracleModel").value,kind=$("weighting").value;
  $("oracleHead").innerHTML=header(["时长",model,"Oracle","距 Oracle","H60 三种子集成","与 DCR 等权","混合 Δ"]);
  $("weightHead").innerHTML=header(["时长",...models]);
  $("oracleBody").innerHTML=data.checks.map((r,i)=>{
    const score=data.full.rows[i].nll[model], [base,combined,diff]=r.mix;
    return '<tr><th scope="row">'+names[i]+'</th>'+[score,r.oracle,score-r.oracle,base,combined].map(v=>"<td>"+nll(v)+"</td>").join("")+cell(diff)+"</tr>";
  }).join("");
  $("weightBody").innerHTML=data.checks.map((r,i)=>{
    const score=r.weighted[kind],best=Math.min(...Object.values(score));
    return '<tr><th scope="row">'+names[i]+'</th>'+models.map(k=>'<td class="'+(score[k]===best?"best":"")+'">'+nll(score[k])+"</td>").join("")+"</tr>";
  }).join("");
}
$("sunGroup").value="6";
$("cnnNote").hidden=!models.includes("H60");

function table(rows){
  const relative=$("display").value==="gap";
  $("head").innerHTML=header(["时长","比较对","权重占比",...models.map(k=>k+(k===right?" *":""))]);
  $("body").innerHTML=rows.map((r,i)=>{
    const best=Math.min(...models.map(k=>r.nll[k]));
    const cells=models.map(k=>{
      const value=r.nll[k],diff=value-r.nll[right];
      const cls=[value===best?"best":"",k===right?"ref":"",relative?tone(diff):""].join(" ");
      return '<td class="'+cls+'">'+(relative?(k===right?"—":fmt(diff)):nll(value))+'</td>';
    });
    return '<tr><th scope="row">'+names[i]+'</th><td>'+num(r.pairs)+'</td><td>'+pct(r.share)+'</td>'+cells.join("")+'</tr>';
  }).join("");
  $("tableNote").textContent="同一行内越低越好，浅绿色标出最低值，* 标记参照 "+right+"。"+
    (relative?"每列显示该模型减 "+right+" 的损失差。":"")+
    "权重占比按当前口径的全部比较计算。不同组的对手组成不同，不能直接按纵向 NLL 判断难度。";
}
function plot(rows){
  const pair=left+"-"+right,gaps=rows.map(r=>r.gaps[pair]);
  const span=Math.max(1e-8,...gaps.flatMap(g=>[g.delta,...g.ci].map(Math.abs)));
  const position=x=>50+x*47/span;
  $("contrast").textContent=left+" − "+right+" 的分组差异";
  $("lower").textContent="← "+left+" 更低";
  $("higher").textContent=right+" 更低 →";
  $("plot").innerHTML=gaps.map((g,i)=>{
    const [lo,hi]=g.ci;
    const line='<i class="whisker" style="left:'+position(lo)+'%;width:'+(position(hi)-position(lo))+'%"></i>';
    const pt='<i class="point '+(lo<=0&&hi>=0?"zero":"")+'" style="left:'+position(g.delta)+'%"></i>';
    return '<div class="pair"><span>'+names[i]+'</span><div aria-hidden="true" class="track '+tone(g.delta)+'">'+
      line+pt+'</div><span class="'+tone(g.delta)+'">'+fmt(g.delta)+'</span><span>'+range(g.ci)+'</span></div>';
  }).join("");
  const seeded=gaps[0].seeds.length>0;
  $("seedHeading").textContent=seeded?"训练种子与谱面集敏感性":"谱面集敏感性";
  $("seedHead").innerHTML=header(["时长",...(seeded?data.seeds.map(i=>"种子 "+i):[]),"逐一剔除谱面集后的差值范围"]);
  $("seedBody").innerHTML=gaps.map((g,i)=>'<tr><th scope="row">'+names[i]+'</th>'+
    g.seeds.map(cell).join("")+"<td>"+range(g.loo)+"</td></tr>").join("");
  $("seedNote").textContent=(seeded?"种子列为 "+left+" − "+right+"。CNN 之间按相同种子配对，DCR 和 Sunny 保持固定评分。":
    "DCR 和 Sunny 均使用固定评分。")+"最后一列每次去掉涉及一个谱面集的所有比较，保持其余权重与校准不变，列出最小至最大差值。";
}
function sunny(rows){
  const stagesData=rows[Number($("sunGroup").value)].sunny;
  const [old,kept,,,now,excluded]=stagesData;
  $("sunNote").textContent="Sunny 的 NLL 从 "+nll(old.Sunny)+" 变为 "+nll(now.Sunny)+
    "。只筛谱、保持原权重与校准时为 "+nll(kept.Sunny)+"。被剔除的 "+num(excluded.pairs)+
    " 对中，Sunny 的 NLL 为 "+nll(excluded.Sunny)+"，DCR 为 "+nll(excluded.DCR)+"。";
  $("sunBody").innerHTML=stages.map((name,i)=>{
    const r=stagesData[i];
    return '<tr><th scope="row">'+name+'</th><td>'+num(r.pairs)+'</td><td>'+nll(r.Sunny)+'</td><td>'+
      nll(r.DCR)+'</td>'+cell(r.Sunny-r.DCR)+'</tr>';
  }).join("");
}
function render(){
  $("left").value=left;$("right").value=right;
  const mode=$("mode").value,ds=data[mode],rows=ds.rows,last=rows[6],g=last.gaps[left+"-"+right];
  $("oracleSection").hidden=!data.checks||mode!=="full";
  if(!$("oracleSection").hidden)diagnostics();
  $("summary").innerHTML=left+" − "+right+' <b class="'+tone(g.delta)+'">Δ NLL '+fmt(g.delta)+
    "</b> <span>95% 配对区间 "+range(g.ci)+"</span>";
  $("counts").textContent=(mode==="full"?"全量":"段位")+" · "+num(last.pairs)+" 对比较 · "+
    num(ds.accounts)+" 个可比较账号 · 测试集共 "+num(ds.charts)+" 张谱";
  table(rows);plot(rows);sunny(rows);
}
$("swap").onclick=()=>{[left,right]=[right,left];render();};
$("left").onchange=()=>{if($("left").value===right)right=left;left=$("left").value;render();};
$("right").onchange=()=>{if($("right").value===left)left=right;right=$("right").value;render();};
for(const id of ["mode","display","sunGroup"])$(id).onchange=render;
render();
</script>
</body></html>
"""


def render(*, references_only=False):
    data = json.dumps(
        aggregate(references_only=references_only), separators=(",", ":"), allow_nan=False
    )
    return PAGE.replace("__DCR_SUMMARY__", data.replace("<", r"\u003c"))


if __name__ == "__main__":
    OUTPUT.write_text(render(), encoding="utf-8")
    print(OUTPUT)
