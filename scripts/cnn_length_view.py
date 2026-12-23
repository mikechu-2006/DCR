"""Render the locked duration comparison as an offline, outcome-free aggregate table."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs/cnn_p4/rf15/length_test"
OUTPUT = ROOT / "docs/plans/2026-12-16_cnn_length_test.html"
KEYS = ("SS", "SM", "SL", "MM", "ML", "LL", "all")
MODELS = ("M", "L", "XL", "H60", "DCR", "T16", "T60", "DCR250", "H60avg")


def aggregate():
    summary, patterns = (json.loads((RUN / (f+".json")).read_text()) for f in ("summary", "patterns"))
    output = {}
    for mode in ("dan", "full"):
        for sv in ("all", "regular", "frequent"):
            rows = []
            for k in KEYS:
                if sv == "all":
                    row = summary[mode]["groups"][k]
                else:
                    row = patterns[mode]["groups"][("" if k == "all" else k+"_")+sv]
                rows.append({"pairs": row["pairs"], "share": row["share"],
                             "nll": {a: round(row["nll"][a], 9) for a in MODELS}})
            assert sum(a["pairs"] for a in rows[:-1]) == rows[-1]["pairs"]
            output[mode+sv] = rows
    return output


PAGE = """<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>DCR · 谱面长度与变速</title>
<style>
*{box-sizing:border-box}body{font:15px/1.65 system-ui,"Microsoft YaHei",sans-serif;margin:0;color:#162c3e;background:#f3f6f6}
main{max-width:1150px;padding:36px 22px 60px;margin:auto}header{border-top:4px solid #116860;padding-top:20px}
header small{letter-spacing:2px;color:#116860;font-weight:700}h1{font-size:clamp(25px,4vw,37px);margin:.35em 0}h2{font-size:19px;margin:0 0 12px}
p{margin:5px 0 14px;color:#425863}section{background:white;border-radius:13px;padding:20px 22px;margin:15px 0;border:1px solid #dce5e8}
.controls{display:flex;gap:13px;flex-wrap:wrap;align-items:flex-end}label{font-weight:600;flex:1;min-width:188px}
select{display:block;margin-top:5px;width:100%;font-size:15px;background:#fff;color:#10273b;border:1px solid #9aafb6;border-radius:6px;padding:9px 8px}
.wrap{overflow-x:auto}table{width:100%;border-collapse:collapse;white-space:nowrap;font-variant-numeric:tabular-nums;font-size:14px}
th,td{padding:10px;text-align:right;border-bottom:1px solid #e0e9ea}th{font-weight:600}th:first-child,td:first-child{text-align:left}
thead{color:#516975}tbody tr:last-child{background:#f0f5f6;font-weight:700}td.best{font-weight:750;color:#046657;background:#e1f4ee}
#badge{font-size:17px;font-weight:650;margin:20px 0 10px}.negative{color:#046657}.positive{color:#a03f19}
.viz{display:grid;grid-template-columns:74px minmax(100px,1fr) 85px;gap:10px;align-items:center;padding:6px 0}
.viz b{text-align:right;font-variant-numeric:tabular-nums}.track{position:relative;height:17px;background:linear-gradient(90deg,#ecf7f3 50%,#fcf2ed 50%)}
.track:before{content:"";position:absolute;left:50%;top:-4px;bottom:-4px;width:1px;background:#78909b}.track i{position:absolute;top:2px;height:13px}
.note{font-size:13px;color:#506572;margin-top:11px}.axis{display:flex;justify-content:space-between;gap:5px;margin:0 95px 0 84px;font-size:13px}
@media(max-width:630px){main{padding:17px 10px}section{padding:13px}th,td{padding:9px 7px}.axis{margin:0}.viz{grid-template-columns:56px 1fr 68px;gap:6px;font-size:13px}}
</style>
<main>
<header><small>FIXED180　/　共同外测　·　2026.12.16</small>
<h1>按谱面长度和变速频率比较难度模型</h1>
<p>短谱 ≤ 120 秒，中谱 &gt; 120 且 ≤ 240 秒，长谱 &gt; 240 秒。时长取 100 Hz 输入的完整时间轴。每次比较包含两张谱，六组互斥。</p></header>
<section>
<div class="controls">
<label>比较口径<select id="metric"><option value="dan">96.5% 段位 · 恰一张达标</option><option value="full">全部成绩对</option></select></label>
<label>变速频率<select id="sv"><option value="all">所有谱面</option><option value="regular">两张均低于 1 次/秒</option><option value="frequent">至少一张 ≥ 1 次/秒</option></select></label>
<label>差值左项<select id="left"></select></label><label>差值右项<select id="right"></select></label>
</div>
<div id="badge" aria-live="polite"></div>
<div class="axis"><span class="negative" id="lower"></span><span class="positive" id="higher"></span></div>
<div id="plot"></div>
<div class="note">条长表示两者的 NLL 差值。每次切换后横轴依最大绝对差调整。SV 频率按输入中的有效滚速变化脉冲数除以全谱秒数计算。</div>
</section>
<section><h2>五个模型的 record NLL</h2>
<div class="wrap"><table><thead><tr><th>时长组合</th><th>比较对</th><th>权重占比</th><th>M</th><th>L</th><th>XL</th><th>H60</th><th>DCR</th><th id="gap"></th></tr></thead><tbody id="body"></tbody></table></div>
<p class="note">绿色底色标出行内最低值。权重占比相对当前口径的全部比较，筛选后保留原权重。表末差值使用上方选择的两个模型。小幅差值的方向可能对单个谱面集敏感。</p>
</section>
<section><h2>如何解读</h2>
<p>M、L、XL 使用相同参数量的纯 CNN，理论感受野约 16、60、120 秒。H60 在卷积中间插入 60 秒范围的双向注意力模块。四组均输入 OD，分别校准后取三个训练种子的损失均值。</p>
<p>DCR 使用 16 秒和 60 秒的 300k 行为微调末步，每种尺度先平均五个读出头，再用原验证集均值归一化并取均方根。未叠加谱面元数据或外部评分。可在上方切换到单尺度、60 秒 250k 版本或 H60 三种子分数平均。</p>
<p>所有校准均来自各自验证集。先按玩家时段构对并加权，再按口径与分组过滤。在同一行横向比较模型。纵向差异也反映组内成绩对的难易程度。SV 分组为探索性分析。</p>
</section></main>
<script>
const data=__TABLE__;
const names={M:"M",L:"L",XL:"XL",H60:"H60",DCR:"DCR 双尺度",T16:"DCR 16 秒",T60:"DCR 60 秒",DCR250:"DCR 双尺度 · 250k",H60avg:"H60 分数平均"};
const labels=["短 × 短","短 × 中","短 × 长","中 × 中","中 × 长","长 × 长","合计"];
const el=k=>document.getElementById(k),fmt=n=>(n>0?"+":"")+n.toFixed(5),pct=v=>(100*v).toFixed(2)+"%";
for(const id of ["left","right"]){el(id).innerHTML=Object.entries(names).map(([key,v])=>'<option value="'+key+'">'+v+'</option>').join("")}
el("left").value="H60";el("right").value="DCR";
function render(){
const rows=data[el("metric").value+el("sv").value],A=el("left").value,B=el("right").value;
const diff=rows.map(r=>r.nll[A]-r.nll[B]),span=Math.max(.00001,...diff.map(Math.abs));
el("badge").textContent=names[A]+" − "+names[B]+"　"+fmt(diff[6])+"　·　"+rows[6].pairs.toLocaleString("en-US")+" 对";
el("lower").textContent="← "+names[A]+" 更低";el("higher").textContent=names[B]+" 更低 →";
el("gap").textContent=A+" − "+B;
el("plot").innerHTML=diff.slice(0,6).map((v,i)=>{
const width=Math.abs(v)*49/span;
return '<div class="viz"><span>'+labels[i]+'</span><div class="track"><i style="left:'+(v<0?50-width:50)+'%;width:'+width+'%;background:'+(v<0?"#137c6f":"#c76136")+'"></i></div><b class="'+(v<0?"negative":"positive")+'">'+fmt(v)+'</b></div>'}).join("");
el("body").innerHTML=rows.map((r,i)=>{
const arr=["M","L","XL","H60","DCR"].map(k=>r.nll[k]);
return '<tr><th>'+labels[i]+'</th><td>'+r.pairs.toLocaleString("en-US")+'</td><td>'+pct(r.share)+'</td>'+arr.map(n=>'<td class="'+(n==Math.min(...arr)?"best":"")+'">'+n.toFixed(5)+'</td>').join("")+'<td>'+fmt(diff[i])+'</td></tr>'}).join("");
}
for(const id of ["metric","sv","left","right"])el(id).addEventListener("change",render);
render();
</script></html>"""


if __name__ == "__main__":
    OUTPUT.write_text(PAGE.replace("__TABLE__", json.dumps(aggregate(), allow_nan=False, separators=(",", ":"))))
