"""Standalone plot of relative sampling weights and exact training masses."""

from pathlib import Path
import json
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.cnn_sv35_combo92_gap import OUT  # noqa: E402

HTML = """<!doctype html>
<html lang="zh-Hans"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Combo92 · 分差与抽样</title>
<style>
*{box-sizing:border-box}body{background:#f4f4ef;color:#162d32;font:16px/1.55 system-ui,sans-serif;margin:0}
main{max-width:980px;margin:auto;padding:36px 18px}h1,h2,p{margin:0 0 14px}h1{font-size:clamp(26px,4vw,36px)}h2{font-size:18px}
small,.muted{color:#546665}small{letter-spacing:1px}button{background:white;color:#183336;cursor:pointer;border:1px solid #cad6d2;border-radius:30px;padding:9px 15px;margin:0 7px 5px 0;font:inherit}
button[aria-pressed=true]{background:#135d58;color:white}section{margin:16px 0;background:white;border:1px solid #dce3df;padding:20px;border-radius:14px}
svg{display:block;width:100%;max-height:300px;overflow:visible;font:15px system-ui;fill:#39565a}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(145px,1fr));gap:16px}.num{font-size:27px;line-height:1.3;color:#11635a;font-weight:650}
strong{color:#12665a}.marker{display:inline-block;width:12px;height:12px;margin:0 5px 0 14px;border-radius:2px}
#formula{font:15px/1.7 monospace;overflow-wrap:anywhere}#bars{display:grid;gap:13px}.row{display:grid;grid-template-columns:76px 1fr 72px;align-items:center;font-variant-numeric:tabular-nums}
.row div div{height:10px;margin:2px 0;border-radius:2px}.row b{text-align:right;font-size:14px}
</style>
<main><small>DCR　/　COMBO92　/　训练集</small><h1>分差如何改变抽样权重？</h1>
<p>按冻结 HA50 三网的平均难度计算分差 g。下方用全部 6,745,181 对训练比较计算，数据只来自训练集。</p>
<div id="choices"></div>
<section><h2>每对比较的相对偏好 r(g)</h2><div id="formula"></div>
<svg viewBox="0 0 800 250" id="plot" role="img" aria-label="横轴是谱面难度分差，纵轴是归一化前的相对偏好"></svg>
<p class="muted" id="read"></p>
<label>查看分差 <input type="range" min="0" max="8" step="0.05" value="3" id="gap" style="vertical-align:middle;width:65%"></label></section>
<section><h2>归一化后的损失权重占比</h2>
<p><span class="marker" style="background:#cfdad9"></span>原分布<span class="marker" style="background:#13766b"></span>当前方案</p>
<div id="bars"></div><hr style="margin:24px 0;border:0;border-top:1px solid #ddd"><div class="grid" id="output"></div></section>
<p class="muted">先把原始比较权重乘以 r(g)，再按总量归一化。组内不同分差共享一次谱面前向，因此实际出现比例和损失权重会有差异。临界跨线要求两端均在 95.5% 至 97.5%，且恰有一端达 96.5%。只有原分布和温和双端进入本轮训练。</p></main>
<script>
const data=__DATA__
const labels={base:"原分布",far:"只降远端",gentle:"温和双端",both:"加强双端"}
const elem=id=>document.getElementById(id), pct=v=>(v*100).toFixed(2)+"%"
let arm="gentle"
const names=["0 – 0.5","0.5 – 1","1 – 2","2 – 3","3 – 4","4 – 6","≥ 6"]
function pref(g){
 const f=.25+.75/(1+(g/3)**4)
 return arm==="base"?1:arm==="far"?f:Math.max(.25,f*(1-(arm==="gentle"?.3:.6)*Math.exp(-((g/(arm==="gentle"?.5:.75))**2))))
}
function draw(){
 const g=+elem("gap").value, a=data.exact[arm], m=a.share.mass, original=data.exact.base.share.mass
 for(const b of elem("choices").children)b.setAttribute("aria-pressed",b.value===arm)
 let fn="0.25 + 0.75 / (1 + (g/3)⁴)"
 if(arm==="base")fn="1"
 else if(arm!=="far")fn="max(0.25, ("+fn+") × (1 − "+(arm==="gentle"?"0.3 exp(−(g/0.5)²)":"0.6 exp(−(g/0.75)²)") + "))"
 elem("formula").textContent="r(g) = "+fn
 const X=t=>48+t*91, Y=v=>213-186*v
 let svg=""
 for(let k=0;k<=4;k++){let y=Y(k/4);svg+='<path d="M48 '+y+'h728" stroke="#dbe4e2"/><text x="0" y="'+(y+5)+'">'+(k/4).toFixed(2)+'</text>'}
 for(let k=0;k<=8;k++)svg+='<text x="'+X(k)+'" y="238" text-anchor="middle">'+k+'</text>'
 let d=Array.from({length:401},(_,i)=>X(i/50)+","+Y(pref(i/50))).join(" ")
 elem("plot").innerHTML=svg+'<polyline points="'+d+'" stroke="#13766b" stroke-width="4" fill="none"/><path d="M'+X(g)+' 213V'+Y(pref(g))+'" stroke="#b45129" stroke-dasharray="4 3"/><circle cx="'+X(g)+'" cy="'+Y(pref(g))+'" r="6" fill="#b45129"/>'
 elem("read").textContent="g = "+g.toFixed(2)+"　偏好 "+pref(g).toFixed(3)+"　归一化后为原权重的 "+(pref(g)/a.normalizer).toFixed(2)+" 倍"
 elem("bars").innerHTML=m.map((v,k)=>'<div class="row"><span>'+names[k]+'</span><div><div style="width:'+original[k]*250+'%;background:#cfdad9"></div><div style="width:'+v*250+'%;background:#13766b"></div></div><b>'+pct(v)+'</b></div>').join("")
 elem("output").innerHTML=[["1 至不足 3 分",m[2]+m[3]],["至少 3 分",m[4]+m[5]+m[6]],["96.5% 跨线",a.all.dan],["临界跨线",a.all.near]].map(([k,v])=>'<div><div class="muted">'+k+'</div><div class="num">'+pct(v)+'</div></div>').join("")
}
for(let key of Object.keys(labels)){let b=document.createElement("button");b.textContent=labels[key];b.value=key;b.onclick=()=>{arm=key;draw()};elem("choices").appendChild(b)}
elem("gap").oninput=draw
draw()
</script></html>"""


if __name__ == "__main__":
    path = Path(__file__).resolve().parents[1] / "docs/figures/cnn_sv35_combo92_gap.html"
    summary = json.loads(OUT.read_text())
    path.write_text(HTML.replace("__DATA__", json.dumps({"exact": summary["exact"]}, separators=(",", ":"))))
