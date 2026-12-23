"""Render the two train-only cross-player summaries as a standalone chart."""

from pathlib import Path
import json

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs/cnn_p4_sv35/player_oracle"
OUT = ROOT / "docs/figures/cnn_sv35_player_oracle.html"
HTML = """<!doctype html><html lang="zh"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>同谱换玩家 · Oracle 反转率</title>
<style>
body{font:16px/1.55 system-ui,sans-serif;color:#192c40;margin:32px auto;padding:0 16px;max-width:1160px;background:#f7f9fb}
h1{font-size:1.65em;margin-bottom:4px} h2{font-size:1.1em;margin:0} p,small{color:#42586e}
main{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,500px),1fr));gap:15px}
section{background:white;border-radius:10px;border:1px solid #dae1e7;padding:15px}
select{font:inherit;border:1px solid #becbd6;padding:6px;border-radius:6px;margin:0 12px 8px 0}
.legend{display:flex;flex-wrap:wrap;gap:14px;margin:12px 0;font-weight:600}
svg{display:block;width:100%}table{width:100%;border-collapse:collapse;font:13px/1.8 system-ui;font-variant-numeric:tabular-nums}
td,th{text-align:right;border-bottom:1px solid #eef1f5}td:first-child,th:first-child{text-align:left}
</style>
<h1>同谱换玩家，反转率随分差怎样变化？</h1>
<p>仅用训练集。每个账号计分一次，拟合谱面参数、校准曲线、计分分别使用三批账号。纵轴用对数刻度显示反转率，横轴为分差区间。</p>
<select id="model" aria-label="谱面参数"><option value="d">逐谱难度 d</option><option value="du">逐谱难度 d 与尺度 u</option></select>
<select id="subset" aria-label="谱面支持度"><option value="all">两谱均有拟合账号</option><option value="dense">两谱各 ≥30 个拟合账号</option></select>
<div class="legend" id="legend"></div><main id="charts"></main>
<p>表中单位均为百分比。占比按所选子集的 record 权重计算。横轴采用校准前的绝对分差，启用 u 时先除以两谱尺度的均方根。各点是对应区间内的加权均值。不同面板和参数设置的分差单位可能不同，不能逐点等同。无记录或反转率为零的点不绘制。</p>
<script>
const data=__DATA__;
const styles={actual:['实测','#142638'],bt:['纯 sigmoid','#007679'],fixed:['固定 1.5%','#af4932'],floor:['拟合下限','#7756af'],sat:['饱和','#936400']};
const keys=Object.keys(styles), el=id=>document.getElementById(id);
const pct=v=>v===null?'—':(100*v).toFixed(2);
el('legend').innerHTML=keys.map(k=>`<span style="color:${styles[k][1]}">● ${styles[k][0]}</span>`).join('');
function panel(name){
 const rows=data[name][el('model').value+'_'+el('subset').value];
 const x=i=>62+i*55, y=v=>24-Math.log10(v)*69;
 const range=i=>rows[i].lo+(i===8?'+':'–'+rows[i+1].lo);
 let s='<svg viewBox="0 0 540 345" font-size="12" fill="#455b6d">';
 for(const v of [.5,.2,.1,.05,.02,.01,.005,.002,.001,.0005,.0002,.0001]){
  s+=`<path d="M44 ${y(v)}H527" stroke="#e6ebef"/><text x="39" y="${y(v)+4}" text-anchor="end">${+(v*100).toFixed(2)}%</text>`;
 }
 rows.forEach((r,i)=>s+=`<text x="${x(i)}" y="325" text-anchor="middle">${range(i)}</text>`);
 for(const k of [...keys].reverse()){
  const col=styles[k][1];
  let path='',points='',prev=false;
  rows.forEach((r,i)=>{
    if(!(r[k]>0)){prev=false;return}
    path+=(prev?'L':'M')+x(i)+' '+y(r[k]);prev=true;
    points+=`<circle cx="${x(i)}" cy="${y(r[k])}" fill="${col}" r="${k==='actual'?4:2}"><title>${range(i)} · ${styles[k][0]} ${pct(r[k])}%</title></circle>`;
  });
  s+=`<path d="${path}" stroke="${col}" fill="none" stroke-width="${k==='actual'?2.6:1.7}" ${k==='fixed'?'stroke-dasharray="6 3"':''}/>${points}`;
 }
 const body=rows.map((r,i)=>'<tr><td>'+range(i)+'</td>'+['weight',...keys].map(k=>'<td>'+pct(r[k])+'</td>').join('')+'</tr>').join('');
 return '<section><h2>'+name+'</h2>'+s+'</svg><table><thead><tr><th>分差</th><th>占比</th><th>实测</th><th>纯 BT</th><th>固定</th><th>拟合</th><th>饱和</th></tr></thead><tbody>'+body+'</tbody></table></section>';
}
function draw(){el('charts').innerHTML=Object.keys(data).map(panel).join('')}
el('model').onchange=el('subset').onchange=draw;draw();
</script></html>"""

if __name__ == "__main__":
    tables = {
        k: json.loads((RUN / (k.lower() + ".json")).read_text())["bins"]
        for k in ["A995", "Combo92"]
    }
    OUT.write_text(HTML.replace("__DATA__", json.dumps(tables, allow_nan=False)))
