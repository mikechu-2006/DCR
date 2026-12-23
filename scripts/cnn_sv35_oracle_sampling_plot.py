"""Render pilot weights by fold and eligible group size. No raw player data."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "runs/cnn_p4_sv35/oracle_sampling"
PAGE = ROOT / "docs/figures/cnn_sv35_oracle_sampling.html"
TEMPLATE = """<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Oracle 抽样 · 组内平均标准化分差</title>
<style>
body{background:#f4f6f8;color:#17334b;font:16px/1.6 system-ui,sans-serif;max-width:860px;margin:32px auto;padding:0 16px}
h1{font-size:1.55em}small{font-size:14px}select{background:white;color:inherit;font:inherit;padding:5px;margin:0 20px 8px 6px;border:1px solid #b8cad9;border-radius:5px}
main{padding:14px;background:white;border-radius:12px}svg{display:block;width:100%;font-size:14px;fill:#344d62}
table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}td,th{padding:5px;text-align:right;border-bottom:1px solid #e3e8ef}td:first-child,th:first-child{text-align:left}
footer{font-size:14px;color:#4a6174}
</style><h1>最远的比较组，应该多抽还是少抽？</h1>
<p>只使用训练账号。按组内有效对的平均 |z| 分成五个等频档。纵轴是根据其他玩家的梯度估计的相对抽样倍率，1 表示保持基础频率。</p>
<label>有效对数<select id="size"><option>15</option><option>10</option><option>6</option><option>3</option><option>1</option></select></label>
<label>计分账号折<select id="fold"><option value="avg">五折均值</option><option>0</option><option>1</option><option>2</option><option>3</option><option>4</option></select></label>
<main id="panel"></main>
<footer><p>实心点为所选折或折均值，淡色点为各折估计。横轴按三套数据各自的分位数对齐。倍率在每折的五档内按算术平均归一，应用于候选组时要按实际频率再归一。缺少校准样本的折退回 1 倍。这里展示抽样频率，训练时另做逆概率校正。</p>
<p>z 为两谱难度差除以尺度均方根后乘校准斜率。一次从同一玩家时段抽取至多六张谱，可产生 1 至 15 个有效比较。图中仅列三个数据集共同存在的组大小。</p></footer>
<script>
const data=__TABLES__, $=id=>document.getElementById(id), colors=['#ce541b','#2364c6','#008574'];
function draw(){
 const m=$('size').value,f=$('fold').value;
 const sets=Object.keys(data).map((name,k)=>{
  const cuts=[],folds=Array.from({length:5},(_,i)=>{
    const record=data[name][i+'/'+m];cuts.push(record?record.split:null);
    if(!record)return [1,1,1,1,1];
    const a=record.rms;return a.map(v=>5*v/a.reduce((a,b)=>a+b,0));
  });
  const points=f==='avg'?folds[0].map((_,i)=>folds.reduce((x,row)=>x+row[i],0)/5):folds[+f];
  return {name,col:colors[k],points,folds,cuts};
 });
 const all=sets.flatMap(a=>a.folds.flat()),lo=Math.floor(Math.min(.8,...all)*10)/10,hi=Math.ceil(Math.max(1.3,...all)*10)/10;
 const x=i=>100+136*i,y=v=>300-265*(v-lo)/(hi-lo);
 let svg='<svg viewBox="0 0 730 350" role="img" aria-label="从近到远五档抽样倍率">';
 for(let i=Math.round(lo*10);i<=Math.round(hi*10);i++){
  if(hi-lo>1&&i%2)continue;
  svg+=`<path d="M52 ${y(i/10)}H692" stroke="${i===10?'#697d8e':'#e5eaed'}"/><text x="44" y="${y(i/10)+5}" text-anchor="end">${(i/10).toFixed(1)}×</text>`;
 }
 const labels=['最小','偏小','中间','偏大','最大'];
 labels.forEach((v,i)=>svg+=`<text x="${x(i)}" y="332" text-anchor="middle">${v}</text>`);
 let table='<table><tr><th>平均 |z|</th>'+labels.map(t=>'<th>'+t+'</th>').join('')+'</tr>',note='';
 sets.forEach(s=>{
  let line='';
  s.points.forEach((v,i)=>{
    line+=(i?'L':'M')+x(i)+' '+y(v);
    if(f==='avg')s.folds.forEach(row=>svg+=`<circle cx="${x(i)}" cy="${y(row[i])}" r="4" fill="${s.col}" opacity=".24"/>`);
    svg+=`<circle cx="${x(i)}" cy="${y(v)}" r="5" fill="${s.col}"/>`;
  });
  svg+=`<path d="${line}" fill="none" stroke="${s.col}" stroke-width="2.7"/>`;
  table+=`<tr style="color:${s.col}"><th>${s.name}</th>`+s.points.map(v=>'<td>'+v.toFixed(3)+'</td>').join('')+'</tr>';
  if(f!=='avg')note+='<p>'+s.name+(s.cuts[f]?' 的四个分界值为 '+s.cuts[f].map(v=>v.toFixed(3)).join('、'):' 缺少该组的校准数据，沿用基础频率')+'</p>';
 });
 $('panel').innerHTML=svg+'</svg>'+table+'</table>'+note;
}
$('size').onchange=$('fold').onchange=draw;draw();
</script></html>"""

if __name__ == "__main__":
    tabs = {
        label: json.loads((DATA / (k + "_groups.json")).read_text())["policies"]["z"]
        for k, label in [
            ("a995_c", "A995 · 方案 C"),
            ("a995", "A995 · 未删段"),
            ("combo92", "Combo92"),
        ]
    }
    PAGE.write_text(TEMPLATE.replace("__TABLES__", json.dumps(tabs, allow_nan=False)))
