"""
build_demo.py —— 生成单文件交互演示 demo/index.html

演示内容：
  · 无人机沿策略给出的序列飞行，四个路口的 AoI 柱实时上涨、拍摄瞬间归零
  · 任一 AoI 超过阈值立即标红闪烁 —— 峰值约束是否满足一眼可见
  · 可切换路网预设与策略、可拖动时间轴、可调倍速
所有数据内嵌，双击即可打开，不依赖网络。
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT = ROOT / "demo"

TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>无人机持续巡检 · 信息新鲜度实验台</title>
<link rel="icon" href="data:,">
<style>
  :root{
    --ink:#2C2C2A; --ink2:#5F5E5A; --ink3:#888780;
    --line:#D3D1C7; --bg:#FBFAF7; --card:#FFFFFF;
    --mpc:#185FA5; --prp:#1D9E75; --idx:#BA7517; --laf:#993C1D;
    --danger:#A32D2D; --dangerBg:#FCEBEB;
  }
  *{box-sizing:border-box}
  body{margin:0;padding:26px 30px 40px;background:var(--bg);color:var(--ink);
       font-family:"Microsoft YaHei","PingFang SC","Helvetica Neue",Arial,sans-serif;}
  h1{font-size:20px;font-weight:500;margin:0 0 4px}
  .sub{color:var(--ink2);font-size:13px;margin-bottom:18px;line-height:1.6}
  .bar{display:flex;gap:10px;flex-wrap:wrap;align-items:center;margin-bottom:16px}
  .seg{display:flex;border:1px solid var(--line);border-radius:9px;overflow:hidden;background:var(--card)}
  .seg button{border:0;background:transparent;padding:7px 13px;font-size:13px;color:var(--ink2);
              cursor:pointer;font-family:inherit;border-right:1px solid var(--line)}
  .seg button:last-child{border-right:0}
  .seg button.on{background:#E6F1FB;color:#0C447C;font-weight:500}
  .wrap{display:grid;grid-template-columns:minmax(360px,1.15fr) minmax(320px,1fr);gap:20px}
  @media(max-width:900px){.wrap{grid-template-columns:1fr}}
  .card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:14px 16px}
  .card h2{font-size:13px;font-weight:500;margin:0 0 10px;color:var(--ink2)}
  canvas{width:100%;height:auto;display:block;border-radius:8px}
  .poi{margin-bottom:11px}
  .poi .top{display:flex;justify-content:space-between;font-size:12.5px;margin-bottom:4px}
  .poi .nm{color:var(--ink)}
  .poi .val{font-variant-numeric:tabular-nums;color:var(--ink2)}
  .track{position:relative;height:12px;background:#F1EFE8;border-radius:6px;overflow:hidden}
  .fill{position:absolute;left:0;top:0;bottom:0;border-radius:6px;transition:width .06s linear}
  .thr{position:absolute;top:-3px;bottom:-3px;width:2.5px;background:var(--danger);opacity:.9;z-index:2}
  .zone{position:absolute;top:0;bottom:0;right:0;background:rgba(163,45,45,.07)}
  .poi.over .track{background:var(--dangerBg);box-shadow:0 0 0 2px rgba(163,45,45,.25)}
  .poi.over .val{color:var(--danger);font-weight:500}
  .hud{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin-top:16px}
  .kpi{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:10px 12px}
  .kpi .k{font-size:11.5px;color:var(--ink3);margin-bottom:3px}
  .kpi .v{font-size:17px;font-variant-numeric:tabular-nums}
  .kpi .u{font-size:11px;color:var(--ink3);margin-left:2px}
  .ctrl{display:flex;gap:12px;align-items:center;margin-top:14px}
  .ctrl button{border:1px solid var(--line);background:var(--card);border-radius:8px;
               padding:7px 15px;font-size:13px;cursor:pointer;font-family:inherit;color:var(--ink)}
  .ctrl input[type=range]{flex:1;accent-color:var(--mpc)}
  .mini{display:grid;grid-template-columns:repeat(4,1fr);gap:9px;margin-top:14px}
  .mc{border:1px solid var(--line);border-radius:9px;padding:8px 10px;cursor:pointer;background:var(--card)}
  .mc.on{border-color:var(--mpc);box-shadow:0 0 0 1px var(--mpc) inset}
  .mc .n{font-size:12px;font-weight:500;margin-bottom:4px}
  .mc .d{font-size:11px;color:var(--ink3);font-variant-numeric:tabular-nums;line-height:1.5}
  .bad{color:var(--danger)}
  .note{font-size:12px;color:var(--ink3);line-height:1.7;margin-top:14px}
</style>
</head>
<body>
<h1>无人机持续巡检 · 信息新鲜度实验台</h1>
<div class="sub">无人机无限时长巡飞固定路口，每拍一帧就把该路口的信息年龄归零。柱状条是各路口当前的 AoI，
横线是它自己的峰值阈值 —— <b>任何一根柱越过横线即判该策略不可行</b>。切换下方策略，看同一路网下三种决策逻辑的差别。</div>

<div class="bar">
  <div class="seg" id="segPreset"></div>
  <div class="seg" id="segStrat"></div>
</div>

<div class="wrap">
  <div class="card">
    <h2 id="mapTitle">路网与飞行轨迹</h2>
    <canvas id="map" width="660" height="440"></canvas>
  </div>
  <div class="card">
    <h2>各路口的瞬时信息年龄 AoI（柱越线即越界）</h2>
    <div id="bars"></div>
    <div class="note" id="sum"></div>
  </div>
</div>

<div class="hud">
  <div class="kpi"><div class="k">仿真时刻</div><div class="v"><span id="kT">0</span><span class="u">s</span></div></div>
  <div class="kpi"><div class="k">当前航速</div><div class="v"><span id="kV">0</span><span class="u">m/s</span></div></div>
  <div class="kpi"><div class="k">本段越界次数</div><div class="v"><span id="kVio">0</span><span class="u">次</span></div></div>
  <div class="kpi"><div class="k">稳态平均功率</div><div class="v"><span id="kE">0</span><span class="u">W</span></div></div>
</div>

<div class="ctrl">
  <button id="play">暂停</button>
  <input type="range" id="scrub" min="0" max="100" value="0" step="1">
  <div class="seg" id="segSpeed"></div>
</div>

<div class="mini" id="mini"></div>
<div class="note" id="note"></div>

<script>
const DATA = __DATA__;
const COLOR = {MPC:"#185FA5", PRP:"#1D9E75", IDX:"#BA7517", LAF:"#993C1D"};
const NAME  = {MPC:"MPC 滚动时域", PRP:"PRP 周期路线", IDX:"Index-Greedy", LAF:"LAF 最高年龄"};
const SHORT = {real4:"真实四路口（佛山·OSM坐标）", grid4:"理想四路口（2×2网格）", corridor6:"六路口弯曲公路"};

const S = {preset:"real4", strat:"MPC", play:true, tau:0, speed:20};

function sim(){ return DATA[S.preset]; }
function run(){ return sim().strategies[S.strat]; }

const canvas = document.getElementById("map");
const ctx = canvas.getContext("2d");
const W = canvas.width, H = canvas.height;
let view = null;

function fit(){
  const d = sim();
  const xs = d.poi.map(p=>p[0]).concat([d.depot[0]]);
  const ys = d.poi.map(p=>p[1]).concat([d.depot[1]]);
  const x0 = Math.min(...xs), x1 = Math.max(...xs);
  const y0 = Math.min(...ys), y1 = Math.max(...ys);
  const pad = 56;
  const sx = (W - 2*pad) / Math.max(x1-x0, 1);
  const sy = (H - 2*pad) / Math.max(y1-y0, 1);
  const s = Math.min(sx, sy);
  const ox = (W - (x1-x0)*s)/2 - x0*s;
  const oy = (H - (y1-y0)*s)/2 - y0*s;
  view = {s, ox, oy};
}
function px(p){ return [p[0]*view.s + view.ox, H - (p[1]*view.s + view.oy)]; }

function drawMap(){
  const d = sim(), r = run();
  ctx.clearRect(0,0,W,H);
  ctx.fillStyle = "#FBFAF7"; ctx.fillRect(0,0,W,H);

  ctx.strokeStyle = "#EEECE4"; ctx.lineWidth = 1;
  for(let gx=0; gx<W; gx+=40){ ctx.beginPath(); ctx.moveTo(gx,0); ctx.lineTo(gx,H); ctx.stroke(); }
  for(let gy=0; gy<H; gy+=40){ ctx.beginPath(); ctx.moveTo(0,gy); ctx.lineTo(W,gy); ctx.stroke(); }

  const R = d.route.map(i=>i-1);
  ctx.strokeStyle = "#D8D5CB"; ctx.lineWidth = 9; ctx.lineJoin = "round";
  ctx.beginPath();
  R.concat([R[0]]).forEach((idx,k)=>{ const p = px(d.poi[idx]);
    k ? ctx.lineTo(p[0],p[1]) : ctx.moveTo(p[0],p[1]); });
  ctx.stroke();

  const k = idx();
  const lo = Math.max(0, k-26);
  ctx.strokeStyle = COLOR[S.strat]; ctx.lineWidth = 2; ctx.globalAlpha = .85;
  ctx.beginPath();
  for(let j=lo; j<=k; j++){ const p = px(d.poi[r.tgt[j]-1]);
    (j===lo) ? ctx.moveTo(p[0],p[1]) : ctx.lineTo(p[0],p[1]); }
  ctx.stroke(); ctx.globalAlpha = 1;

  d.poi.forEach((p,i)=>{
    const [x,y] = px(p);
    const age = ages()[i];
    const over = age > d.A_max[i];
    ctx.beginPath(); ctx.arc(x,y,10,0,Math.PI*2);
    ctx.fillStyle = over ? "#F09595" : "#185FA5"; ctx.fill();
    ctx.lineWidth = 2.5; ctx.strokeStyle = "#fff"; ctx.stroke();
    ctx.fillStyle = "#2C2C2A"; ctx.font = "12px Microsoft YaHei";
    ctx.textAlign = "center";
    ctx.fillText("路口"+(i+1), x, y - 17);
    ctx.fillStyle = "#888780"; ctx.font = "11px Microsoft YaHei";
    ctx.fillText(Math.round(age)+" / "+Math.round(d.A_max[i])+" s", x, y + 26);
  });

  const [dx,dy] = px(d.depot);
  ctx.fillStyle = "#993C1D"; ctx.fillRect(dx-7,dy-7,14,14);
  ctx.strokeStyle = "#fff"; ctx.lineWidth = 2; ctx.strokeRect(dx-7,dy-7,14,14);
  ctx.fillStyle = "#5F5E5A"; ctx.font = "11px Microsoft YaHei"; ctx.textAlign = "center";
  ctx.fillText("机巢", dx, dy + 24);

  const u = uavPos();
  ctx.beginPath(); ctx.arc(u[0],u[1],7,0,Math.PI*2);
  ctx.fillStyle = "#FFFFFF"; ctx.fill();
  ctx.lineWidth = 3; ctx.strokeStyle = COLOR[S.strat]; ctx.stroke();
  ctx.beginPath(); ctx.arc(u[0],u[1],12,0,Math.PI*2);
  ctx.strokeStyle = COLOR[S.strat]; ctx.globalAlpha = .25; ctx.lineWidth = 1.5; ctx.stroke();
  ctx.globalAlpha = 1;

  const dt = d.A_max[0]*0 + 2;
  if(Math.abs(S.tau - r.t[k]) < 1.2){
    const p = px(d.poi[r.tgt[k]-1]);
    ctx.beginPath(); ctx.arc(p[0],p[1],16,0,Math.PI*2);
    ctx.strokeStyle = COLOR[S.strat]; ctx.globalAlpha = .55; ctx.lineWidth = 2; ctx.stroke();
    ctx.globalAlpha = 1;
  }
}

function idx(){
  const r = run();
  let lo = 0, hi = r.t.length - 1;
  if(S.tau <= r.t[0]) return 0;
  if(S.tau >= r.t[hi]) return hi;
  while(lo < hi - 1){ const m = (lo+hi)>>1; (r.t[m] <= S.tau) ? lo = m : hi = m; }
  return lo;
}

function uavPos(){
  const d = sim(), r = run();
  const k = idx();
  const here = px(d.poi[r.tgt[k]-1]);
  if(k >= r.t.length-1) return here;
  const nxt = px(d.poi[r.tgt[k+1]-1]);
  const span = r.t[k+1] - r.t[k];
  let f = span > 0 ? (S.tau - r.t[k]) / span : 1;
  f = Math.max(0, Math.min(1, f));
  return [here[0] + (nxt[0]-here[0])*f, here[1] + (nxt[1]-here[1])*f];
}

function ages(){
  const r = run();
  const k = idx();
  const base = r.A[k];
  const dt = Math.max(0, S.tau - r.t[k]);
  return base.map(a=>a+dt);
}

let barsBuilt = false;
function buildBars(){
  const d = sim();
  const box = document.getElementById("bars");
  box.innerHTML = "";
  d.poi.forEach((_,i)=>{
    const el = document.createElement("div");
    el.className = "poi"; el.id = "poi"+i;
    el.innerHTML = '<div class="top"><span class="nm">'+(d.poi_name[i]||("路口"+(i+1)))+
      '</span><span class="val" id="v'+i+'">0 s</span></div>'+
      '<div class="track"><div class="zone" style="left:83.33%"></div>'+
      '<div class="fill" id="f'+i+'" style="background:'+COLOR[S.strat]+'"></div>'+
      '<div class="thr" style="left:83.33%"></div></div>';
    box.appendChild(el);
  });
  barsBuilt = true;
}

function drawBars(){
  const d = sim();
  const ag = ages();
  ag.forEach((a,i)=>{
    const ratio = a / d.A_max[i];
    const f = document.getElementById("f"+i);
    f.style.width = Math.min(100, ratio/1.2*100) + "%";
    f.style.background = ratio > 1 ? "#A32D2D" : COLOR[S.strat];
    document.getElementById("v"+i).textContent = a.toFixed(1) + " / " + d.A_max[i].toFixed(0) + " s";
    document.getElementById("poi"+i).classList.toggle("over", ratio > 1);
  });
  const mx = Math.max(...ag.map((a,i)=>a/d.A_max[i]));
  const s = document.getElementById("sum");
  if (s) s.innerHTML = "最大归一化 AoI = <b>" + mx.toFixed(3) + "</b>（1.000 为越界临界）" +
    (mx > 1 ? "　<span class=\"bad\">已越过峰值约束</span>" : "　剩余裕度 " + ((1-mx)/1*100).toFixed(1) + "%");
}

function drawHUD(){
  const d = sim(), r = run();
  document.getElementById("kT").textContent = Math.round(S.tau);
  document.getElementById("kV").textContent = r.v ? r.v[idx()].toFixed(1) : "15.0";
  let vio = 0;
  const k = idx();
  for(let j=0; j<=k; j++){ for(let i=0;i<d.poi.length;i++){ if(r.A[j][i] > d.A_max[i]) vio++; } }
  document.getElementById("kVio").textContent = vio;
  document.getElementById("kE").textContent = r.E_bar.toFixed(1);
}

function buildMini(){
  const d = sim();
  const box = document.getElementById("mini");
  box.innerHTML = "";
  ["MPC","PRP","IDX","LAF"].forEach(s=>{
    const r = d.strategies[s];
    const el = document.createElement("div");
    el.className = "mc" + (s===S.strat ? " on" : "");
    el.innerHTML = '<div class="n" style="color:'+COLOR[s]+'">'+NAME[s]+'</div>'+
      '<div class="d">AAoI '+r.A_bar.toFixed(1)+' s<br>'+
      '功率 '+r.E_bar.toFixed(1)+' W<br>'+
      (r.V===0 ? '越界 0（可行）' : '<span class="bad">越界 '+r.V+' 次</span>')+'</div>';
    el.onclick = ()=>{ S.strat=s; S.tau=run().t[0]; buildBars(); buildMini(); refreshLabels(); };
    box.appendChild(el);
  });
}

function refreshLabels(){
  document.querySelectorAll("#segStrat button").forEach(b=>{
    b.classList.toggle("on", b.dataset.s === S.strat);
  });
  const d = sim(), r = run();
  document.getElementById("note").innerHTML =
    "当前：<b>"+NAME[S.strat]+"</b> 于 " + SHORT[S.preset] +
    "。最短周期 T<sub>cycle</sub> = " + d.T_cycle.toFixed(1) + " s，" +
    "各路口阈值 = [" + d.A_max.map(a=>a.toFixed(0)).join(", ") + "] s。" +
    "柱状条的 100% 刻度（红线）就是该路口自己的阈值；右侧留了 20% 余量，柱子越过红线即为越界。";
}

function buildSelectors(){
  const sp = document.getElementById("segPreset");
  Object.keys(DATA).forEach(k=>{
    const b = document.createElement("button");
    b.textContent = SHORT[k]; b.dataset.k = k;
    b.classList.toggle("on", k===S.preset);
    b.onclick = ()=>{
      S.preset = k; S.tau = sim().strategies[S.strat].t[0];
      document.querySelectorAll("#segPreset button").forEach(x=>x.classList.toggle("on", x.dataset.k===k));
      buildBars(); buildMini(); refreshLabels();
    };
    sp.appendChild(b);
  });

  const ss = document.getElementById("segStrat");
  ["MPC","PRP","IDX","LAF"].forEach(k=>{
    const b = document.createElement("button");
    b.textContent = NAME[k]; b.dataset.s = k;
    b.classList.toggle("on", k===S.strat);
    b.onclick = ()=>{ S.strat = k; S.tau = run().t[0]; buildBars(); buildMini(); refreshLabels(); };
    ss.appendChild(b);
  });

  const sv = document.getElementById("segSpeed");
  [10,20,40,80].forEach(k=>{
    const b = document.createElement("button");
    b.textContent = k+"×"; b.dataset.k = k;
    b.classList.toggle("on", k===S.speed);
    b.onclick = ()=>{ S.speed = k;
      document.querySelectorAll("#segSpeed button").forEach(x=>x.classList.toggle("on", +x.dataset.k===k)); };
    sv.appendChild(b);
  });
}

document.getElementById("play").onclick = (e)=>{
  S.play = !S.play;
  e.target.textContent = S.play ? "暂停" : "播放";
};
document.getElementById("scrub").oninput = (e)=>{
  const r = run();
  const f = +e.target.value/100;
  S.tau = r.t[0] + f*(r.t[r.t.length-1]-r.t[0]);
};

let last = 0;
function loop(ts){
  if(!last) last = ts;
  const dt = Math.min(0.05, (ts-last)/1000);
  last = ts;
  const r = run();
  if(S.play){
    S.tau += dt * S.speed * 4;
    if(S.tau > r.t[r.t.length-1]) S.tau = r.t[0];
  }
  const f = (S.tau - r.t[0]) / Math.max(1,(r.t[r.t.length-1]-r.t[0]));
  document.getElementById("scrub").value = Math.round(Math.max(0,Math.min(1,f))*100);
  drawMap(); drawBars(); drawHUD();
  requestAnimationFrame(loop);
}

buildSelectors(); buildBars(); buildMini(); refreshLabels();
S.tau = run().t[0];
fit(); requestAnimationFrame(loop);
window.addEventListener("resize", ()=>{ fit(); });
</script>
</body>
</html>
"""


def main():
    ts = json.loads((DATA / "timeseries.json").read_text(encoding="utf-8"))
    # 精简：只保留演示需要的字段，降低文件体积
    slim = {}
    for preset, d in ts.items():
        slim[preset] = {
            "label": d["label"], "poi": d["poi"], "poi_name": d["poi_name"],
            "depot": d["depot"], "A_max": d["A_max"], "T_cycle": d["T_cycle"],
            "route": d["route"], "route_len": d["route_len"], "strategies": {},
        }
        for s, r in d["strategies"].items():
            slim[preset]["strategies"][s] = {
                "t": [round(x, 2) for x in r["t"]],
                "A": [[round(v, 2) for v in row] for row in r["A"]],
                "v": [round(x, 2) for x in r["v"]],
                "tgt": r["tgt"],
                "E_bar": round(r["E_bar"], 2), "A_bar": round(r["A_bar"], 2),
                "V": r["V"], "visits": r["visits"],
            }
    payload = json.dumps(slim, ensure_ascii=False, separators=(",", ":"))
    html = TEMPLATE.replace("__DATA__", payload)
    OUT.mkdir(exist_ok=True)
    (OUT / "index.html").write_text(html, encoding="utf-8")
    print("demo/index.html 已生成，大小 %.0f KB" % (len(html.encode("utf-8")) / 1024))


if __name__ == "__main__":
    main()
