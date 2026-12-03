"""Step 7 - self-contained interactive version of the funnel twin (docs/funnel_twin.html).

The page embeds only aggregate, calibrated parameters (counts, posterior
parameters, bootstrap lift replicates). No row-level data. It re-implements
the same Monte Carlo model as src/twin.py in JavaScript.
"""

import json

from config import RES, ROOT, load_results

TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Outreach Funnel Twin</title>
<style>
:root{--bg:#f7f8fa;--card:#ffffff;--ink:#1f2933;--muted:#616e7c;--line:#e4e7eb;--c1:#2f6fdf;--c2:#e8833a;--c3:#3a9e6e;--soft:#eaf1fd}
@media (prefers-color-scheme: dark){:root:not([data-theme="light"]){--bg:#0f1419;--card:#182029;--ink:#e6edf3;--muted:#9aa5b1;--line:#2a3541;--c1:#6b9cff;--c2:#f0a060;--c3:#5cc492;--soft:#1d2b3d}}
:root[data-theme="dark"]{--bg:#0f1419;--card:#182029;--ink:#e6edf3;--muted:#9aa5b1;--line:#2a3541;--c1:#6b9cff;--c2:#f0a060;--c3:#5cc492;--soft:#1d2b3d}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",Inter,Roboto,sans-serif}
.wrap{max-width:1080px;margin:0 auto;padding:28px 16px 48px}
h1{font-size:26px;margin:0 0 4px;letter-spacing:-.01em}
.sub{color:var(--muted);margin:0 0 22px;max-width:760px}
.grid{display:grid;grid-template-columns:340px 1fr;gap:18px}
@media (max-width:820px){.grid{grid-template-columns:1fr}}
.card{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:18px}
.card h2{font-size:13px;text-transform:uppercase;letter-spacing:.06em;color:var(--muted);margin:0 0 12px}
label{display:block;font-weight:600;font-size:14px;margin-top:14px}
label span.v{float:right;color:var(--c1);font-variant-numeric:tabular-nums}
.hint{color:var(--muted);font-size:12.5px;margin:2px 0 0}
input[type=range]{width:100%;accent-color:var(--c1);margin-top:6px}
.kpis{display:grid;grid-template-columns:repeat(3,1fr);gap:12px;margin-bottom:14px}
@media (max-width:560px){.kpis{grid-template-columns:1fr}}
.kpi{background:var(--soft);border-radius:12px;padding:12px 14px}
.kpi .n{font-size:26px;font-weight:700;font-variant-numeric:tabular-nums}
.kpi .l{font-size:12.5px;color:var(--muted)}
svg{width:100%;height:auto;display:block}
.axis{stroke:var(--line)} .tick{fill:var(--muted);font-size:11px}
.note{color:var(--muted);font-size:12.5px;margin-top:10px}
button{background:var(--c1);color:#fff;border:0;border-radius:9px;padding:8px 14px;font-weight:600;cursor:pointer;margin-top:16px}
button.ghost{background:transparent;color:var(--c1);border:1px solid var(--line);margin-left:6px}
.funnel{display:flex;flex-direction:column;gap:6px;margin-top:6px}
.fb{display:flex;align-items:center;gap:10px;font-size:13px}
.fb .bar{height:18px;border-radius:5px;background:var(--c1);opacity:.85}
.fb .t{min-width:86px;color:var(--muted)}
footer{color:var(--muted);font-size:12px;margin-top:22px}
</style>
</head>
<body>
<div class="wrap">
<h1>Outreach Funnel Twin</h1>
<p class="sub">A Monte Carlo model of a B2B LinkedIn funnel (invitation → acceptance → message → reply), calibrated on
__N__ real, pseudonymized invitations. Each run draws the <b>parameters</b> from their uncertainty, then the <b>outcomes</b>.
Move the levers and see the whole distribution of next month's results, not just an average.</p>
<div class="grid">
 <div class="card">
  <h2>Levers</h2>
  <label>Invitations per week <span class="v" id="vInv"></span></label>
  <input id="inv" type="range" min="25" max="250" step="5" value="150">
  <p class="hint">LinkedIn caps invitations at roughly 100-200 per week per account.</p>
  <label>Targeting: invite the top… <span class="v" id="vTs"></span></label>
  <input id="ts" type="range" min="2" max="10" step="1" value="10">
  <p class="hint">Share of each campaign's list, ranked by the acceptance model. Effect taken from the forward
  back-test (bootstrap replicates), so it carries its own uncertainty.</p>
  <label>Share of executives (C-suite, VP) <span class="v" id="vEx"></span></label>
  <input id="ex" type="range" min="0" max="80" step="5" value="__EXEC__">
  <label>Message each new connection <span class="v" id="vMr"></span></label>
  <input id="mr" type="range" min="0" max="100" step="5" value="__MR__">
  <p class="hint">Observed: __MRO__% of connections received a follow-up message.</p>
  <button id="run">Re-run 4,000 months</button><button class="ghost" id="reset">Reset</button>
 </div>
 <div>
  <div class="kpis">
   <div class="kpi"><div class="n" id="kAcc">–</div><div class="l">new connections / month<br><span id="kAccI"></span></div></div>
   <div class="kpi"><div class="n" id="kRep">–</div><div class="l">replies / month<br><span id="kRepI"></span></div></div>
   <div class="kpi"><div class="n" id="kP">–</div><div class="l">chance of ≥ 5 replies in the month</div></div>
  </div>
  <div class="card"><h2>Distribution of replies in one month</h2><svg id="hRep" viewBox="0 0 640 220"></svg>
   <div class="funnel" id="funnel"></div>
   <p class="note">Bars: share of the 4,000 simulated months. Replies are rare (__REPK__ out of __REPN__ messages in the data),
   so their rate is uncertain; the twin propagates that uncertainty instead of hiding it.</p></div>
 </div>
</div>
<footer>Model and calibration: src/twin.py · Company-level over-dispersion ρ = __RHO__ (beta-binomial) · No row-level data is embedded in this page.</footer>
</div>
<script>
const P = __PARAMS__;
const WPM = 52/12;
let seed = 12345;
function rnd(){ seed = (seed * 1664525 + 1013904223) % 4294967296; return (seed + 0.5) / 4294967296; }
function normal(){ let u=rnd(), v=rnd(); return Math.sqrt(-2*Math.log(u))*Math.cos(2*Math.PI*v); }
function gamma(a){ if(a<1){ return gamma(1+a)*Math.pow(rnd(),1/a); }
  const d=a-1/3, c=1/Math.sqrt(9*d);
  for(;;){ let x,v; do{ x=normal(); v=1+c*x; }while(v<=0); v=v*v*v; const u=rnd();
    if(u<1-0.0331*x*x*x*x) return d*v; if(Math.log(u)<0.5*x*x+d*(1-v+Math.log(v))) return d*v; } }
function beta(a,b){ const x=gamma(a), y=gamma(b); return x/(x+y); }
function binom(n,p){ if(n<=0) return 0; if(n>60){ const m=n*p, s=Math.sqrt(n*p*(1-p)); return Math.max(0,Math.min(n,Math.round(m+s*normal()))); }
  let k=0; for(let i=0;i<n;i++) if(rnd()<p) k++; return k; }
function post(o){ return beta(1+o.k, 1+o.n-o.k); }
function simulate(inv, ts, ex, mr, nSim){
  const invites = Math.round(inv*WPM), nb = Math.ceil(invites/P.batch), rho = P.rho;
  const acc=new Array(nSim), rep=new Array(nSim), msgs=new Array(nSim);
  const key = (ts/10).toFixed(1), lifts = P.lift_boot[key];
  for(let s=0;s<nSim;s++){
    let p = ex*post(P.segments.exec) + (1-ex)*post(P.segments.non_exec);
    if(key!=="1.0") p *= lifts[Math.floor(rnd()*lifts.length)];
    p = Math.min(0.95, Math.max(0.001, p));
    const a = p*(1-rho)/rho, b = (1-p)*(1-rho)/rho;
    let A=0;
    for(let j=0;j<nb;j++){ const size = (j<nb-1)? P.batch : invites - P.batch*(nb-1); A += binom(size, beta(a,b)); }
    const m = (mr===null)? post(P.message) : mr;
    const M = binom(A, m); const q = post(P.reply);
    acc[s]=A; msgs[s]=M; rep[s]=binom(M, q);
  }
  return {acc, rep, msgs, invites};
}
function q(arr, p){ const s=[...arr].sort((a,b)=>a-b); return s[Math.min(s.length-1, Math.floor(p*s.length))]; }
function mean(a){ return a.reduce((x,y)=>x+y,0)/a.length; }
function hist(svg, data){
  const max = Math.max(...data), bins = Math.max(1,max+1), counts = new Array(bins).fill(0);
  data.forEach(v=>counts[v]++); const W=640,H=220,L=36,B=26,T=10;
  const bw=(W-L-10)/bins, cmax=Math.max(...counts)/data.length;
  let h=`<line class="axis" x1="${L}" y1="${H-B}" x2="${W-6}" y2="${H-B}"/>`;
  counts.forEach((c,i)=>{ const f=c/data.length, bh=(H-B-T)*f/cmax;
    h+=`<rect x="${L+i*bw+1}" y="${H-B-bh}" width="${Math.max(1,bw-2)}" height="${bh}" rx="2" fill="var(--c2)" opacity=".85"><title>${i} replies: ${(f*100).toFixed(1)}%</title></rect>`;
    if(bins<=26 || i%Math.ceil(bins/20)===0) h+=`<text class="tick" x="${L+i*bw+bw/2}" y="${H-8}" text-anchor="middle">${i}</text>`; });
  [0.5,1].forEach(t=>{ const y=H-B-(H-B-T)*t; h+=`<text class="tick" x="${L-6}" y="${y+4}" text-anchor="end">${(cmax*t*100).toFixed(0)}%</text>`; });
  svg.innerHTML = h;
}
const $ = id => document.getElementById(id);
function run(){
  const inv=+$("inv").value, ts=+$("ts").value, ex=+$("ex").value/100, mr=+$("mr").value/100;
  $("vInv").textContent=inv; $("vTs").textContent=(ts*10)+"%"; $("vEx").textContent=Math.round(ex*100)+"%"; $("vMr").textContent=Math.round(mr*100)+"%";
  seed = 12345;
  const r = simulate(inv, ts, ex, mr, 4000);
  $("kAcc").textContent = mean(r.acc).toFixed(0); $("kAccI").textContent = `90%: ${q(r.acc,.05)}–${q(r.acc,.95)}`;
  $("kRep").textContent = mean(r.rep).toFixed(1); $("kRepI").textContent = `90%: ${q(r.rep,.05)}–${q(r.rep,.95)}`;
  $("kP").textContent = (100*r.rep.filter(v=>v>=5).length/r.rep.length).toFixed(0)+"%";
  hist($("hRep"), r.rep);
  const st=[["Invited", r.invites],["Accepted", mean(r.acc)],["Messaged", mean(r.msgs)],["Replied", mean(r.rep)]];
  $("funnel").innerHTML = st.map(([t,v])=>`<div class="fb"><span class="t">${t}</span><div class="bar" style="width:${Math.max(0.4,100*v/r.invites)*0.7}%"></div><span>${v.toFixed(v<20?1:0)}</span></div>`).join("");
}
["inv","ts","ex","mr"].forEach(id=>$(id).addEventListener("input", run));
$("run").addEventListener("click", ()=>{ seed = Math.floor(Math.random()*1e9); run(); });
$("reset").addEventListener("click", ()=>{ $("inv").value=150; $("ts").value=10; $("ex").value=__EXEC__; $("mr").value=__MR__; run(); });
run();
</script>
</body>
</html>
"""


def main():
    params = json.loads((RES / "twin_params.json").read_text())
    res = load_results()
    mr_obs = params["message"]["k"] / params["message"]["n"]
    html = (TEMPLATE
            .replace("__PARAMS__", json.dumps(params))
            .replace("__N__", f"{res['data']['n_rows']:,}")
            .replace("__EXEC__", str(int(round(params["exec_share_observed"] * 20)) * 5))
            .replace("__MR__", str(int(round(mr_obs * 20)) * 5))
            .replace("__MRO__", f"{mr_obs * 100:.0f}")
            .replace("__REPK__", str(params["reply"]["k"]))
            .replace("__REPN__", str(params["reply"]["n"]))
            .replace("__RHO__", f"{params['rho']:.3f}"))
    out = ROOT / "docs" / "funnel_twin.html"
    out.write_text(html)
    print("wrote", out)


if __name__ == "__main__":
    main()
