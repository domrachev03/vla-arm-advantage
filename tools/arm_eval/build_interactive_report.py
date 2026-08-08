#!/usr/bin/env python3
"""Build a self-contained interactive ARM evaluation report."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Mapping


def read_json(path: Path) -> Dict[str, Any]:
    with path.open('r', encoding='utf-8') as handle:
        return json.load(handle)


def compact_payload(val: Mapping[str, Any], test: Mapping[str, Any],
                    val_artifact: Mapping[str, Any],
                    test_artifact: Mapping[str, Any] | None = None
                    ) -> Dict[str, Any]:
    if test_artifact is None:
        test_artifact = val_artifact
    splits = {}
    for name, report, artifact in (
            ('val', val, val_artifact), ('test', test, test_artifact)):
        episodes = {int(row['episode_index']): row
                    for row in artifact['episodes']}
        detail = []
        for metrics in report['per_episode']:
            index = int(metrics['episode_index'])
            prediction = episodes.get(index)
            if prediction is None:
                raise ValueError(f'artifact is missing {name} episode {index}')
            detail.append({'evaluation': metrics, 'prediction': prediction})
        splits[name] = {
            'summary': report['summary'],
            'bar': report['bar'],
            'provenance': report['provenance'],
            'episodes': detail,
        }
    return {
        'run': test_artifact['run'],
        'dataset': test_artifact['dataset'],
        'grid': test_artifact['grid'],
        'splits': splits,
    }


HTML = r'''<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>ARM · Human Demonstrations</title>
<style>
:root{--bg:#071015;--panel:#0d1a20;--panel2:#11232b;--line:#23404b;--text:#e9f4f5;--muted:#8aa4aa;--cyan:#50e3c2;--orange:#ffb45b;--red:#ff637a;--blue:#65a8ff;--green:#76e08b;--shadow:0 18px 50px #0007}
*{box-sizing:border-box}body{margin:0;background:radial-gradient(circle at 80% 0,#12303a 0,transparent 35%),var(--bg);color:var(--text);font:14px/1.45 Inter,ui-sans-serif,system-ui,-apple-system,sans-serif}
.shell{max-width:1480px;margin:auto;padding:30px}.eyebrow{color:var(--cyan);font-size:11px;font-weight:800;letter-spacing:.18em;text-transform:uppercase}.hero{display:flex;align-items:flex-end;justify-content:space-between;gap:24px;margin:5px 0 24px}.hero h1{font-size:clamp(32px,5vw,60px);letter-spacing:-.05em;line-height:.95;margin:8px 0}.hero p{color:var(--muted);max-width:580px;margin:0}.status{border:1px solid var(--line);border-radius:999px;padding:9px 14px;font-weight:750;white-space:nowrap}.status.pass{color:var(--green);background:#76e08b12}.status.fail{color:var(--red);background:#ff637a12}
.controls{display:flex;flex-wrap:wrap;gap:10px;margin-bottom:18px}.seg{display:flex;background:#08151a;border:1px solid var(--line);border-radius:10px;padding:3px}.seg button{border:0;background:transparent;color:var(--muted);padding:7px 13px;border-radius:7px;cursor:pointer;font-weight:700}.seg button.active{background:var(--panel2);color:var(--text);box-shadow:0 2px 8px #0006}.meta{margin-left:auto;color:var(--muted);padding:8px 0}
.cards{display:grid;grid-template-columns:repeat(6,minmax(130px,1fr));gap:10px;margin-bottom:18px}.card,.panel{background:linear-gradient(145deg,#102129ee,#0a171cee);border:1px solid var(--line);box-shadow:var(--shadow);border-radius:14px}.card{padding:14px}.card .name{font-size:11px;color:var(--muted);min-height:32px}.card .value{font-size:25px;font-weight:800;letter-spacing:-.03em}.card .threshold{font-size:11px;color:var(--muted)}.card.pass{border-bottom:3px solid var(--green)}.card.fail{border-bottom:3px solid var(--red)}
.grid{display:grid;grid-template-columns:370px 1fr;gap:14px}.panel{padding:18px}.panel h2{font-size:14px;margin:0 0 14px}.groupTable{width:100%;border-collapse:collapse;margin-bottom:14px}.groupTable th,.groupTable td{padding:8px 6px;border-bottom:1px solid var(--line);text-align:right;font-variant-numeric:tabular-nums}.groupTable th:first-child,.groupTable td:first-child{text-align:left}.groupTable th{color:var(--muted);font-size:9px;text-transform:uppercase;letter-spacing:.06em}
.episodes{max-height:650px;overflow:auto;padding-right:3px}.ep{display:grid;grid-template-columns:45px 1fr auto;gap:8px;align-items:center;width:100%;border:1px solid transparent;border-bottom-color:var(--line);color:var(--text);background:transparent;padding:10px 8px;text-align:left;cursor:pointer}.ep:hover{background:#ffffff06}.ep.active{background:#50e3c210;border-color:#50e3c244;border-radius:9px}.ep .id{font-weight:800}.ep .mini{color:var(--muted);font-size:11px}.pill{font-size:9px;font-weight:800;text-transform:uppercase;letter-spacing:.08em;border-radius:99px;padding:3px 6px}.pill.reg{background:#ff637a22;color:#ff8d9e}.pill.clean{background:#65a8ff20;color:#86bbff}
.plotHead{display:flex;align-items:flex-start;justify-content:space-between;gap:16px;margin-bottom:5px}.plotHead h2{font-size:20px;margin:0}.plotHead .stats{display:flex;gap:16px;color:var(--muted);font-size:12px}.plotHead b{color:var(--text)}.chartWrap{position:relative;height:390px;background:#071217;border:1px solid var(--line);border-radius:11px;overflow:hidden}.chartWrap canvas{width:100%;height:100%;display:block}.tooltip{position:absolute;pointer-events:none;background:#061015ed;border:1px solid var(--line);border-radius:8px;padding:7px 9px;font-size:11px;display:none;box-shadow:0 5px 18px #0008}.legend{display:flex;gap:18px;margin:11px 2px;color:var(--muted);font-size:11px}.swatch{display:inline-block;width:18px;height:3px;vertical-align:middle;margin-right:6px;border-radius:2px}.strip{height:72px;background:#071217;border:1px solid var(--line);border-radius:10px;padding:9px}.stripRow{display:grid;grid-template-columns:42px 1fr;align-items:center;gap:7px;margin-bottom:7px}.stripRow label{color:var(--muted);font-size:10px}.stripTrack{display:flex;height:17px;border-radius:4px;overflow:hidden}.stripTrack i{flex:1;min-width:1px}.empty{color:var(--muted);padding:30px;text-align:center}
.foot{color:var(--muted);font-size:11px;margin:18px 3px 0;display:flex;justify-content:space-between;gap:20px}.good{color:var(--green)}.bad{color:var(--red)}
@media(max-width:1000px){.cards{grid-template-columns:repeat(3,1fr)}.grid{grid-template-columns:1fr}.episodes{max-height:240px}.meta{margin-left:0}}@media(max-width:620px){.shell{padding:18px}.cards{grid-template-columns:repeat(2,1fr)}.hero{align-items:flex-start;flex-direction:column}.chartWrap{height:300px}.plotHead{flex-direction:column}}
</style></head><body><main class="shell">
<div class="eyebrow">Advantage Reward Modelling · Camera-only evaluation</div>
<div class="hero"><div><h1>Recovery is visible.</h1><p>Held-out human demonstrations, scored on interval direction, completion, and reconstructed task progress. Select a cohort or episode to inspect where the model advances, stalls, and recovers.</p></div><div id="status" class="status"></div></div>
<div class="controls"><div class="seg" id="splitCtl"><button data-v="val" class="active">Validation</button><button data-v="test">Test</button></div><div class="seg" id="filterCtl"><button data-v="all" class="active">All episodes</button><button data-v="reg">With regression</button><button data-v="clean">Without regression</button></div><div class="meta" id="meta"></div></div>
<section class="cards" id="cards"></section>
<section class="grid"><aside class="panel"><h2>Cohort performance</h2><table class="groupTable"><thead><tr><th>Cohort</th><th>N</th><th>Acc</th><th>−1 R</th><th>Outcome F1</th><th>MAE</th></tr></thead><tbody id="groups"></tbody></table><h2>Episodes</h2><div class="episodes" id="episodes"></div></aside>
<article class="panel"><div class="plotHead"><div><div class="eyebrow" id="epTag"></div><h2 id="epTitle"></h2></div><div class="stats" id="epStats"></div></div><div class="chartWrap"><canvas id="chart"></canvas><div class="tooltip" id="tip"></div></div><div class="legend"><span><i class="swatch" style="background:var(--orange)"></i>Annotated progress</span><span><i class="swatch" style="background:var(--cyan)"></i>ARM reconstruction</span><span><i class="swatch" style="background:var(--muted)"></i>Linear time ramp</span></div><div class="strip" id="strip"></div></article></section>
<div class="foot"><span id="run"></span><span>Interactive report · all data embedded · no network required</span></div>
</main><script id="arm-data" type="application/json">__PAYLOAD__</script><script>
const DATA=JSON.parse(document.getElementById('arm-data').textContent);let split='val',filter='all',selected=null;
const $=s=>document.querySelector(s),$$=s=>[...document.querySelectorAll(s)];const fmt=(v,n=3)=>v==null?'—':Number(v).toFixed(n);const pct=v=>v==null?'—':(100*v).toFixed(1)+'%';
function confusion(rows){const c=[[0,0,0],[0,0,0],[0,0,0]];rows.forEach(r=>r.evaluation.interval.confusion_matrix.counts.forEach((a,i)=>a.forEach((v,j)=>c[i][j]+=v)));return c}
function aggregate(rows){const c=confusion(rows),total=c.flat().reduce((a,b)=>a+b,0),tp=c[0][0]+c[1][1]+c[2][2];let f=[];for(let i=0;i<3;i++){const t=c[i][i],sup=c[i].reduce((a,b)=>a+b,0),pred=c.reduce((a,r)=>a+r[i],0),p=pred?t/pred:0,r=sup?t/sup:0;f.push(p+r?2*p*r/(p+r):0)}const sc=rows.reduce((a,r)=>{const x=r.evaluation.success.confusion;return {tp:a.tp+x.true_positive,fp:a.fp+x.false_positive,fn:a.fn+x.false_negative}}, {tp:0,fp:0,fn:0});const sf=2*sc.tp/(2*sc.tp+sc.fp+sc.fn)||0;const known=rows.filter(r=>r.prediction.success.gt!==null),oc=known.reduce((a,r)=>{const s=r.prediction.success;return {tp:a.tp+(s.predicted&&s.gt),fp:a.fp+(s.predicted&&!s.gt),fn:a.fn+(!s.predicted&&s.gt)}},{tp:0,fp:0,fn:0}),of=2*oc.tp/(2*oc.tp+oc.fp+oc.fn)||0;const frames=rows.reduce((a,r)=>a+r.evaluation.length,0);return {n:rows.length,acc:total?tp/total:null,macro:f.reduce((a,b)=>a+b,0)/3,neg:c[0].reduce((a,b)=>a+b,0)?c[0][0]/c[0].reduce((a,b)=>a+b,0):null,success:sf,outcome:of,spearman:mean(rows.map(r=>r.evaluation.progress.spearman).filter(v=>v!=null)),mae:frames?rows.reduce((a,r)=>a+r.evaluation.progress.mae*r.evaluation.length,0)/frames:null,ramp:frames?rows.reduce((a,r)=>a+r.evaluation.linear_time_ramp.mae*r.evaluation.length,0)/frames:null}}
function mean(a){return a.length?a.reduce((x,y)=>x+y,0)/a.length:null}function rows(){return DATA.splits[split].episodes}function shown(){return rows().filter(r=>filter==='all'||(filter==='reg')===r.evaluation.contains_regression)}
function renderCards(){const s=DATA.splits[split].summary;const checks=s.checks;$('#status').className='status '+(s.passed?'pass':'fail');$('#status').textContent=s.passed?'ALL 6 METRICS PASS':'METRIC BAR NOT MET';const keys=['interval_accuracy','interval_macro_f1','interval_regressive_recall','success_f1','progress_spearman','progress_mae_beats_linear_ramp'];$('#cards').innerHTML=keys.map(k=>{const c=checks[k];return `<div class="card ${c.passed?'pass':'fail'}"><div class="name">${c.metric}</div><div class="value">${fmt(c.value)}</div><div class="threshold">${c.comparison} ${fmt(c.threshold)} ${c.baseline!=null?'· ramp '+fmt(c.baseline):''}</div></div>`}).join('');$('#meta').textContent=`${s.interval.windows.toLocaleString()} windows · ${s.progress.frames.toLocaleString()} frames · stride ${DATA.splits[split].provenance.stride}`}
function renderGroups(){const all=rows(),groups=[['All',all],['Regression',all.filter(r=>r.evaluation.contains_regression)],['Clean',all.filter(r=>!r.evaluation.contains_regression)]];$('#groups').innerHTML=groups.map(([n,r])=>{const a=aggregate(r);return `<tr><td>${n}</td><td>${a.n}</td><td>${pct(a.acc)}</td><td>${pct(a.neg)}</td><td>${pct(a.outcome)}</td><td class="${a.mae<a.ramp?'good':'bad'}">${fmt(a.mae)}</td></tr>`}).join('')}
function renderList(){const rs=shown();if(!rs.length){$('#episodes').innerHTML='<div class="empty">No episodes in this cohort.</div>';selected=null;renderEpisode();return}if(!rs.some(r=>r.evaluation.episode_index===selected))selected=rs[0].evaluation.episode_index;$('#episodes').innerHTML=rs.map(r=>{const e=r.evaluation;return `<button class="ep ${e.episode_index===selected?'active':''}" data-id="${e.episode_index}"><span class="id">#${String(e.episode_index).padStart(2,'0')}</span><span><b>${pct(e.interval.accuracy)} interval</b><br><span class="mini">ρ ${fmt(e.progress.spearman)} · MAE ${fmt(e.progress.mae)}</span></span><span class="pill ${e.contains_regression?'reg':'clean'}">${e.contains_regression?'regression':'clean'}</span></button>`}).join('');$$('.ep').forEach(b=>b.onclick=()=>{selected=+b.dataset.id;renderList();renderEpisode()});renderEpisode()}
function renderEpisode(){const row=rows().find(r=>r.evaluation.episode_index===selected);if(!row){$('#epTitle').textContent='No episode selected';return}const e=row.evaluation,p=row.prediction;$('#epTag').textContent=`${split} · ${e.contains_regression?'with regression':'without regression'}`;$('#epTitle').textContent=`Episode ${String(e.episode_index).padStart(2,'0')}`;$('#epStats').innerHTML=`<span>Interval <b>${pct(e.interval.accuracy)}</b></span><span>−1 recall <b>${pct(e.interval.per_class['-1'].recall)}</b></span><span>Spearman <b>${fmt(e.progress.spearman)}</b></span><span>MAE <b>${fmt(e.progress.mae)}</b></span>`;draw(p);drawStrip(p.intervals)}
const colors={"-1":"#ff637a","0":"#647f87","1":"#65a8ff"};function drawStrip(intervals){if(!intervals.length){$('#strip').innerHTML='<div class="empty">No interval keyframes</div>';return}const track=a=>a.map(x=>`<i style="background:${colors[String(x)]}" title="${x===-1?'regressive':x===0?'stagnant':'progressive'}"></i>`).join('');$('#strip').innerHTML=`<div class="stripRow"><label>Truth</label><div class="stripTrack">${track(intervals.map(x=>x.gt_label))}</div></div><div class="stripRow"><label>ARM</label><div class="stripTrack">${track(intervals.map(x=>x.predicted_label))}</div></div>`}
function draw(p){const canvas=$('#chart'),box=canvas.getBoundingClientRect(),dpr=devicePixelRatio||1;canvas.width=box.width*dpr;canvas.height=box.height*dpr;const c=canvas.getContext('2d');c.scale(dpr,dpr);const W=box.width,H=box.height,m={l:44,r:16,t:18,b:28},w=W-m.l-m.r,h=H-m.t-m.b,n=p.gt_progress.length;c.clearRect(0,0,W,H);c.strokeStyle='#1e3943';c.lineWidth=1;c.font='10px system-ui';c.fillStyle='#78939a';for(let q=0;q<=4;q++){const y=m.t+h*q/4;c.beginPath();c.moveTo(m.l,y);c.lineTo(W-m.r,y);c.stroke();c.fillText((1-q/4).toFixed(2),8,y+3)}const line=(arr,color,width,dash=[])=>{c.strokeStyle=color;c.lineWidth=width;c.setLineDash(dash);c.beginPath();arr.forEach((v,i)=>{const x=m.l+w*i/Math.max(n-1,1),y=m.t+h*(1-v);i?c.lineTo(x,y):c.moveTo(x,y)});c.stroke();c.setLineDash([])};line([...Array(n)].map((_,i)=>i/(n-1)),'#647f87',1,[5,5]);line(p.gt_progress,'#ffb45b',2.5);line(p.predicted_progress,'#50e3c2',2.5);canvas.onmousemove=ev=>{const r=canvas.getBoundingClientRect(),x=ev.clientX-r.left,i=Math.max(0,Math.min(n-1,Math.round((x-m.l)/w*(n-1))));if(x<m.l||x>W-m.r){$('#tip').style.display='none';return}draw(p);const xx=m.l+w*i/(n-1);c.strokeStyle='#ffffff55';c.beginPath();c.moveTo(xx,m.t);c.lineTo(xx,m.t+h);c.stroke();const tip=$('#tip');tip.style.display='block';tip.style.left=Math.min(W-150,xx+9)+'px';tip.style.top='22px';tip.innerHTML=`frame <b>${i}</b><br>truth <b>${fmt(p.gt_progress[i])}</b><br>ARM <b>${fmt(p.predicted_progress[i])}</b>`};canvas.onmouseleave=()=>{$('#tip').style.display='none';draw(p)}}
function wire(id,setter){document.querySelector(id).onclick=e=>{if(e.target.tagName!=='BUTTON')return;setter(e.target.dataset.v);document.querySelectorAll(id+' button').forEach(b=>b.classList.toggle('active',b===e.target));selected=null;render()}}
function render(){renderCards();renderGroups();renderList();$('#run').textContent=`${DATA.run.name} · frame gap ${DATA.grid.delta_frames} · ${DATA.dataset.total_episodes} demonstrations`}
wire('#splitCtl',v=>split=v);wire('#filterCtl',v=>filter=v);addEventListener('resize',()=>renderEpisode());render();
</script></body></html>'''


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--val-report', type=Path, required=True)
    parser.add_argument('--test-report', type=Path, required=True)
    parser.add_argument('--artifact', type=Path, default=None,
                        help='One artifact containing both splits (legacy).')
    parser.add_argument('--val-artifact', type=Path, default=None)
    parser.add_argument('--test-artifact', type=Path, default=None)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    val_artifact = args.val_artifact or args.artifact
    test_artifact = args.test_artifact or args.artifact
    if val_artifact is None or test_artifact is None:
        parser.error('pass --artifact or both --val-artifact and '
                     '--test-artifact')
    payload = compact_payload(read_json(args.val_report),
                              read_json(args.test_report),
                              read_json(val_artifact),
                              read_json(test_artifact))
    encoded = json.dumps(payload, separators=(',', ':'), allow_nan=False)
    encoded = encoded.replace('</', '<\\/')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(HTML.replace('__PAYLOAD__', encoded),
                           encoding='utf-8')
    print(f'report written to {args.output} ({args.output.stat().st_size} bytes)')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
