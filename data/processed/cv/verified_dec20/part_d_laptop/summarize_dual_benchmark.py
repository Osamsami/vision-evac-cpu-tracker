"""Aggregate valid runs without treating incomplete/noisy groups as final timing."""
import argparse, json, math
from pathlib import Path
from datetime import datetime, timezone
import pandas as pd
import numpy as np

P=Path(__file__).resolve().parent
BASE=P.parent
ap=argparse.ArgumentParser(); ap.add_argument('folder'); args=ap.parse_args()
run=Path(args.folder).resolve()
assert run.is_relative_to(P) and run.name.startswith('dual_benchmark_')
cfg=json.loads((run/'config.json').read_text())
plan_path=run/'protocol_overnight_no_gate.json'
plan= json.loads(plan_path.read_text()) if plan_path.exists() else {'repeats_by_stride':{'1':3,'2':3,'3':3}}
repeats=plan['repeats_by_stride']
def read(p): return json.loads(p.read_text())
def valid(p, live=False):
    files=['before.json','after.json','live_timing.json'] if live else ['before.json','after.json','timing.json','accuracy.json']
    if not all((p/f).is_file() for f in files) or (p/'invalid_timing.json').exists(): return False
    return True  # measurement completeness only; load and power are context
rows=[]; acc=[]; live=[]
for backend in cfg['backends']:
    for stride in [1,2,3]:
        for rep in range(1,repeats[str(stride)]+1):
            parent=run/backend/f'stride{stride}_repeat{rep}'
            ps=[p for p in sorted(parent.glob('attempt_*')) if valid(p)]
            if not ps: continue
            p=ps[-1]; t=read(p/'timing.json'); a=read(p/'accuracy.json'); pre=read(p/'before.json'); post=read(p/'after.json')
            assert t['backend']==backend and t['stride']==stride and t['repeat']==rep and t['source_frames']==1530 and t['detector_calls']==len(range(0,1530,stride))
            assert t['seed']==cfg['seed'] and t['threads']==4 and t['imgsz']==640
            assert np.isclose(t['rtf'],1530/25/t['wall_s']) and np.isclose(t['end_to_end_fps'],1530/t['wall_s'])
            model_s=sum(t[k+'_ms_per_source_frame'] for k in ['preprocess','inference','postprocess'])*1530/1000
            assert np.isclose(t['detector_fps'],t['detector_calls']/model_s)
            hardware=f'laptop Intel Core i5-8250U; {backend}; 4 inference threads'
            t.update(hardware=hardware,source_file=str((p/'timing.json').relative_to(BASE)),idle_cpu_pct=pre['cpu_load_pct'],idle_total_cpu_pct=pre.get('total_cpu_load_pct',pre['cpu_load_pct']),idle_sample_count=pre.get('sample_count',1),idle_load_label=f"measured with background load {pre['cpu_load_pct']:.2f} percent",ac=pre['ac_plugged'],power_scheme=pre['power_scheme'],cpu_freq_before_mhz=pre['cpu_freq_mhz'],cpu_freq_after_mhz=post['cpu_freq_mhz'])
            rows.append(t)
            tr=a['tracking']; assert a['matched_gate_m']==.5 and a['model_seed']==cfg['seed'] and tr['frames_evaluated']==1530
            acc.append(dict(backend=backend,stride=stride,repeat=rep,seed=cfg['seed'],source_file=str((p/'accuracy.json').relative_to(BASE)),hardware=hardware,**{k:tr[k] for k in ['recall','precision','f1','idf1','mota','motp_m','id_switches','approach_density_mae_p_m2','flow_mae_p_s','pred_flow_p_s','queue_mae_people']},**{'detection_'+k:v for k,v in a['detection_on_actual_detector_frames'].items()}))
    ps=[p for p in sorted((run/backend/'live_300').glob('attempt_*')) if valid(p,True)]
    if ps:
        p=ps[-1]; t=read(p/'live_timing.json'); pre=read(p/'before.json')
        assert t['source_frames']==300 and np.isclose(t['rtf'],300/25/t['wall_s'])
        t.update(hardware=f'laptop Intel Core i5-8250U; {backend}; 4 inference threads',source_file=str((p/'live_timing.json').relative_to(BASE)),idle_cpu_pct=pre['cpu_load_pct'],idle_total_cpu_pct=pre.get('total_cpu_load_pct',pre['cpu_load_pct']),idle_sample_count=pre.get('sample_count',1),idle_load_label=f"measured with background load {pre['cpu_load_pct']:.2f} percent",ac=pre['ac_plugged'],power_scheme=pre['power_scheme']); live.append(t)

out=run/('summary_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')); out.mkdir()
d=pd.DataFrame(rows); a=pd.DataFrame(acc); l=pd.DataFrame(live)
d.to_csv(out/'laptop_repeat_timings.csv',index=False); a.to_csv(out/'laptop_repeat_accuracy.csv',index=False); l.to_csv(out/'live_decode_timing.csv',index=False)
summary=[]; slides=[]; acc_summary=[]
def add(method,metric,value,unit,source,n,notes,hardware):
    if pd.isna(value): return
    slides.append(dict(method=method,metric=metric,value=value,unit=unit,hardware=hardware,split='test',training_seeds=1,measurement_runs=n,source_file=str(source.relative_to(BASE)),source_row=method,scope='4D030 usable prefix',notes=notes))
if len(d):
    cols=[k for k in d.columns if k.endswith('_ms_per_source_frame') or k.endswith('_ms_per_detector_call') or k in ['detector_fps','end_to_end_fps','rtf','wall_s','additive_decode_cache_rtf_estimate']]
    for (backend,stride),g in d.groupby(['backend','stride']):
        expected=repeats[str(stride)]
        cv=g.rtf.std()/g.rtf.mean() if len(g)==expected else np.nan
        final=len(g)==expected
        r=dict(backend=backend,stride=stride,repeats=len(g),expected_repeats=expected,idle_cpu_pct_mean=g.idle_cpu_pct.mean(),idle_cpu_pct_max=g.idle_cpu_pct.max(),idle_load_labels='; '.join(f"repeat {int(x.repeat)}: {x.idle_cpu_pct:.2f}%" for x in g.itertuples()),rtf_cv=cv,status='verified complete; variability reported' if final else 'preliminary: incomplete repeats')
        for k in cols:
            r[k+'_mean']=g[k].mean(); r[k+'_sd']=g[k].std()
            if final:
                for stat,v in [('mean',g[k].mean()),('sd',g[k].std())]:
                    add(f'{backend} stride {stride}',k+'_'+stat,v,'frame/s' if k.endswith('fps') else 'x' if 'rtf' in k else 's' if k=='wall_s' else 'ms',out/'laptop_summary.csv',expected,'Lossless cached ROI; one-time original decode separate; additive RTF only estimate; '+r['idle_load_labels'],g.hardware.iloc[0])
        summary.append(r)
pd.DataFrame(summary).to_csv(out/'laptop_summary.csv',index=False)
if len(a):
    for (backend,stride),g in a.groupby(['backend','stride']):
        r=dict(backend=backend,stride=stride,repeats=len(g),seed=cfg['seed'],match_gate_m=.5)
        for k in g.select_dtypes('number').columns.difference(['stride','repeat','seed']):
            r[k+'_mean']=g[k].mean(); r[k+'_sd']=g[k].std()
            if len(g)==repeats[str(stride)]:
                add(f'{backend} stride {stride}',k+'_mean',r[k+'_mean'],'fraction' if k in ['recall','precision','f1','idf1','mota'] else 'm' if k=='motp_m' else 'count' if k=='id_switches' else 'as named',out/'laptop_accuracy_summary.csv',len(g),f'One training seed, {len(g)} runtime repeats; 0.50 m gate; 1530 usable frames',g.hardware.iloc[0])
        acc_summary.append(r)
pd.DataFrame(acc_summary).to_csv(out/'laptop_accuracy_summary.csv',index=False)
for r in live:
    for k,v in r.items():
        if isinstance(v,(float,int)) and not isinstance(v,bool) and (k.endswith('_ms_per_source_frame') or k in ['detector_fps','end_to_end_fps','rtf','wall_s']):
            add(r['backend']+' live 300 stride1',k,v,'ms' if k.endswith('_ms_per_source_frame') else 'x' if k=='rtf' else 's' if k=='wall_s' else 'frame/s',BASE/r['source_file'],1,'Separate live 300-frame timing; stage timers overlap; not full cached benchmark',r['hardware'])
pd.concat([pd.read_csv(P/'numbers_for_slides_colab_verified.csv'),pd.DataFrame(slides)],ignore_index=True).to_csv(out/'numbers_for_slides.csv',index=False)
print('Summary',out,'valid cached repeats',len(rows),'live',len(live),'stable groups',sum(x['status'].startswith('verified complete') for x in summary))
