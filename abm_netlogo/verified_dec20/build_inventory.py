from pathlib import Path
import csv,re,json
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'data/processed/netlogo/verified_dec20'
SRC=ROOT/'data/raw/juelich_2021/trajectories'
TRAIN={'4D010','4D050','4D080','4D090','4D120','4D130','4D200','4D300'}
VALID={'4D020','4D040','4D070','4D110'}
TEST={'4D030','4D060','4D100','4D210','4D340'}
assert not (TRAIN&VALID or TRAIN&TEST or VALID&TEST)
rows=[]
for path in sorted(SRC.glob('4D*.txt')):
    m=re.fullmatch(r'(4D\d+)_w(\d+)_l(\d+)_(h\d+|he)(?:_(\w+))?',path.stem)
    assert m,path
    run,w,length,h,suffix=m.groups()
    with path.open(encoding='utf-8',errors='replace') as f:
        header=[next(f).strip() for _ in range(5)]
    assert '25 fps' in header[2] and 'id frame x/m y/m' in header[4]
    split='train' if run in TRAIN else 'validation' if run in VALID else 'test' if run in TEST else 'excluded'
    reason='predeclared width/motivation mix; no trajectory outcomes used' if split!='excluded' else 'special suffix or he condition; not pooled with ordinary h0/h1/h2 recordings'
    cv_split={'4D010':'train','4D020':'validation','4D030':'test'}.get(run,'no CV video')
    video=SRC.parent/'videos'/f'{path.stem}.mp4'
    assert cv_split=='no CV video' or (split==cv_split and video.is_file())
    rows.append(dict(recording=path.stem,run_id=run,width_m=int(w)/100,neck_length_m=int(length)/100,motivation=h,special_suffix=suffix or '',
        abm_split=split,cv_split=cv_split,fps=25,trajectory_path=path.relative_to(ROOT).as_posix(),local_video_path=video.relative_to(ROOT).as_posix() if video.is_file() else '',bytes=path.stat().st_size,split_reason=reason))
assert len(rows)==24 and sum(r['abm_split']=='train' for r in rows)==8 and sum(r['abm_split']=='validation' for r in rows)==4 and sum(r['abm_split']=='test' for r in rows)==5
with (OUT/'recording_inventory_split.csv').open('x',newline='',encoding='utf8') as f:
    writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
config=dict(inventory_path='data/processed/netlogo/verified_dec20/recording_inventory_split.csv',
    fps=25,frames_per_tick=5,tick_seconds=.2,calibration_max_ticks=150,min_ticks=50,flow_gate_m=0.0,cv_comparison_gate_m=1.0,
    domain=dict(x_min=-6.39,x_max=1.,y_min=-3.36,y_max=2.88),
    fixed_seeds=[11,29,47,71,101],
    parameter_candidates=[dict(key='base',desired_speed_m_s=1.1,min_spacing_m=.36),dict(key='slow',desired_speed_m_s=.9,min_spacing_m=.36),
       dict(key='fast',desired_speed_m_s=1.3,min_spacing_m=.36),dict(key='tight',desired_speed_m_s=1.1,min_spacing_m=.30),dict(key='wide',desired_speed_m_s=1.1,min_spacing_m=.42)],
    calibration_objective='mean across training recordings and seeds of 0.5*queue_MAE/max(1,observed_peak_queue)+0.5*gate_cumulative_MAE/max(1,observed_gate_total)',
    baseline='Q=k*w; k=sum(w*Q)/sum(w^2), training recordings only, gate x=0m, actual aligned duration',
    cv_comparison={'recording':'4D030_w080_l200_h0','clip':'C05','start_frame':300,'end_boundary_frame':550,'ticks':50,'width_m':.8,'neck_length_m':2.0,
       'sources':['petrack','video_wholeframe','green_hat','fine_tuned_seed123','tiles3']},status='prepared; not executed')
with (OUT/'protocol.json').open('x',encoding='utf8') as f:json.dump(config,f,indent=2)
print('Prepared inventory:',len(rows),'8 training, 4 validation, 5 test, 7 special excluded; no trajectory bodies read')
