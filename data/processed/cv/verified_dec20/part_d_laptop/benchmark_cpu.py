"""Verified-dec20 CPU benchmark: frozen 4-tile detector, exact ONNX, one source decode."""
from pathlib import Path
import os, sys, json, time, math, queue, threading, argparse, subprocess, hashlib, shutil
from datetime import datetime, timezone
from types import SimpleNamespace
from collections import defaultdict
P=Path(__file__).resolve().parent
BASE=P.parent
ROOT=BASE.parents[3]
SRC=BASE/'part_d_colab_20261219T135214654091Z'
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[k]='4'
os.environ['YOLO_CONFIG_DIR']=str(P/'ultralytics_config')
os.environ['WANDB_MODE']='disabled'
os.environ['HF_HUB_DISABLE_TELEMETRY']='1'
if (P/'dependencies').is_dir(): sys.path.insert(0,str(P/'dependencies'))
sys.path.insert(0,str(ROOT/'cv'))
import numpy as np
import pandas as pd
import cv2, psutil
import onnxruntime as ort
from scipy.optimize import linear_sum_assignment
from colab_runtime import nms,iou,track,positions,DET,TRACK,Detector
from mapping import pixels_to_world
from evaluate_unified import APPROACH,MATCH_DISTANCE_M,load_ground_truth,evaluate_trajectories,detection_scores
cv2.setNumThreads(1)
D=json.loads((SRC/'deployment/deployment_config.json').read_text())
F=json.loads((SRC/'frozen_selection.json').read_text())
COEF=np.asarray(json.loads((SRC/'mapping_train_only.json').read_text())['coefficients'])
ROI=tuple(D['roi'])
TILES=[tuple(t) for t in D['tiles']]
FRAMES=list(range(1530))
FPS=25.0
SHAPE=(len(FRAMES),ROI[3]-ROI[1],ROI[2]-ROI[0],3)
MODEL=SRC/'deployment/selected.onnx'
PT=SRC/'deployment/selected.pt'
SPECS=pd.read_csv(SRC/'recordings.csv').set_index('split')
VIDEO=ROOT/SPECS.loc['test','video_path']
HARDWARE='laptop CPU Intel Core i5-8250U (4 physical cores/8 logical; ORT intra-op 4, inter-op 1)'
def sha(p):
    with Path(p).open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def jwrite(path,d):
    with Path(path).open('x',encoding='utf-8') as f: json.dump(d,f,indent=2,default=str)
def stamp():
    return datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
def power_state(interval=5):
    battery=psutil.sensors_battery()
    freq=psutil.cpu_freq()
    scheme=subprocess.run(['powercfg','/GETACTIVESCHEME'],capture_output=True,text=True,check=False).stdout.strip()
    return dict(time_utc=datetime.now(timezone.utc).isoformat(),cpu_load_pct=psutil.cpu_percent(interval=interval),
                ac_plugged=None if battery is None else battery.power_plugged,battery_pct=None if battery is None else battery.percent,
                available_ram_bytes=psutil.virtual_memory().available,power_scheme=scheme,cpu_freq_mhz=None if freq is None else freq.current)
class OrtBackend:
    def __init__(self):
        opt=ort.SessionOptions()
        opt.intra_op_num_threads=4; opt.inter_op_num_threads=1
        opt.execution_mode=ort.ExecutionMode.ORT_SEQUENTIAL
        opt.graph_optimization_level=ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.s=ort.InferenceSession(str(MODEL),sess_options=opt,providers=['CPUExecutionProvider'])
        self.input=self.s.get_inputs()[0].name
        assert self.s.get_inputs()[0].shape==[1,3,640,640]
        assert self.s.get_outputs()[0].shape==[1,5,8400]
    def __call__(self,x): return self.s.run(None,{self.input:x})[0]
class OvBackend:
    def __init__(self,xml):
        import openvino as ov
        self.compiled=ov.Core().compile_model(str(xml),'CPU',{'INFERENCE_NUM_THREADS':4,'NUM_STREAMS':1,'PERFORMANCE_HINT':'LATENCY','INFERENCE_PRECISION_HINT':'f32'})
    def __call__(self,x): return np.asarray(self.compiled([x])[self.compiled.output(0)])
def preprocess(im,tile):
    x,y,x2,y2=tile
    bgr=im[y-ROI[1]:y2-ROI[1],x-ROI[0]:x2-ROI[0]]
    rgb=cv2.cvtColor(cv2.resize(bgr,(640,640),interpolation=cv2.INTER_LINEAR),cv2.COLOR_BGR2RGB)
    return np.ascontiguousarray(rgb.transpose(2,0,1)[None],dtype=np.float32)/255.
def postprocess(raw,tile):
    r=np.asarray(raw)
    assert r.shape==(1,5,8400),r.shape
    xywh=r[0,:4].T
    s=r[0,4]
    mask=s>D['min_conf']
    xywh=xywh[mask]
    xyxy=np.column_stack([xywh[:,:2]-xywh[:,2:]/2,xywh[:,:2]+xywh[:,2:]/2])
    boxes=nms(np.column_stack([xyxy,s[mask]]),D['nms_iou'])[:500]
    x,y,x2,y2=tile
    boxes[:,:4]=np.clip(boxes[:,:4],0,640)*np.array([(x2-x)/640,(y2-y)/640,(x2-x)/640,(y2-y)/640])+np.array([x,y,x,y])
    return boxes
def predict(im,backend,stages=None):
    rows=[]
    if stages is None: stages=defaultdict(float)
    for t in TILES:
        a=time.perf_counter(); x=preprocess(im,t); stages['preprocess']+=time.perf_counter()-a
        a=time.perf_counter(); y=backend(x); stages['inference']+=time.perf_counter()-a
        a=time.perf_counter(); rows.extend(postprocess(y,t)); stages['postprocess']+=time.perf_counter()-a
    a=time.perf_counter(); final=nms(rows,D['nms_iou']); stages['postprocess']+=time.perf_counter()-a
    return final
def compare(a,b):
    z=iou(a[:,:4],b[:,:4])
    ia,ib=linear_sum_assignment(1-z) if z.size else (np.array([],int),np.array([],int))
    hits=z[ia,ib]>=.9
    return dict(reference_count=len(a),candidate_count=len(b),matches_iou90=int(hits.sum()),
                matched_fraction=float(hits.sum()/max(len(a),len(b),1)),mean_iou=float(z[ia,ib][hits].mean()) if hits.any() else None,
                mean_abs_conf_delta=float(np.abs(a[ia[hits],4]-b[ib[hits],4]).mean()) if hits.any() else None)
def parity():
    folder=P/('parity_'+stamp());folder.mkdir()
    import torch
    torch.set_num_threads(4)
    from ultralytics import settings
    settings.update({k:False for k in ['sync','wandb','mlflow','neptune','comet','clearml','hub','tensorboard','raytune','dvc'] if k in settings})
    assert sha(PT)==D['pt_sha256']
    cache=np.load(BASE/'colab_smoke/frame_cache/roi.npy',mmap_mode='r')
    ref=Detector(PT,640,device='cpu',conf=D['min_conf'],batch_tiles=False)
    backend=OrtBackend()
    ov_status={'status':'not attempted: OpenVINO package unavailable'}
    ov_backend=None
    try:
        import openvino as ov
        xml=folder/'selected.xml'
        model=ov.convert_model(str(MODEL))
        ov.save_model(model,str(xml),compress_to_fp16=False)
        ov_backend=OvBackend(xml)
        ov_status={'status':'IR created; parity pending','version':ov.__version__,'xml':str(xml),'xml_sha256':sha(xml),'bin_sha256':sha(xml.with_suffix('.bin'))}
    except Exception as e:
        ov_status={'status':'not verified','error':repr(e)}
    records=[]
    for f in range(3):
        im=np.asarray(cache[f])
        a=ref(im); b=predict(im,backend)
        records.append(dict(frame=f,comparison='PyTorch vs ONNX',**compare(a,b)))
        if ov_backend is not None:
            c=predict(im,ov_backend)
            records.append(dict(frame=f,comparison='ONNX vs OpenVINO',**compare(b,c)))
    tab=pd.DataFrame(records);tab.to_csv(folder/'parity.csv',index=False,mode='x')
    passing=bool(tab[tab.comparison=='PyTorch vs ONNX'].matched_fraction.ge(.99).all())
    op=tab[tab.comparison=='ONNX vs OpenVINO']
    if len(op):
        ov_status['status']='verified parity on 3 validation frames' if op.matched_fraction.ge(.99).all() else 'parity failed'
    jwrite(folder/'receipt.json',dict(hardware=HARDWARE,selected_seed=D['seed'],onnx_sha256=sha(MODEL),pt_sha256=sha(PT),ort_version=ort.__version__,onnx_parity_pass=passing,openvino=ov_status))
    print(tab.to_string(index=False));print('Parity',passing,'OpenVINO',ov_status['status'],'folder',folder,flush=True)
    if not passing: raise RuntimeError('ONNX parity failed; do not benchmark until reviewed')
def create_cache(memory=False):
    cache_folder=P/('cache_'+stamp())
    cache_folder.mkdir()
    required=math.prod(SHAPE)
    if memory:
        if psutil.virtual_memory().available<required+1024**3: raise MemoryError('Cannot retain exact uncompressed ROI in RAM')
        data=np.empty(SHAPE,np.uint8)
    else:
        if shutil.disk_usage(cache_folder).free<required+3*1024**3: raise OSError('Insufficient local disk for exact ROI cache')
        data=np.lib.format.open_memmap(cache_folder/'roi.npy',mode='w+',dtype=np.uint8,shape=SHAPE)
    stats=defaultdict(float); err=[]
    def reader():
        cap=cv2.VideoCapture(str(VIDEO))
        try:
            assert abs(cap.get(cv2.CAP_PROP_FPS)-FPS)<.01
            for f in FRAMES:
                a=time.perf_counter();ok,im=cap.read();stats['decode']+=time.perf_counter()-a
                if not ok or im.shape!=(3000,4000,3): raise RuntimeError(f'Video read failed at {f}')
                a=time.perf_counter();roi=im[ROI[1]:ROI[3],ROI[0]:ROI[2]];data[f]=roi;stats['crop_cache_write']+=time.perf_counter()-a
                if (f+1)%250==0: print('One-time decoded',f+1,'/',len(FRAMES),flush=True)
        except Exception as e: err.append(e)
        finally: cap.release()
    a=time.perf_counter(); t=threading.Thread(target=reader);t.start();t.join()
    if err: raise err[0]
    if isinstance(data,np.memmap): data.flush()
    stats['wall_s']=time.perf_counter()-a
    info=dict(mode='ram' if memory else 'mmap',shape=SHAPE,source_frames=len(FRAMES),video_path=str(VIDEO.relative_to(ROOT)),video_sha256=sha(VIDEO),
              fps=FPS,**stats)
    jwrite(cache_folder/'cache_info.json',info)
    print('Cache ready',cache_folder,info,flush=True)
    return data,info,cache_folder
def load_cache(path):
    info=json.loads((path/'cache_info.json').read_text())
    data=np.load(path/'roi.npy',mmap_mode='r')
    assert tuple(data.shape)==SHAPE and info['source_frames']==len(FRAMES)
    return data,info,path
def pipeline(data,backend,stride,run_folder,cache_info,backend_name,repeat):
    stages=defaultdict(float); q=queue.Queue(maxsize=2); err=[]
    selected=FRAMES[::stride]
    def reader():
        try:
            for f in selected:
                a=time.perf_counter();im=np.array(data[f],copy=True);stages['cache_read']+=time.perf_counter()-a
                q.put((f,im))
        except Exception as e: err.append(e)
        finally: q.put(None)
    a=time.perf_counter()
    th=threading.Thread(target=reader,daemon=True);th.start()
    rows=[]
    while True:
        item=q.get()
        if item is None: break
        f,im=item
        result=predict(im,backend,stages)
        rows.extend((f,*b) for b in result)
        if (f//stride+1)%250==0: print(backend_name,'stride',stride,'repeat',repeat,'detector calls',f//stride+1,'/',len(selected),flush=True)
    th.join()
    if err: raise err[0]
    a_track=time.perf_counter()
    det=pd.DataFrame(rows,columns=DET)
    traj=track(det,FRAMES,COEF,F['tracker'],stride)
    stages['tracking']=time.perf_counter()-a_track
    a_serial=time.perf_counter()
    det.to_csv(run_folder/'detections.csv',index=False,mode='x')
    traj.to_csv(run_folder/'tracks.csv',index=False,mode='x')
    stages['serialisation']=time.perf_counter()-a_serial
    wall=time.perf_counter()-a
    # Actual cached pipeline wall excludes original source decode/crop cache creation.
    sumdet=sum(stages[k] for k in ['preprocess','inference','postprocess'])
    timing=dict(hardware=HARDWARE,backend=backend_name,stride=stride,repeat=repeat,seed=D['seed'],threads=4,imgsz=640,
         source_frames=len(FRAMES),detector_calls=len(selected),cache_storage=cache_info['mode'],
         timing_scope='cached lossless ROI to full trajectories and CSV; background cache reader; original video decoded once separately',
         decode_once_ms_per_source_frame=1000*cache_info['decode']/len(FRAMES),
         crop_cache_once_ms_per_source_frame=1000*cache_info['crop_cache_write']/len(FRAMES),
         source_decode_cache_once_wall_s=cache_info['wall_s'],wall_s=wall,
         detector_fps=len(selected)/sumdet,end_to_end_fps=len(FRAMES)/wall,rtf=len(FRAMES)/FPS/wall,
         additive_decode_cache_rtf_estimate=(len(FRAMES)/FPS)/(wall+cache_info['wall_s']))
    for k,s in stages.items(): timing[k+'_ms_per_source_frame']=1000*s/len(FRAMES)
    for k in ['preprocess','inference','postprocess']:timing[k+'_ms_per_detector_call']=1000*stages[k]/len(selected)
    jwrite(run_folder/'timing.json',timing)
    return det,traj,timing
def accuracy(det,traj,stride,run_folder):
    gt=load_ground_truth(ROOT/SPECS.loc['test','trajectory_path'],0,1529)
    m=evaluate_trajectories(gt,traj,start_frame=0,end_frame=1529,approach_box=APPROACH,width_m=.8,fps=FPS,split='test',clip_id='full_usable',method='selected_export',recording=SPECS.loc['test','recording'])
    m['roi_partial_neck_density_diagnostic_mae_p_m2']=m.pop('neck_density_mae_p_m2')
    m['neck_density_mae_p_m2']=None
    m['neck_density_status']='undefined: full neck outside ROI'
    m['stride']=stride
    obs=positions(det[det.conf>=F['operating_conf']],COEF)
    d=detection_scores(gt,obs,FRAMES[::stride],APPROACH)
    d_common=detection_scores(gt,obs,list(range(0,1530,math.lcm(stride,5))),APPROACH)
    jwrite(run_folder/'accuracy.json',dict(tracking=m,detection_on_actual_detector_frames=d,common_sample_detection_subset=d_common,
            source='actual exact selected export',model_seed=D['seed'],matched_gate_m=MATCH_DISTANCE_M))
def run(args):
    assert args.confirm_ready, 'Timing must be explicitly confirmed by owner'
    import torch
    torch.set_num_threads(4)
    folder=P/('benchmark_'+stamp());folder.mkdir()
    pre=power_state()
    jwrite(folder/'initial_conditions.json',pre)
    if pre['ac_plugged'] is not True or pre['cpu_load_pct']>10:
        raise RuntimeError(f"Preflight blocked; CPU load={pre['cpu_load_pct']}%, AC={pre['ac_plugged']}. Close apps, plug in, retry.")
    backend=OrtBackend() if args.backend=='onnxruntime' else OvBackend(Path(args.xml))
    if args.cache is None: data,info,cache_folder=create_cache(args.ram)
    else: data,info,cache_folder=load_cache(Path(args.cache))
    jwrite(folder/'benchmark_config.json',dict(hardware=HARDWARE,backend=args.backend,seed=D['seed'],model_sha256=sha(MODEL),onnxruntime=ort.__version__,
             cache_folder=str(cache_folder),strides=args.strides,repeats=args.repeats,tracker=F['tracker'],position_gate_m=.5))
    for stride in args.strides:
        for repeat in range(1,args.repeats+1):
            sub=folder/f'stride{stride}_repeat{repeat}';sub.mkdir()
            # Warm up backend and tracker outside timing; then recheck idle conditions.
            warm=predict(np.asarray(data[0]),backend)
            track(pd.DataFrame([(0,*b) for b in warm],columns=DET),[0],COEF,F['tracker'],1)
            time.sleep(3)
            pre=power_state(5)
            jwrite(sub/'before.json',pre)
            if pre['ac_plugged'] is not True or pre['cpu_load_pct']>10:
                print('STOP: background load',pre['cpu_load_pct'],'AC',pre['ac_plugged'],'at stride',stride,'repeat',repeat,flush=True);return
            print('Starting',args.backend,'stride',stride,'repeat',repeat,'load',pre['cpu_load_pct'],'AC',pre['ac_plugged'],flush=True)
            det,traj,row=pipeline(data,backend,stride,sub,info,args.backend,repeat)
            after=power_state(0)
            jwrite(sub/'after.json',after)
            if after['ac_plugged'] is not True or after['power_scheme']!=pre['power_scheme']:
                jwrite(sub/'invalid_timing.json',dict(reason='AC or power scheme changed'))
                print('STOP: power condition changed',flush=True);return
            accuracy(det,traj,stride,sub)
            print('Done',stride,repeat,'wall_s',row['wall_s'],'RTF',row['rtf'],flush=True)
            del det,traj
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--parity',action='store_true')
    p.add_argument('--confirm-ready',action='store_true')
    p.add_argument('--cache')
    p.add_argument('--ram',action='store_true')
    p.add_argument('--backend',choices=['onnxruntime','openvino'],default='onnxruntime')
    p.add_argument('--xml')
    p.add_argument('--strides',type=int,nargs='+',default=[1,2,3])
    p.add_argument('--repeats',type=int,default=3)
    args=p.parse_args()
    if args.parity: parity()
    else: run(args)
