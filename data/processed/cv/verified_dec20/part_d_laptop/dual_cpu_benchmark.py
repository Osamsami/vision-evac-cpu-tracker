"""Run both verified CPU backends against one lossless ignored ROI cache, with guarded resumes."""
from pathlib import Path
import sys, os, time, json, shutil, threading, queue, subprocess, math, gc, argparse, statistics
from collections import defaultdict
import numpy as np
import pandas as pd
import psutil, cv2
import benchmark_cpu as b

P=b.P; BASE=b.BASE; ROOT=b.ROOT
CACHE_PARENT=BASE/'label_data'
PARITY=P/'parity_20261219T163401400666Z'
receipt=json.loads((PARITY/'receipt.json').read_text())
BACKENDS=['onnxruntime']
if receipt['openvino']['status']=='verified parity on 3 validation frames':
    BACKENDS.append('openvino')
    assert b.sha(PARITY/'selected.xml')==receipt['openvino']['xml_sha256']
    assert b.sha(PARITY/'selected.bin')==receipt['openvino']['bin_sha256']
assert b.sha(b.MODEL)==receipt['onnx_sha256'] and receipt['onnx_parity_pass']
def write(p,obj): b.jwrite(p,obj)
def check_power(folder,tag):
    samples=[]
    proc=psutil.Process()
    for attempt in range(5):
        c0=proc.cpu_times(); t0=time.perf_counter()
        total=psutil.cpu_percent(5)
        elapsed=time.perf_counter()-t0; c1=proc.cpu_times()
        own=100*((c1.user+c1.system)-(c0.user+c0.system))/(elapsed*(psutil.cpu_count() or 1))
        state=b.power_state(0)
        state.update(cpu_load_pct=max(0.,total-own),total_cpu_load_pct=total,benchmark_process_cpu_pct=own)
        samples.append(state)
    state=dict(samples[-1])
    state.update(cpu_load_pct=statistics.median(x['cpu_load_pct'] for x in samples),
                 total_cpu_load_pct=statistics.median(x['total_cpu_load_pct'] for x in samples),
                 benchmark_process_cpu_pct=statistics.median(x['benchmark_process_cpu_pct'] for x in samples),
                 sample_count=len(samples),sample_interval_seconds=5,statistic='median',
                 measurement='5 five-second samples; system minus benchmark process normalized by logical core count; Windows processes retained')
    state['idle_load_label']=f"measured with background load {state['cpu_load_pct']:.2f} percent"
    write(folder/(tag+'_samples.json'),samples); write(folder/(tag+'.json'),state)
    print('Preflight',tag,'background median',round(state['cpu_load_pct'],2),'total median',round(state['total_cpu_load_pct'],2),'AC',state['ac_plugged'],'label',state['idle_load_label'],flush=True)
    return state
def safe_cache(parent,path):
    path=path.resolve()
    assert path.is_relative_to(parent.resolve()) and path.parent==parent.resolve() and path.name.startswith('_part_d_cache_')
    relative=path.relative_to(ROOT)
    ret=subprocess.run(['git','check-ignore','--quiet',str(relative/'roi.npy')],cwd=ROOT,capture_output=True)
    assert ret.returncode==0,'Cache is not ignored by Git'
    return path

def create_cache(folder):
    target=safe_cache(CACHE_PARENT,CACHE_PARENT/('_part_d_cache_'+b.stamp()))
    free=shutil.disk_usage(CACHE_PARENT).free
    required=math.prod(b.SHAPE)
    print('Cache disk budget',free/1e9,'GB; need',required/1e9,'GB; minimum free 15 GiB',flush=True)
    if free<max(15*2**30,required+3*2**30): raise OSError('STOP: not enough free disk for cache')
    target.mkdir(exist_ok=False)
    write(folder/'cache_path.json',dict(cache_directory=str(target),bytes=required,initial_free_bytes=free,git_ignored=True))
    data=np.lib.format.open_memmap(target/'roi.npy',mode='w+',dtype=np.uint8,shape=b.SHAPE)
    stages=defaultdict(float); err=[]
    def decoder():
        cap=cv2.VideoCapture(str(b.VIDEO))
        try:
            assert abs(cap.get(cv2.CAP_PROP_FPS)-b.FPS)<.01
            for f in b.FRAMES:
                a=time.perf_counter();ok,im=cap.read();stages['decode']+=time.perf_counter()-a
                if not ok or im.shape!=(3000,4000,3): raise RuntimeError(f'Video read failed at {f}')
                a=time.perf_counter()
                data[f]=im[b.ROI[1]:b.ROI[3],b.ROI[0]:b.ROI[2]]
                stages['crop_cache_write']+=time.perf_counter()-a
                if (f+1)%250==0: print('One-time decoded',f+1,'/1530',flush=True)
        except Exception as exc: err.append(exc)
        finally: cap.release()
    a=time.perf_counter(); worker=threading.Thread(target=decoder);worker.start();worker.join()
    if err: raise err[0]
    data.flush()
    info=dict(mode='mmap',shape=b.SHAPE,source_frames=len(b.FRAMES),fps=b.FPS,video_path=str(b.VIDEO.relative_to(ROOT)),
              decode_scope='OpenCV VideoCapture.read includes compressed-source I/O and decoding (not isolated)',wall_s=time.perf_counter()-a,**stages,
              git_ignored=True,free_before_bytes=free,cache_path=str(target))
    write(folder/'cache_info.json',info)
    write(target/'cache_info.json',info)
    print('Lossless cache ready',target,'one-time seconds',info['wall_s'],flush=True)
    return data,info,target
def finish_cache(data,target,folder):
    target=safe_cache(CACHE_PARENT,target)
    # Close Windows mmap, then delete only this uniquely named cache and its own metadata.
    data._mmap.close()
    gc.collect()
    for name in ['roi.npy','cache_info.json']:
        p=target/name
        assert p.resolve().parent==target
        if p.is_file(): p.unlink()
    target.rmdir()
    write(folder/'cache_cleanup.json',dict(cache_directory=str(target),removed=not target.exists(),free_after_bytes=shutil.disk_usage(CACHE_PARENT).free))
    print('Ignored cache deleted. Receipt and measured results retained.',flush=True)

def backend_for(name):
    return b.OrtBackend() if name=='onnxruntime' else b.OvBackend(PARITY/'selected.xml')

def live_run(backend,name,folder,n=300):
    """FFmpeg streaming source via measured compressed file reads; decode/crop output wait measured separately.
    Stage timers overlap, so use actual wall, not their sum. No extra disk read pass."""
    import imageio_ffmpeg
    ffmpeg=imageio_ffmpeg.get_ffmpeg_exe()
    w,h=b.ROI[2]-b.ROI[0],b.ROI[3]-b.ROI[1]
    size=w*h*3
    command=[ffmpeg,'-hide_banner','-loglevel','error','-threads','2','-i','pipe:0','-an','-sn','-vf',f'format=bgr24,crop={w}:{h}:{b.ROI[0]}:{b.ROI[1]}:exact=1',
             '-frames:v',str(n),'-f','rawvideo','-pix_fmt','bgr24','pipe:1']
    stages=defaultdict(float);q=queue.Queue(maxsize=2); errors=[]; feed_errors=[]; counts=defaultdict(int)
    # Write only project-local diagnostic file; feed may hit BrokenPipe after required frames.
    log=folder/'ffmpeg_stderr.txt'
    with log.open('x',encoding='utf-8') as errfile:
        a=time.perf_counter()
        proc=subprocess.Popen(command,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=errfile,bufsize=0)
        def feed():
            try:
                with b.VIDEO.open('rb') as f:
                    while True:
                        t=time.perf_counter(); chunk=f.read(262144);stages['compressed_disk_read']+=time.perf_counter()-t
                        if not chunk: break
                        counts['compressed_source_bytes_read']+=len(chunk)
                        t=time.perf_counter()
                        try:
                            view=memoryview(chunk)
                            while view:
                                x=proc.stdin.write(view)
                                if not x: break
                                view=view[x:]
                        except BrokenPipeError: break
                        stages['decoder_input_pipe_write_wait']+=time.perf_counter()-t
            except Exception as e: feed_errors.append(e)
            finally:
                try: proc.stdin.close()
                except (OSError,BrokenPipeError): pass
        def decode_read():
            try:
                for f in range(n):
                    dest=bytearray(size); view=memoryview(dest); got=0
                    t=time.perf_counter()
                    while got<size:
                        k=proc.stdout.readinto(view[got:])
                        if not k: raise EOFError(f'FFmpeg output ended at frame {f}, bytes {got}/{size}')
                        got+=k
                    stages['decode_crop_output_pipe_wait']+=time.perf_counter()-t
                    q.put((f,np.frombuffer(dest,dtype=np.uint8).reshape(h,w,3)))
            except Exception as e: errors.append(e)
            finally: q.put(None)
        feeder=threading.Thread(target=feed,daemon=True);reader=threading.Thread(target=decode_read,daemon=True)
        feeder.start();reader.start();rows=[]
        try:
            while True:
                item=q.get()
                if item is None: break
                f,im=item
                result=b.predict(im,backend,stages)
                rows.extend((f,*box) for box in result)
                counts['frames']+=1
                if (f+1)%100==0: print('Live',name,f+1,'/',n,flush=True)
            reader.join()
            if errors or feed_errors: raise RuntimeError(str(errors+feed_errors))
            assert counts['frames']==n
            code=proc.wait(timeout=30)
            feeder.join(timeout=30)
            if code!=0: raise RuntimeError(f'FFmpeg exit status {code}')
        except BaseException:
            proc.kill()
            proc.wait()
            raise
        t=time.perf_counter()
        det=pd.DataFrame(rows,columns=b.DET)
        traj=b.track(det,list(range(n)),b.COEF,b.F['tracker'],1)
        stages['tracking']=time.perf_counter()-t
        t=time.perf_counter()
        det.to_csv(folder/'detections.csv',index=False,mode='x');traj.to_csv(folder/'tracks.csv',index=False,mode='x')
        stages['serialisation']=time.perf_counter()-t
        wall=time.perf_counter()-a
    model_s=sum(stages[k] for k in ('preprocess','inference','postprocess'))
    report=dict(hardware=b.HARDWARE,backend=name,scope='live FFmpeg source bytes -> 2-thread decoder/crop -> exact four-tile detector + tracker + CSV; stride 1',
                source_frames=n,detector_calls=n,source_fps=b.FPS,threads=4,decoder_threads=2,wall_s=wall,detector_fps=n/model_s,
                end_to_end_fps=n/wall,rtf=n/b.FPS/wall,compressed_source_bytes_read=counts['compressed_source_bytes_read'],
                note='File.read wall includes OS cache effects, not physical disk service time. Decoder/crop raw-pipe wait includes decode plus dependent I/O and pipe scheduling; these overlap, not additive. Model times independent.')
    for k,v in stages.items(): report[k+'_ms_per_source_frame']=v*1000/n
    write(folder/'live_timing.json',report)
    print('Live timing',name,'wall',wall,'RTF',report['rtf'],flush=True)
    return report
def cv2_live_fallback(backend,name,folder,n=300):
    """Fallback if MP4 isn't streamable via FFmpeg stdin; combined disk/decode is reported honestly."""
    stages=defaultdict(float);q=queue.Queue(maxsize=2); errors=[]
    def read():
        cap=cv2.VideoCapture(str(b.VIDEO))
        try:
            for f in range(n):
                t=time.perf_counter(); ok,im=cap.read();stages['source_read_plus_decode']+=time.perf_counter()-t
                if not ok: raise EOFError(f)
                t=time.perf_counter(); roi=im[b.ROI[1]:b.ROI[3],b.ROI[0]:b.ROI[2]].copy();stages['crop']+=time.perf_counter()-t
                q.put((f,roi))
        except Exception as e: errors.append(e)
        finally: cap.release();q.put(None)
    a=time.perf_counter(); worker=threading.Thread(target=read,daemon=True);worker.start();rows=[];count=0
    while True:
        item=q.get()
        if item is None: break
        f,im=item; rows.extend((f,*r) for r in b.predict(im,backend,stages));count+=1
        if count%100==0: print('Live fallback',name,count,'/',n,flush=True)
    worker.join()
    if errors: raise RuntimeError(str(errors))
    assert count==n
    t=time.perf_counter();det=pd.DataFrame(rows,columns=b.DET);traj=b.track(det,list(range(n)),b.COEF,b.F['tracker'],1);stages['tracking']=time.perf_counter()-t
    t=time.perf_counter();det.to_csv(folder/'detections.csv',index=False,mode='x');traj.to_csv(folder/'tracks.csv',index=False,mode='x');stages['serialisation']=time.perf_counter()-t
    wall=time.perf_counter()-a;det_s=sum(stages[k] for k in ['preprocess','inference','postprocess'])
    report=dict(hardware=b.HARDWARE,backend=name,scope='live OpenCV VideoCapture.read + crop + four-tile detector + offline tracker + CSV, stride 1',
         source_frames=n,detector_calls=n,source_fps=b.FPS,threads=4,wall_s=wall,detector_fps=n/det_s,end_to_end_fps=n/wall,rtf=n/b.FPS/wall,
         note='OpenCV read combines disk/OS-cache read and decoding. Separate pure disk-read time unavailable; not fabricated.')
    for k,v in stages.items():report[k+'_ms_per_source_frame']=1000*v/n
    write(folder/'live_timing.json',report)
    return report
def local_path(p):
    p=p.resolve();assert p.is_relative_to(P.resolve());return p
def main():
    import torch
    torch.set_num_threads(4)
    ap=argparse.ArgumentParser();ap.add_argument('--resume');ap.add_argument('--confirm-ready',action='store_true');ap.add_argument('--single',action='store_true');ap.add_argument('--job',nargs=3);args=ap.parse_args()
    assert args.confirm_ready
    if args.resume:
        folder=local_path(Path(args.resume))
        assert folder.name.startswith('dual_benchmark_') and folder.is_dir()
        info=json.loads((folder/'cache_info.json').read_text())
        target=safe_cache(CACHE_PARENT,Path(info['cache_path']))
        data=np.load(target/'roi.npy',mmap_mode='r');assert data.shape==tuple(info['shape'])
    else:
        folder=P/('dual_benchmark_'+b.stamp());folder.mkdir()
        check_power(folder,'initial')
        write(folder/'config.json',dict(hardware=b.HARDWARE,backends=BACKENDS,seed=b.D['seed'],threads=4,imgsz=640,roi=b.ROI,tiles=b.TILES,
             frozen_tracker=b.F['tracker'],gate_m=.5,frame_count=len(b.FRAMES),clip='4D030_w080_l200_h0',repeats=3,strides=[1,2,3],
             onnx_sha256=receipt['onnx_sha256'],openvino=receipt['openvino'],parity_receipt=str(PARITY.relative_to(BASE))))
        data,info,target=create_cache(folder)
    print('Benchmark results folder',folder,flush=True)
    plan_path=folder/'protocol_overnight_no_gate.json'
    plan=json.loads(plan_path.read_text()) if plan_path.exists() else {'order':[[name,s] for s in [1,2,3] for name in BACKENDS],'repeats_by_stride':{'1':3,'2':3,'3':3}}
    repeats=plan['repeats_by_stride']
    for name,stride in plan['order']:
        for repeat in range(1,repeats[str(stride)]+1):
            if args.job and args.job!=[name,str(stride),str(repeat)]: continue
            if name in BACKENDS:
                parent=folder/name/f'stride{stride}_repeat{repeat}';parent.mkdir(parents=True,exist_ok=True)
                anytime=sorted(parent.glob('attempt_*'))
                finished=[p for p in anytime if (p/'accuracy.json').is_file() and (p/'timing.json').is_file() and (p/'after.json').is_file() and not (p/'invalid_timing.json').exists()]
                if finished:
                    print('Already complete',name,stride,repeat,flush=True)
                    if args.job: return
                    continue
                sub=parent/('attempt_'+b.stamp());sub.mkdir()
                backend=backend_for(name)
                warm=b.predict(np.asarray(data[0]),backend)
                b.track(pd.DataFrame([(0,*x) for x in warm],columns=b.DET),[0],b.COEF,b.F['tracker'],1)
                pre=check_power(sub,'before')
                print('START',name,'stride',stride,'repeat',repeat,flush=True)
                det,traj,row=b.pipeline(data,backend,stride,sub,info,name,repeat)
                after=b.power_state(0);write(sub/'after.json',after)
                b.accuracy(det,traj,stride,sub)
                print('DONE',name,'stride',stride,'repeat',repeat,'wall',round(row['wall_s'],2),'cached RTF',round(row['rtf'],4),flush=True)
                del backend,det,traj,warm;gc.collect()
                if args.single or args.job: return
    # Separate real end-to-end live decode runs, stride 1, each backend once.
    for name in BACKENDS:
        if args.job and args.job!=[name,'live','1']: continue
        parent=folder/name/'live_300';parent.mkdir(parents=True,exist_ok=True)
        if any((p/'live_timing.json').is_file() and (p/'after.json').is_file() and not (p/'invalid_timing.json').exists() for p in parent.glob('attempt_*')): continue
        sub=parent/('attempt_'+b.stamp());sub.mkdir()
        backend=backend_for(name);b.predict(np.asarray(data[0]),backend)
        pre=check_power(sub,'before')
        try: row=live_run(backend,name,sub)
        except Exception as exc:
            write(sub/'ffmpeg_attempt_error.json',dict(error=repr(exc)))
            print('FFmpeg live pipe failed; trying OpenCV with combined read/decode timing',repr(exc),flush=True)
            sub=parent/('attempt_'+b.stamp()+'_opencv');sub.mkdir()
            pre=check_power(sub,'before')
            row=cv2_live_fallback(backend,name,sub)
        after=b.power_state(0);write(sub/'after.json',after)
        del backend;gc.collect()
        if args.single or args.job: return
    if args.job: return
    # Flag unstable groups before cleanup, allow owner-approved reruns while retaining ignored cache.
    unstable=[]; completed=[]
    for name in BACKENDS:
        for stride in [1,2,3]:
            rows=[]
            for rep in range(1,repeats[str(stride)]+1):
                p=sorted((folder/name/f'stride{stride}_repeat{rep}').glob('attempt_*'))
                p=[p for p in p if (p/'accuracy.json').is_file() and (p/'timing.json').is_file() and not (p/'invalid_timing.json').exists()]
                assert p
                r=json.loads((p[-1]/'timing.json').read_text());rows.append(r);completed.append(str(p[-1].relative_to(folder)))
            vals=np.array([r['rtf'] for r in rows]);cv=float(vals.std(ddof=1)/vals.mean())
            if cv>.15: unstable.append(dict(backend=name,stride=stride,rtf_cv=cv))
    write(folder/'completion_status.json',dict(completed=completed,unstable_groups=unstable,live_runs=len(BACKENDS),full_runs=len(completed),repeats_by_stride=repeats,protocol=plan))
    if unstable:
        print('Timing variation above 15%; audit groups and request owner rerun before clearing cache:',unstable,flush=True)
    write(folder/'cache_retained_pending_owner_confirmation.json',dict(cache_directory=str(target),status='retained; explicit owner deletion confirmation required'))
    print('ALL BENCHMARK RUNS COMPLETED',folder,flush=True)
if __name__=='__main__':main()
