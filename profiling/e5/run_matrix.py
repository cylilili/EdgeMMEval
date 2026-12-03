"""Run E5 caption-energy campaigns through the shared pipeline profiler.

run_campaign() schedules independent workloads; run_worker() loads one shared
profiler and a hardware power monitor. run_workload() owns request ordering and
persistence; the interval helpers integrate real hook windows outside latency timing.
"""
import argparse
import bisect
import csv
import fcntl
import gc
import glob
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import shutil
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from contextlib import ExitStack
from dataclasses import dataclass

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from pipeline_profile import PipelineProfiler, build_parser as pipeline_parser, collect_image_paths, versions
from fixed_length_comparison import save, overrides
from power_monitor import integrate, get_monitor_class, configure_monitor, actual_cadence


@dataclass(frozen=True)
class Protocol:
    """Campaign defaults; observed cadence also enables measured-P90 stage coverage."""
    plan_schema: str = 'e5-new-caption-power-v1'
    rounds: int = 10
    interval_ms: float = 100.0
    observed_cadence: bool = False


DEFAULT_PROTOCOL = Protocol()


def campaign_monitor(source, output, interval_ms, protocol):
    """Apply the selected power policy to the shared Jetson/Pi sampler."""
    monitor = power_monitor_class(source)(output, interval_ms)
    return configure_monitor(monitor, minimum_gap_s=.5 if protocol.observed_cadence else 0,
                             record_cadence=protocol.observed_cadence)


def power_monitor_class(source):
    """Select the existing shared device sampler without copying its implementation."""
    return get_monitor_class(source)


MODELS=[
 ('smol500_fp32','HuggingFaceTB/SmolVLM2-500M-Video-Instruct','7b375e1b73b11138ff12fe22c8f2822d8fe03467','none'),
 ('smol500_int4','HuggingFaceTB/SmolVLM2-500M-Video-Instruct','7b375e1b73b11138ff12fe22c8f2822d8fe03467','quanto-int4'),
 ('qwen3_int4','Qwen/Qwen3-VL-2B-Instruct','89644892e4d85e24eaac8bacfd4f463576704203','quanto-int4'),
 ('smol22_int4','HuggingFaceTB/SmolVLM2-2.2B-Instruct','482adb537c021c86670beed01cd58990d01e72e4','quanto-int4'),
]
IMAGES=['000000000139.jpg','000000000285.jpg','000000000632.jpg']

def now():
    """Return an ISO-formatted UTC timestamp for saved experiment records."""
    return datetime.now(timezone.utc).isoformat()
def memory(pid):
    """Read available RAM, estimated used RAM, used swap and process RSS in MiB.

    Linux /proc counters are observed without changing memory or swap settings.
    RSS remains None if the child exits before its process status is readable."""
    fields={}
    for line in Path('/proc/meminfo').read_text().splitlines():
        k,v=line.split(':',1);fields[k]=int(v.split()[0])/1024
    rss=None
    try:
        for line in Path(f'/proc/{pid}/status').read_text().splitlines():
            if line.startswith('VmRSS:'):rss=int(line.split()[1])/1024
    except (FileNotFoundError,ProcessLookupError):pass
    return fields['MemAvailable'],fields['MemTotal']-fields['MemAvailable'],fields['SwapTotal']-fields['SwapFree'],rss

def conflicts():
    """Find active E1, E234 or E5 processes before starting another campaign.

    Include legacy worker names so an older device deployment is also detected.
    Exclude this process itself from the conflict list."""
    rows=subprocess.run(['ps','-eo','pid=,args='],capture_output=True,text=True,check=True).stdout.splitlines()
    markers=['e1/run_matrix.py','e234/run_matrix.py','e234/matrix_profile.py','e234/launch.sh','e1_stageoff_r5/launch.sh',
             'e1_feasibility.py run','e1_stageoff_r5/legacy_profile.py',
             'e1_stageoff_r5/run_queue.py','e5/e5_profile.py','e5/run_matrix.py',
             'e5_10ms_r3/run_matrix.py','e5_10ms_r3/e5_profile.py']
    return [r.strip() for r in rows if any(m in r for m in markers) and not r.lstrip().startswith(str(os.getpid())+' ')]

def preflight(host, interval_ms=100.0, protocol=DEFAULT_PROTOCOL):
    """Check experiment conflicts, free disk space and the real hardware sensor.

    Read one device power observation and return its measurement boundary and host
    context. This check does not load models, start a sampler or change sensors."""
    active=conflicts()
    if active:raise RuntimeError('Another experiment is active; start E5 after it finishes:\n'+'\n'.join(active))
    if shutil.disk_usage(ROOT).free < 2*2**30:raise RuntimeError('At least 2 GiB free space is required for raw traces')
    sensor=campaign_monitor(host, Path('/tmp/e5_sensor_read_only.json'), interval_ms, protocol)
    watts=sensor.read_power()
    return {'checked_utc':now(),'watts_at_check':watts,'sensor':sensor.metadata,
            'available_memory_mib':memory(os.getpid())[0],'disk_free_bytes':shutil.disk_usage(ROOT).free}

def build_command(args,device,model,revision,quant,cap,tokens,attempt,images):
    """Build the isolated worker command with pinned model, workload and power flags.

    Re-enter the campaign entry point with --worker; each child loads its own model and starts an
    independent sampler. Every request still contains one image."""
    command=[sys.executable,'-u',str(getattr(args, 'entrypoint', Path(__file__).resolve())),'--worker','--model-id',model,'--revision',revision,
        '--device',device,'--dtype','float32','--quantization',quant,'--task','caption','--joint-images',
        '--fixed-output-tokens','--max-new-tokens',str(tokens),'--max-image-side',str(cap),
        '--local-files-only','--stage-profiling','on','--request-repeats',str(args.rounds),
        '--power-source',args.host,'--power-interval-ms',str(args.power_interval_ms),
        '--power-idle-seconds','30','--save-progress','--output',str(attempt/'profile.json'),
        '--state-file',str(attempt/'state.json')]
    for image in images:command+=['--image',str(image)]
    return command

def stop_group(child):
    """Stop a worker and its sensor subprocess together, escalating if necessary.

    Workers start in a new process group so interrupted queues cannot leave the
    sampler running after inference has stopped."""
    if child.poll() is not None:return
    os.killpg(child.pid,signal.SIGTERM)
    try:child.wait(timeout=10)
    except subprocess.TimeoutExpired:
        os.killpg(child.pid,signal.SIGKILL);child.wait()

def run_campaign(argv=None, *, protocol=DEFAULT_PROTOCOL, entrypoint=None):
    """Plan and optionally execute the selected E5 model/device/workload matrix.

    Print a plan by default. Execution holds a device lock, checks real sensors,
    skips complete valid attempts and monitors each isolated child for low memory
    and phase timeouts. Preserve failed attempts and finish with queue coverage."""
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--host',choices=['jetson','rpi5'],required=True)
    parser.add_argument('--out',type=Path)
    parser.add_argument('--execute',action='store_true')
    parser.add_argument('--preflight-only',action='store_true')
    parser.add_argument('--rounds',type=int,default=protocol.rounds)
    parser.add_argument('--models',nargs='+',choices=[x[0] for x in MODELS])
    parser.add_argument('--devices',nargs='+',choices=['cpu','cuda'])
    parser.add_argument('--workloads',nargs='+',choices=['384:16','768:64'],default=['384:16','768:64'])
    parser.add_argument('--power-interval-ms',type=float,default=protocol.interval_ms)
    args=parser.parse_args(argv)
    args.entrypoint = Path(entrypoint or __file__).resolve()
    if args.rounds<1:parser.error('--rounds must be positive')
    if not math.isfinite(args.power_interval_ms) or args.power_interval_ms<=0:
        parser.error('Power interval must be finite and positive')
    if not protocol.observed_cadence and args.power_interval_ms!=100:
        parser.error('This E5 protocol pins polling at 100 ms')
    if args.host=='rpi5' and args.devices and 'cuda' in args.devices:parser.error('Pi CPU only')
    if args.preflight_only:
        print(json.dumps(preflight(args.host,args.power_interval_ms,protocol),indent=2));return
    if args.out is None:parser.error('--out is required unless --preflight-only')
    images=[ROOT/'pics/coco'/im for im in IMAGES]
    for p in images:
        if not p.is_file():parser.error(f'Missing image: {p}')
    models=[m for m in MODELS if not args.models or m[0] in args.models]
    devices=args.devices or (['cuda','cpu'] if args.host=='jetson' else ['cpu'])
    workloads=[tuple(map(int,w.split(':'))) for w in args.workloads]
    if len(set(devices))!=len(devices) or len(set(workloads))!=len(workloads):parser.error('Duplicate conditions are not allowed')
    # Hash shared inference, quantization and the unified sensor module as well as this driver.
    sources = [HERE/'run_matrix.py', HERE/'launch.sh', ROOT/'pipeline_profile.py',
               ROOT/'weight_quantization.py', ROOT/'fixed_length_comparison.py',
               ROOT/'diagnostic_capture.py', ROOT/'power_monitor.py',
               args.entrypoint, args.entrypoint.with_name('launch.sh')]
    code_hashes = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    plan={'schema':protocol.plan_schema,'host':args.host,'rounds_per_image':args.rounds,
        'images':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in images},
        'models':[{'name':n,'checkpoint':m,'revision':r,'quantization':q} for n,m,r,q in models],
        'devices':devices,'workloads':workloads,'stage_profiling':'on','power_monitoring':'on',
        'task':'caption','prompt':'Briefly describe the provided images.','batch_size':1,'images_per_request':1,
        'planned_processes':len(models)*len(devices)*len(workloads),
        'planned_measured_requests':len(models)*len(devices)*len(workloads)*3*args.rounds,
        'warmups_per_process':3,'loaded_idle_seconds':30,'power_interval_ms':args.power_interval_ms,
        'threads':6 if args.host=='jetson' else 4,'cooldown_seconds':30,
        'isolation':'Fresh process per model/device/workload; three independent single-image conditions within each process.',
        'swap_policy':'Swap and OS caches unchanged. No swapoff, swapon, drop_caches or power-mode changes.',
        'scope':'Jetson VDD_IN module input or uncalibrated Pi monitored PMIC output sum. Not comparable whole-board power.',
        'limits':{'loading_s':1800,'request_s':7200,'idle_baseline_s':600,'low_memory_mib':256,'consecutive_low_samples':4},
        'stage_energy':'Real noncontiguous stage interval sets plus two real contiguous groups. Short-stage coverage may be unsupported.',
        'code_sha256':code_hashes}
    if protocol.observed_cadence:
        plan.update(
            actual_sampling='Raw monotonic timestamps, read durations, per-request median/P90/max gaps and observed sample rate. Requested cadence is not sensor bandwidth.',
            request_gap_policy='Retain the original 0.5 s maximum gap limit. Short-stage coverage uses five times the larger of target and measured per-window P90 gap.',
        )
    # Normalize tuples to the JSON representation before plan/resume comparison.
    plan=json.loads(json.dumps(plan))
    print(json.dumps(plan,indent=2),flush=True)
    if not args.execute:return
    (ROOT/'results').mkdir(exist_ok=True)
    # A device-wide lock prevents concurrent E5 queues even across different output folders.
    lock=(ROOT/'results/.e5_campaign.lock').open('a')
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:raise RuntimeError('Another E5 queue is already running on this device')
    sensor_check=preflight(args.host,args.power_interval_ms,protocol)
    args.out.mkdir(parents=True,exist_ok=True)
    planpath=args.out/'plan.json'
    if planpath.exists() and json.loads(planpath.read_text())!=plan:
        parser.error('Existing E5 plan/code differs; use a new output directory')
    save(planpath,plan);save(args.out/'sensor_preflight.json',sensor_check)
    completed=0;executed=0
    for device in devices:
      for name,model,revision,quant in models:
       for cap,tokens in workloads:
        job=args.out/device/name/f'cap_{cap}_tokens_{tokens}';job.mkdir(parents=True,exist_ok=True)
        # Resume only full per-image rounds with valid request energy; never merge partial attempts.
        good=[]
        for path in job.glob('attempt_*/profile.json'):
            p=json.loads(path.read_text())
            expected={(str(im.name),r) for im in images for r in range(1,args.rounds+1)}
            actual={(Path(r['image']).name,r['round']) for r in p.get('images',[])}
            if p.get('complete') and actual==expected and len(p['images'])==len(expected) and all(r.get('power',{}).get('valid') for r in p['images']):good.append(path)
        if good:
            completed+=1;print(f'Skipping completed E5 process: {job}',flush=True);continue
        if executed:print('Cooling down 30 seconds; swap unchanged.',flush=True);time.sleep(30)
        executed+=1
        attempt=job/f'attempt_{max([int(p.name.split("_")[-1]) for p in job.glob("attempt_*") if p.is_dir()]+[0])+1:03d}'
        attempt.mkdir()
        state=attempt/'state.json';save(state,{'phase':'loading','phase_started_monotonic':time.monotonic()})
        command=build_command(args,device,model,revision,quant,cap,tokens,attempt,images)
        context={'started_utc':now(),'command':command,'memory_before_load_mib':memory(os.getpid()),'power_source':sensor_check['sensor'],
                 'swap_policy':plan['swap_policy']}
        save(attempt/'system_context.json',context)
        env=dict(os.environ,HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_DEACTIVATE_ASYNC_LOAD='1',MAX_JOBS='1',
                 OMP_NUM_THREADS=str(plan['threads']),MKL_NUM_THREADS=str(plan['threads']),TOKENIZERS_PARALLELISM='false')
        forced=None;low=0;start=time.monotonic();last_progress=start;interrupted=False
        print(f'Starting {device}/{name}/{cap}px/{tokens}tokens -> {attempt}',flush=True)
        with (attempt/'run.log').open('w') as log,(attempt/'memory.csv').open('w',newline='') as mem:
            writer=csv.writer(mem);writer.writerow(['elapsed_s','available_mib','system_ram_est_mib','swap_used_mib','process_rss_mib','phase','image','cap_px','target_tokens','round'])
            # A new process group includes the worker and its independent sensor subprocess.
            child=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,env=env,start_new_session=True)
            try:
                while child.poll() is None:
                    phase=json.loads(state.read_text());values=memory(child.pid)
                    writer.writerow([time.monotonic()-start,*values,*[phase.get(k) for k in ['phase','image','cap_px','target_tokens','round']]]);mem.flush()
                    if time.monotonic()-last_progress>=60:
                        print(f'Progress: {job} phase={phase.get("phase")} image={phase.get("image")} round={phase.get("round")}',flush=True);last_progress=time.monotonic()
                    low=low+1 if values[0]<256 else 0
                    limit=1800 if phase['phase']=='loading' else 600 if phase['phase']=='idle_baseline' else 7200
                    if low>=4 or time.monotonic()-phase['phase_started_monotonic']>limit:
                        forced='Low-memory guard' if low>=4 else 'Phase timeout';stop_group(child);break
                    time.sleep(.5)
            except BaseException:
                interrupted=True;forced='Queue interrupted';raise
            finally:
                stop_group(child)
                profile=attempt/'profile.json';data=json.loads(profile.read_text()) if profile.exists() else {}
                valid=sum(r.get('power',{}).get('valid',False) for r in data.get('images',[]))
                status={'host':args.host,'device':device,'model':name,'cap_px':cap,'target_tokens':tokens,
                    'exit_code':child.returncode,'forced_stop':forced,'complete':bool(data.get('complete')) and child.returncode==0 and not forced,
                    'saved_requests':len(data.get('images',[])),'valid_energy_requests':valid,'planned_requests':3*args.rounds,
                    'ended_utc':now(),'elapsed_seconds':time.monotonic()-start,'attempt':str(attempt)}
                save(attempt/'status.json',status);print(json.dumps(status),flush=True)
        if status['complete']:completed+=1
    save(args.out/'queue_status.json',{'ended_utc':now(),'complete_processes':completed,'planned_processes':plan['planned_processes'],
                                     'all_complete':completed==plan['planned_processes']})
    print(f'E5 queue finished: {completed}/{plan["planned_processes"]} processes complete. Failures and invalid energy windows are preserved.',flush=True)


def system_context():
    """Read available Linux temperature and CPU governor settings.

    Missing or unreadable sensor files are skipped. These observations are taken
    around requests and do not change device settings."""
    result = {}
    for pattern in ['/sys/class/thermal/thermal_zone*/temp',
                    '/sys/devices/system/cpu/cpufreq/policy*/scaling_governor']:
        for filename in glob.glob(pattern):
            try:
                result[filename] = Path(filename).read_text().strip()
            except OSError:
                pass
    return result


def union(windows):
    """Validate, sort and merge overlapping or touching timestamp intervals.

    Ignore zero-length windows and reject nonfinite or reversed endpoints."""
    result=[]
    for start,end in sorted(windows):
        if not math.isfinite(start+end) or end < start:
            raise ValueError('Invalid timestamp interval')
        if end == start:
            continue
        if result and start <= result[-1][1]:
            result[-1][1]=max(result[-1][1],end)
        else:
            result.append([start,end])
    return result


def subtract(windows,removed):
    """Remove interval sets from another set, keeping all remaining fragments.

    This preserves noncontiguous stage windows instead of inventing a serial order."""
    result=[]
    for start,end in union(windows):
        cursor=start
        for lo,hi in union(removed):
            if hi <= cursor or lo >= end:
                continue
            if lo > cursor:
                result.append([cursor,min(lo,end)])
            cursor=max(cursor,min(hi,end))
        if cursor < end:
            result.append([cursor,end])
    return result


def partition(start,end,preprocessing_end,visual,mergers,first_forward,language,head,projection_inside_visual):
    """Return mutually exclusive interval sets matching the legacy stage accounting."""
    first=union(first_forward[:1])
    if len(first)!=1 or not start<=preprocessing_end<=first[0][0]<=first[0][1]<=end:
        raise ValueError('First-forward window is outside the request or preprocessing')
    for lo,hi in [*visual,*mergers,*language[:1],*head[:1]]:
        if lo < first[0][0]-1e-7 or hi > first[0][1]+1e-7:
            raise ValueError('Stage hook interval is outside the first forward')
    vision=subtract(visual,mergers) if projection_inside_visual else union(visual)
    prefill=union([*language[:1],*head[:1]])
    if sum(b-a for a,b in union([*vision,*prefill])) < sum(b-a for a,b in vision+prefill)-1e-7:
        raise ValueError('Vision and prefill intervals overlap')
    projection=subtract(first,[*vision,*prefill])
    preprocess=[[start,preprocessing_end]]
    generation=subtract([[start,end]],[*preprocess,*first])
    stages={'image_preprocessing':preprocess,'vision_encoder':vision,
            'multimodal_projection':projection,'llm_prefill':prefill,'token_generation':generation}
    flattened=[x for values in stages.values() for x in values]
    duration=sum(b-a for a,b in flattened)
    if abs(duration-(end-start))>1e-6 or len(union(flattened))!=1:
        raise ValueError('Exclusive stage windows do not cover the request exactly')
    groups={'image_and_prefill':[[start,first[0][1]]],
            'decode_and_postprocess':[[first[0][1],end]]}
    return stages,groups


def integrate_windows(monitor,windows):
    """Retain integrals for closure; withhold standalone short-stage energy."""
    windows=union(windows)
    interval=monitor.interval
    estimates=[];reasons=[];coverage=True;effective_intervals=[]
    observed = getattr(monitor, 'record_cadence', False)
    times=[x[0] for x in monitor.samples]
    for start,end in windows:
        # The 10 ms protocol accounts for slower observed polling in short stages.
        effective = interval
        if observed:
            cadence = actual_cadence(monitor.samples, start, end, interval)
            effective = max(interval, (cadence['actual_p90_interval_ms'] or interval*1000)/1000)
            effective_intervals.append(effective)
        value=integrate(monitor.samples,start,end,max(.5 if observed else 0,5*interval))
        estimates.append(value)
        count=bisect.bisect_right(times,end)-bisect.bisect_left(times,start)
        if not value['valid']:
            coverage=False;reasons.append(value.get('reason','Invalid power window'))
        if end-start < 5*effective or count < 3:
            coverage=False
            reasons.append('Sub-window shorter than five effective (target/measured P90) intervals or fewer than three samples'
                           if observed else 'Sub-window shorter than five polling intervals or fewer than three samples')
    valid=bool(windows) and all(x['valid'] for x in estimates)
    duration=sum(b-a for a,b in windows)
    integral=sum(x['energy_j'] for x in estimates) if valid else None
    supported=valid and coverage
    idle=monitor.idle
    result = {'windows_perf_counter_s':windows,'duration_s':duration,'integration_valid':valid,
            'sampling_coverage_supported':supported,
            'integral_j_for_closure':integral,
            'energy_j':integral if supported else None,
            'average_power_w':integral/duration if supported and duration else None,
            'incremental_energy_j':integral-idle['mean_power_w']*duration if supported and idle and idle['valid'] else None,
            'window_sample_counts':[x.get('sample_count') for x in estimates],
            'window_max_gaps_s':[x.get('max_sample_gap_s') for x in estimates],
            'unsupported_reasons':list(dict.fromkeys(reasons)),
            'bandwidth_note':'Coverage heuristic only; polling cadence does not establish independent sensor bandwidth.'}
    if observed:
        result['effective_interval_s_per_window'] = effective_intervals
    return result


def measure_request(monitor,start,end,stages,groups):
    """Integrate total, stage and contiguous-group energy from the same power trace.

    Check energy closure where every component can be integrated. Unsupported
    short-stage estimates remain unavailable with explicit coverage reasons."""
    result=monitor.measure(start,end)
    result['average_power_w']=result.get('mean_power_w')
    result['power_measurement_scope']=monitor.metadata['boundary']
    result['loaded_idle_power_w']=(monitor.idle or {}).get('mean_power_w')
    result['generated_tokens_note']='Use the request generated_tokens field for J/token.'
    stage_energy={name:integrate_windows(monitor,windows) for name,windows in stages.items()}
    group_energy={name:integrate_windows(monitor,windows) for name,windows in groups.items()}
    if result['valid'] and all(x['integration_valid'] for x in stage_energy.values()):
        closure=sum(x['integral_j_for_closure'] for x in stage_energy.values())-result['energy_j']
        if abs(closure)>max(1e-6,abs(result['energy_j'])*1e-6):
            raise ValueError('Stage energy integration does not close to request energy')
        result['stage_energy_closure_error_j']=closure
    else:
        result['stage_energy_closure_error_j']=None
    if result['valid'] and all(x['integration_valid'] for x in group_energy.values()):
        closure=sum(x['integral_j_for_closure'] for x in group_energy.values())-result['energy_j']
        if abs(closure)>max(1e-6,abs(result['energy_j'])*1e-6):
            raise ValueError('Contiguous group energy does not close to request energy')
        result['group_energy_closure_error_j']=closure
    else:
        result['group_energy_closure_error_j']=None
    result['stages']=stage_energy
    result['contiguous_groups']=group_energy
    return result


def add_request_energy(item, monitor):
    """Attach stage/group windows and energy to a measured request outside its timer."""
    start = item['request_start_perf_counter_s']
    end = item['request_end_perf_counter_s']
    raw = item['raw_hook_windows_perf_counter_s']
    stages, groups = partition(
        start, end, item.pop('preprocessing_end_perf_counter_s'),
        raw['visual'], raw['mergers'], raw['model_forwards'], raw['language_forwards'],
        raw['lm_head'], item.pop('projection_inside_visual'),
    )
    for name, windows in stages.items():
        duration = sum(hi-lo for lo,hi in windows)
        if abs(duration-item['stages_seconds'][name]) > 1e-6:
            raise RuntimeError(f'Actual stage-window duration mismatch: {name}')
    item['stage_windows_perf_counter_s'] = stages
    item['contiguous_group_windows_perf_counter_s'] = groups
    power = measure_request(monitor, start, end, stages, groups)
    tokens = item['generated_tokens_including_special_tokens']
    power['energy_per_generated_token_j'] = power['energy_j']/tokens if power['valid'] and tokens else None
    item['power'] = power


def run_workload(args, image_paths, profiler, power_monitor):
    """Warm up every image, run balanced rounds, and save inference and energy records."""
    generation_kwargs = overrides(args.max_new_tokens)
    generation_kwargs.pop('min_length', None)
    cells = [(path, args.max_image_side, args.max_new_tokens) for path in image_paths]
    record = {
        "schema": "e5-real-windows-power-v1", **profiler.metadata,
        "batch_size": 1, "images_per_request": 1,
        "workload": {"cap_px": args.max_image_side, "target_tokens": args.max_new_tokens},
        "process_isolation": "Fresh process/model load for this device/model/workload; three single-image conditions share only this fixed workload.",
        "created_utc": now(), "system_at_load": system_context(),
        "image_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in image_paths},
        "workloads": [{"image": str(p), "cap_px": c, "target_tokens": n} for p,c,n in cells],
        "planned_measured_requests": len(cells) * args.request_repeats,
        "warmups": [], "images": [], "failures": [], "complete": False,
        "schedule": f"Fixed workload for the entire process. Warm up every image once, then rotate and reverse image order across {args.request_repeats} repeat blocks.",
        "cache_policy": "Each request builds fresh inputs; no past_key_values or conversation is shared across requests.",
        "memory_scope": "CUDA allocator peaks reset per request; external memory.csv includes loading and labeled request phases.",
        "power_monitoring": power_monitor.metadata,
        "stage_energy_policy": "Exclusive real interval sets, not cumulative synthetic stage boundaries. Standalone energy requires every sub-window >= five polling intervals and >= three samples; this is a coverage heuristic, not independent sensor-bandwidth validation.",
        "contiguous_energy_groups": "image_and_prefill: request start through first-forward end; decode_and_postprocess: first-forward end through request end. Both are real contiguous windows.",
    }
    if getattr(power_monitor, 'record_cadence', False):
        record['stage_energy_policy'] = record['stage_energy_policy'].replace(
            'five polling intervals', 'five effective target/measured-P90 intervals')
    save(args.output, record)
    failed = set()
    execution = 0

    def execute(cell, measured, round_id):
        """Measure one image, integrate its real windows, validate and save progress.

        Keep warm-ups separate from measured requests. After a failure, preserve
        its traceback and skip that image condition in later rounds; other images
        continue. Always persist the worker phase and accumulated result record.
        """
        nonlocal execution
        path, cap, tokens = cell
        phase = {"phase": "measured" if measured else "warmup", "image": path.name,
                 "cap_px": cap, "target_tokens": tokens, "round": round_id,
                 "phase_started_utc": now(), "phase_started_monotonic": time.monotonic(),
                 "system_before": system_context()}
        save(args.state_file, phase)
        print(f"{phase['phase']} image={path.name} cap={cap} tokens={tokens} round={round_id}", flush=True)
        execution += 1
        try:
            item = profiler.measure(path, measured=measured, execution_index=execution, repeat_index=round_id)
            add_request_energy(item, power_monitor)
            item.update(round=round_id, execution_index=execution)
            if item['generated_tokens_including_special_tokens'] != tokens:
                raise RuntimeError(f"Expected exactly {tokens} generated tokens")
            stages = item.get('stages_seconds')
            if not stages or any(v < 0 for v in stages.values()):
                raise RuntimeError('Missing or negative stage measurements')
            closure = abs(sum(stages.values()) - item['latency_seconds'])
            if closure > max(1e-6, item['latency_seconds'] * 1e-6):
                raise RuntimeError(f'Stage closure failed: {closure}')
            item.update(cap_px=cap, target_tokens=tokens, generation=dict(generation_kwargs),
                        request_start_utc=phase['phase_started_utc'], request_end_utc=now(),
                        system_before=phase['system_before'], system_after=system_context())
            record['images' if measured else 'warmups'].append(item)
            print(f"Saved latency={item['latency_seconds']:.3f}s measured={len(record['images'])}/{record['planned_measured_requests']}", flush=True)
        except Exception as error:
            record['failures'].append({**phase, 'error_type': type(error).__name__,
                                       'error': str(error), 'traceback': traceback.format_exc()})
            failed.add((str(path), cap, tokens))
            traceback.print_exc()
            gc.collect()
            if profiler.metadata['device'] == 'cuda':
                import torch
                torch.cuda.empty_cache()
        finally:
            save(args.output, record)
            save(args.state_file, {'phase':'between_requests', 'phase_started_monotonic':time.monotonic()})

    # Each image gets a separate warm-up before balanced measured rounds begin.
    for cell in cells:
        execute(cell, False, 0)
    # Rotate image order every round and reverse even rounds, matching the previous protocol.
    for round_id in range(1, args.request_repeats + 1):
        offset = (round_id - 1) % len(cells)
        ordered = cells[offset:] + cells[:offset]
        if round_id % 2 == 0:
            ordered = ordered[::-1]
        for cell in ordered:
            if (str(cell[0]), cell[1], cell[2]) not in failed:
                execute(cell, True, round_id)
    # Inference success alone is insufficient: every formal request also needs valid energy.
    record['inference_complete'] = len(record['images']) == record['planned_measured_requests'] and not record['failures']
    record['valid_energy_requests'] = sum(r['power']['valid'] for r in record['images'])
    record['power_complete'] = record['valid_energy_requests'] == record['planned_measured_requests']
    record['complete'] = record['inference_complete'] and record['power_complete']
    record['power_monitoring'] = power_monitor.metadata
    record['power_summary'] = power_monitor.summary(record['images'])
    record['ended_utc'] = now()
    save(args.output, record)
    save(args.state_file, {'phase':'finished', 'phase_started_monotonic':time.monotonic()})
    print(f"Finished: complete={record['complete']} requests={len(record['images'])} failures={len(record['failures'])}", flush=True)

    return record


def build_worker_parser(protocol=DEFAULT_PROTOCOL):
    """Extend shared profiling arguments with mandatory E5 power and state settings."""
    parser = pipeline_parser()
    parser.description = __doc__
    parser.add_argument('--state-file', type=Path)
    parser.add_argument('--joint-images', action='store_true', help='Retain the E5 prompt; each request contains one image')
    parser.add_argument('--fixed-output-tokens', action='store_true')
    parser.add_argument('--save-progress', action='store_true')
    parser.add_argument('--power-source', choices=['jetson','rpi5'])
    parser.add_argument('--power-interval-ms', type=float, default=protocol.interval_ms)
    parser.add_argument('--power-idle-seconds', type=float, default=30.0)
    return parser


def run_worker(argv=None, *, protocol=DEFAULT_PROTOCOL):
    """Load one shared profiler, record loaded idle, then execute one power workload."""
    parser = build_worker_parser(protocol)
    args = parser.parse_args(argv)
    if args.check_env:
        print(json.dumps(versions(), indent=2))
        return
    images = collect_image_paths(args, parser)
    if args.output is None or args.state_file is None or args.power_source is None:
        parser.error('--output, --state-file and --power-source are required')
    if args.output.exists():
        parser.error('E5 requires a new --output path')
    if args.stage_profiling != 'on' or not args.fixed_output_tokens or args.no_warmup:
        parser.error('E5 requires stage profiling, fixed output tokens and per-image warm-ups')
    if args.joint_images and args.task != 'caption':
        parser.error('--joint-images requires --task caption')
    if not math.isfinite(args.power_interval_ms) or args.power_interval_ms <= 0:
        parser.error('Power polling interval must be finite and positive')
    if not math.isfinite(args.power_idle_seconds) or args.power_idle_seconds < 0:
        parser.error('Invalid idle baseline duration')
    generation = overrides(args.max_new_tokens)
    generation.pop('min_length', None)
    prompt = 'Briefly describe the provided images.' if args.joint_images else None
    # Start the real hardware sampler before model loading; integrate only request windows.
    with ExitStack() as stack:
        monitor = stack.enter_context(campaign_monitor(args.power_source, args.output, args.power_interval_ms, protocol))
        profiler = stack.enter_context(PipelineProfiler(
            args, images, prompt=prompt, generation_settings=generation,
            include_visual_metadata=True, record_stage_windows=True,
        ))
        save(args.state_file, {'phase':'idle_baseline', 'phase_started_monotonic':time.monotonic()})
        monitor.baseline(args.power_idle_seconds)
        if args.power_idle_seconds and not monitor.idle['valid']:
            raise RuntimeError('Loaded-idle baseline has insufficient power sample coverage')
        return run_workload(args, images, profiler, monitor)


def interrupted(signum, frame):
    """Turn termination signals into an interruption so context managers clean up."""
    raise KeyboardInterrupt(f'Received signal {signum}')


def main(argv=None, *, protocol=DEFAULT_PROTOCOL, entrypoint=None):
    """Dispatch this file to campaign scheduling or its isolated --worker entry."""
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == '--worker':
        return run_worker(argv[1:], protocol=protocol)
    return run_campaign(argv, protocol=protocol, entrypoint=entrypoint)


if __name__ == '__main__':
    signal.signal(signal.SIGTERM, interrupted)
    main()
