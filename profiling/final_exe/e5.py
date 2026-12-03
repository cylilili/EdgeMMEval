"""Run E5 caption-energy campaigns through the shared pipeline profiler.

run_campaign() schedules independent workloads; run_worker() loads one shared
profiler and a hardware power monitor. run_workload() owns request ordering and
persistence; the interval helpers integrate real hook windows outside latency timing.
"""
import argparse
import bisect
import csv
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
from functools import partial
import signal
import shutil
import subprocess
import sys
import time
from contextlib import ExitStack
from dataclasses import dataclass

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from diagnostic_capture import utc_now
from final_exe.workload import (
    CAPTION_PROMPT,
    IMAGES,
    MODELS,
    caption_generation_settings,
    read_memory_mib,
    run_workload,
    workload_parser,
)
from pipeline_profile import (
    PipelineProfiler,
    collect_image_paths,
    save_json,
    versions,
)
from power_monitor import integrate, get_monitor_class, configure_monitor, actual_cadence


@dataclass(frozen=True)
class Protocol:
    """Campaign defaults; observed cadence also enables measured-P90 stage coverage."""
    plan_schema: str
    rounds: int
    interval_ms: float
    observed_cadence: bool


DEFAULT_PROTOCOL = '100ms'
PROTOCOLS = {
    '100ms': Protocol(
        plan_schema='e5-new-caption-power-v1',
        rounds=10,
        interval_ms=100.0,
        observed_cadence=False,
    ),
    '10ms': Protocol(
        plan_schema='e5-caption-target10ms-r3-v2',
        rounds=3,
        interval_ms=10.0,
        observed_cadence=True,
    ),
}


def add_protocol_arguments(parser):
    parser.add_argument(
        '--protocol', choices=PROTOCOLS, default=DEFAULT_PROTOCOL,
        help='Sampling protocol: 100ms / 10 rounds (default) or target 10ms / 3 rounds',
    )
    parser.add_argument('--power-interval-ms', type=float, help='Override the target interval for the 10ms protocol')


def campaign_monitor(source, output, interval_ms, protocol):
    """Apply the selected power policy to the shared Jetson/Pi sampler."""
    monitor = get_monitor_class(source)(output, interval_ms)
    return configure_monitor(monitor, minimum_gap_s=.5 if protocol.observed_cadence else 0,
                             record_cadence=protocol.observed_cadence)


def conflicts():
    """Find active E1, E234 or E5 processes before starting another campaign.

    Include legacy worker names so an older device deployment is also detected.
    Exclude this process itself from the conflict list."""
    rows=subprocess.run(['ps','-eo','pid=,args='],capture_output=True,text=True,check=True).stdout.splitlines()
    markers = [
        'final_exe/e1.py', 'final_exe/e234.py', 'final_exe/e5.py',
        'profiling.final_exe.e1', 'profiling.final_exe.e234', 'profiling.final_exe.e5',
        'e1/run_matrix.py', 'e234/run_matrix.py', 'e234/matrix_profile.py', 'e234/launch.sh',
        'e1_stageoff_r5/launch.sh', 'e1_feasibility.py run', 'e1_stageoff_r5/legacy_profile.py',
        'e1_stageoff_r5/run_queue.py', 'e5/e5_profile.py', 'e5/run_matrix.py',
        'e5_10ms_r3/run_matrix.py', 'e5_10ms_r3/e5_profile.py',
    ]
    return [r.strip() for r in rows if any(m in r for m in markers) and not r.lstrip().startswith(str(os.getpid())+' ')]

def preflight(host, interval_ms, protocol):
    """Check experiment conflicts, free disk space and the real hardware sensor.

    Read one device power observation and return its measurement boundary and host
    context. This check does not load models, start a sampler or change sensors."""
    active=conflicts()
    if active:raise RuntimeError('Another experiment is active; start E5 after it finishes:\n'+'\n'.join(active))
    if shutil.disk_usage(ROOT).free < 2*2**30:raise RuntimeError('At least 2 GiB free space is required for raw traces')
    sensor=campaign_monitor(host, Path('/tmp/e5_sensor_read_only.json'), interval_ms, protocol)
    watts=sensor.read_power()
    return {'checked_utc':utc_now(),'watts_at_check':watts,'sensor':sensor.metadata,
            'available_memory_mib':read_memory_mib(os.getpid())[0],'disk_free_bytes':shutil.disk_usage(ROOT).free}

def build_command(args,device,model,revision,quant,cap,tokens,attempt,images):
    """Build the isolated worker command with pinned model, workload and power flags.

    Re-enter the campaign entry point with --worker; each child loads its own model and starts an
    independent sampler. Every request still contains one image."""
    command=[sys.executable,'-u',str(Path(__file__).resolve()),'--worker','--protocol',args.protocol,
        '--model-id',model,'--revision',revision,
        '--device',device,'--dtype','float32','--quantization',quant,'--task','caption',
        '--max-new-tokens',str(tokens),'--max-image-side',str(cap),
        '--local-files-only','--stage-profiling','on','--request-repeats',str(args.rounds),
        '--power-source',args.host,'--power-interval-ms',str(args.power_interval_ms),
        '--power-idle-seconds','30','--output',str(attempt/'profile.json'),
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

def run_campaign(argv=None):
    """Plan and optionally execute the selected E5 model/device/workload matrix.

    Print a plan by default. Execution holds a device lock, checks real sensors,
    skips complete valid attempts and monitors each isolated child for low memory
    and phase timeouts. Preserve failed attempts and finish with queue coverage."""
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--host',choices=['jetson','rpi5'],required=True)
    parser.add_argument('--out',type=Path)
    parser.add_argument('--execute',action='store_true')
    parser.add_argument('--preflight-only',action='store_true')
    add_protocol_arguments(parser)
    parser.add_argument('--rounds',type=int,help='Override the number of measured rounds per image')
    parser.add_argument('--models',nargs='+',choices=[x[0] for x in MODELS])
    parser.add_argument('--devices',nargs='+',choices=['cpu','cuda'])
    parser.add_argument('--workloads',nargs='+',choices=['384:16','768:64'],default=['384:16','768:64'])
    args=parser.parse_args(argv)
    protocol = PROTOCOLS[args.protocol]
    if args.rounds is None:
        args.rounds = protocol.rounds
    if args.power_interval_ms is None:
        args.power_interval_ms = protocol.interval_ms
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
    sources = [Path(__file__).resolve(), ROOT/'pipeline_profile.py',
               ROOT/'weight_quantization.py', ROOT/'diagnostic_capture.py',
               Path(__file__).with_name('workload.py'), ROOT/'power_monitor.py']
    code_hashes = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    plan={'schema':protocol.plan_schema,'host':args.host,'rounds_per_image':args.rounds,
        'images':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in images},
        'models':[{'name':n,'checkpoint':m,'revision':r,'quantization':q} for n,m,r,q in models],
        'devices':devices,'workloads':workloads,'stage_profiling':'on','power_monitoring':'on',
        'task':'caption','prompt':CAPTION_PROMPT,'batch_size':1,'images_per_request':1,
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
    save_json(planpath,plan);save_json(args.out/'sensor_preflight.json',sensor_check)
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
        state=attempt/'state.json';save_json(state,{'phase':'loading','phase_started_monotonic':time.monotonic()})
        command=build_command(args,device,model,revision,quant,cap,tokens,attempt,images)
        context={'started_utc':utc_now(),'command':command,'memory_before_load_mib':read_memory_mib(os.getpid()),'power_source':sensor_check['sensor'],
                 'swap_policy':plan['swap_policy']}
        save_json(attempt/'system_context.json',context)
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
                    phase=json.loads(state.read_text());values=read_memory_mib(child.pid)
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
                    'ended_utc':utc_now(),'elapsed_seconds':time.monotonic()-start,'attempt':str(attempt)}
                save_json(attempt/'status.json',status);print(json.dumps(status),flush=True)
        if status['complete']:completed+=1
    save_json(args.out/'queue_status.json',{'ended_utc':utc_now(),'complete_processes':completed,'planned_processes':plan['planned_processes'],
                                     'all_complete':completed==plan['planned_processes']})
    print(f'E5 queue finished: {completed}/{plan["planned_processes"]} processes complete. Failures and invalid energy windows are preserved.',flush=True)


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


def finalize_energy_record(record, monitor):
    """Record inference and energy completion separately."""
    valid_energy = sum(item['power']['valid'] for item in record['images'])
    power_complete = valid_energy == record['planned_measured_requests']
    record.update(
        inference_complete=record['complete'],
        valid_energy_requests=valid_energy,
        power_complete=power_complete,
        complete=record['complete'] and power_complete,
        power_monitoring=monitor.metadata,
        power_summary=monitor.summary(record['images']),
    )


def build_worker_parser():
    """Extend shared profiling arguments with mandatory E5 power and state settings."""
    parser = workload_parser(__doc__)
    parser.add_argument('--power-source', choices=['jetson','rpi5'])
    add_protocol_arguments(parser)
    parser.add_argument('--power-idle-seconds', type=float, default=30.0)
    return parser


def run_worker(argv=None):
    """Load one shared profiler, record loaded idle, then execute one power workload."""
    parser = build_worker_parser()
    args = parser.parse_args(argv)
    protocol = PROTOCOLS[args.protocol]
    if args.power_interval_ms is None:
        args.power_interval_ms = protocol.interval_ms
    if args.check_env:
        print(json.dumps(versions(), indent=2))
        return
    images = collect_image_paths(args, parser)
    if args.output is None or args.state_file is None or args.power_source is None:
        parser.error('--output, --state-file and --power-source are required')
    if args.output.exists():
        parser.error('E5 requires a new --output path')
    if args.task != 'caption' or args.stage_profiling != 'on' or args.no_warmup:
        parser.error('E5 requires captioning, stage profiling and per-image warm-ups')
    if not math.isfinite(args.power_interval_ms) or args.power_interval_ms <= 0:
        parser.error('Power polling interval must be finite and positive')
    if not math.isfinite(args.power_idle_seconds) or args.power_idle_seconds < 0:
        parser.error('Invalid idle baseline duration')
    generation = caption_generation_settings(args.max_new_tokens)
    # Start the real hardware sampler before model loading; integrate only request windows.
    with ExitStack() as stack:
        monitor = stack.enter_context(campaign_monitor(args.power_source, args.output, args.power_interval_ms, protocol))
        profiler = stack.enter_context(PipelineProfiler(
            args, images, prompt=CAPTION_PROMPT, generation_settings=generation,
            include_visual_metadata=True, record_stage_windows=True,
        ))
        save_json(args.state_file, {'phase':'idle_baseline', 'phase_started_monotonic':time.monotonic()})
        monitor.baseline(args.power_idle_seconds)
        if args.power_idle_seconds and not monitor.idle['valid']:
            raise RuntimeError('Loaded-idle baseline has insufficient power sample coverage')
        polling = 'effective target/measured-P90 intervals' if monitor.record_cadence else 'polling intervals'
        return run_workload(
            args, images, profiler, generation,
            schema='e5-real-windows-power-v1',
            schedule=f'Fixed workload for the entire process. Warm up every image once, then rotate and reverse image order across {args.request_repeats} repeat blocks.',
            record_fields={
                'power_monitoring': monitor.metadata,
                'stage_energy_policy': (
                    'Exclusive real interval sets, not cumulative synthetic stage boundaries. '
                    f'Standalone energy requires every sub-window >= five {polling} and >= three samples; '
                    'this is a coverage heuristic, not independent sensor-bandwidth validation.'
                ),
                'contiguous_energy_groups': (
                    'image_and_prefill: request start through first-forward end; '
                    'decode_and_postprocess: first-forward end through request end. Both are real contiguous windows.'
                ),
            },
            augment_request=partial(add_request_energy, monitor=monitor),
            finalize_record=partial(finalize_energy_record, monitor=monitor),
        )


def interrupted(signum, frame):
    """Turn termination signals into an interruption so context managers clean up."""
    raise KeyboardInterrupt(f'Received signal {signum}')


def main(argv=None):
    """Dispatch this file to campaign scheduling or its isolated --worker entry."""
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == '--worker':
        return run_worker(argv[1:])
    return run_campaign(argv)


if __name__ == '__main__':
    signal.signal(signal.SIGTERM, interrupted)
    main()
