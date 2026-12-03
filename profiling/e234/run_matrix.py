"""Run E2/E3/E4 campaigns and individual workloads through the shared profiler.

run_campaign() manages isolated processes, memory and timeouts. run_worker()
loads one shared PipelineProfiler; run_workload() owns image scheduling and saves.
The internal --worker entry starts a fresh process for each fixed workload.
"""
import argparse
import csv
import gc
import glob
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from pipeline_profile import PipelineProfiler, build_parser as pipeline_parser, collect_image_paths, versions
from fixed_length_comparison import save, overrides

MODELS = [
    ('smol500_fp32', 'HuggingFaceTB/SmolVLM2-500M-Video-Instruct', '7b375e1b73b11138ff12fe22c8f2822d8fe03467', 'none'),
    ('smol500_int4', 'HuggingFaceTB/SmolVLM2-500M-Video-Instruct', '7b375e1b73b11138ff12fe22c8f2822d8fe03467', 'quanto-int4'),
    ('qwen3_int4', 'Qwen/Qwen3-VL-2B-Instruct', '89644892e4d85e24eaac8bacfd4f463576704203', 'quanto-int4'),
    ('smol22_int4', 'HuggingFaceTB/SmolVLM2-2.2B-Instruct', '482adb537c021c86670beed01cd58990d01e72e4', 'quanto-int4'),
]
IMAGES = ['000000000139.jpg', '000000000285.jpg', '000000000632.jpg']


def memory(pid):
    """Read Linux system and process memory usage in MiB.

    Return available RAM, estimated used system RAM, used swap and process RSS.
    RSS is None if the child has already exited before its status can be read."""
    fields = {}
    for line in Path('/proc/meminfo').read_text().splitlines():
        key, value = line.split(':', 1)
        fields[key] = int(value.split()[0]) / 1024
    rss = None
    try:
        for line in Path(f'/proc/{pid}/status').read_text().splitlines():
            if line.startswith('VmRSS:'):
                rss = int(line.split()[1]) / 1024
    except (FileNotFoundError, ProcessLookupError):
        pass
    return fields['MemAvailable'], fields['MemTotal']-fields['MemAvailable'], fields['SwapTotal']-fields['SwapFree'], rss


def swap_counters():
    """Read cumulative Linux swap-in and swap-out page counters.

    Campaign records use these counters to observe swap activity without clearing
    swap or changing the operating system's cache state."""
    fields = dict(line.split() for line in Path('/proc/vmstat').read_text().splitlines())
    return {key:int(fields[key]) for key in ['pswpin','pswpout']}


def run_campaign(argv=None):
    """Plan and optionally run the complete experiment matrix for one host.

    Without --execute, print the pinned plan and start no model processes. During
    execution, skip completed workloads and start each remaining workload in a new
    child process. Monitor memory and phase timeouts, then save its final status."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--host', choices=['jetson','rpi5'], required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args(argv)
    images = [ROOT/'pics/coco'/name for name in IMAGES]
    for p in images:
        if not p.is_file():
            parser.error(f'Missing image: {p}')
    devices = ['cuda','cpu'] if args.host == 'jetson' else ['cpu']
    # Pin inputs, workload settings and shared source hashes for reproducibility.
    plan = {'schema':'e234-independent-workload-v2', 'host':args.host, 'rounds':10,
            'images':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in images},
            'caps_px':[384,768], 'generated_tokens':[16,64], 'devices':devices,
            'models':[{'name':n,'checkpoint':m,'revision':r,'quantization':q} for n,m,r,q in MODELS],
            'formal_requests':len(devices)*4*3*4*10,
            'model_processes':len(devices)*4*4,
            'requests_per_process':30,
            'cooldown_seconds':30,
            'threads':6 if args.host=='jetson' else 4,
            'scheduling':'One new process per model/device/cap/token workload. Three images per process. CUDA then CPU on Jetson. No simultaneous jobs. Swap and OS caches are never cleared.',
            'limits':{'load_timeout_s':1800,'request_timeout_s':7200,'low_memory_mib':256,'low_memory_consecutive_samples':4,'sample_interval_s':0.5},
            'code_sha256':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [HERE/'run_matrix.py',ROOT/'pipeline_profile.py',ROOT/'weight_quantization.py',ROOT/'fixed_length_comparison.py',ROOT/'diagnostic_capture.py']}}
    print(json.dumps(plan, indent=2), flush=True)
    if not args.execute:
        return
    args.out.mkdir(parents=True, exist_ok=True)
    # Reusing an output directory requires an identical plan and code version.
    planpath=args.out/'plan.json'
    if planpath.exists():
        if json.loads(planpath.read_text()) != plan:
            parser.error('Existing plan differs; use a new output folder')
    else:
        save(planpath,plan)
    # Each job gets a fresh process; three single-image conditions share its model.
    jobs = [(device, name, model, revision, quantization, cap, tokens)
            for device in devices for name,model,revision,quantization in MODELS
            for cap,tokens in [(384,16),(768,16),(768,64),(384,64)]]
    executed_jobs = 0
    for device,name,model,revision,quantization,cap,tokens in jobs:
        job=args.out/device/name/f'cap_{cap}_tokens_{tokens}'
        job.mkdir(parents=True,exist_ok=True)
        # Resume only fully completed workloads; incomplete attempts remain archived.
        completed=[]
        for p in job.glob('attempt_*/profile.json'):
            d=json.loads(p.read_text())
            if d.get('complete') and len(d.get('images',[]))==30 and all(r.get('cap_px')==cap and r.get('target_tokens')==tokens for r in d['images']):
                completed.append(p)
        if completed:
            print(f'Skipping completed job: {device}/{name}/cap_{cap}_tokens_{tokens}',flush=True)
            continue
        if executed_jobs:
            print('Cooling down for 30 seconds after the previous process exited; swap unchanged.',flush=True)
            time.sleep(30)
        executed_jobs += 1
        attempt=job/f'attempt_{len(list(job.glob("attempt_*")))+1:03d}'
        attempt.mkdir()
        context = {'platform':os.uname()._asdict() if hasattr(os.uname(), '_asdict') else list(os.uname()),
                   'memory_before_load_mib':memory(os.getpid()), 'swap_counters_before':swap_counters(),
                   'swap_policy':'Unchanged; no swapoff, swapon or OS cache clearing.'}
        if args.host == 'jetson':
            try:
                query = subprocess.run(['nvpmodel','-q'],capture_output=True,text=True,timeout=5)
                context['power_mode_query'] = {'exit_code':query.returncode,'stdout':query.stdout,'stderr':query.stderr}
            except (OSError,subprocess.TimeoutExpired) as error:
                context['power_mode_query_error'] = str(error)
        save(attempt/'system_context.json',context)
        state=attempt/'state.json'
        save(state,{'phase':'loading','phase_started_monotonic':time.monotonic()})
        # Re-enter this file in worker mode instead of loading models in the scheduler.
        command=[sys.executable,'-u',str(Path(__file__).resolve()),'--worker','--model-id',model,'--revision',revision,
                 '--device',device,'--dtype','float32','--quantization',quantization,'--task','caption',
                 '--joint-images','--fixed-output-tokens','--max-new-tokens',str(tokens),'--max-image-side',str(cap),
                 '--local-files-only','--stage-profiling','on','--request-repeats','10',
                 '--save-progress','--output',str(attempt/'profile.json'),'--state-file',str(state)]
        for image in images:
            command.extend(['--image',str(image)])
        env=dict(os.environ,HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_DEACTIVATE_ASYNC_LOAD='1',
                 MAX_JOBS='1',OMP_NUM_THREADS=str(plan['threads']),MKL_NUM_THREADS=str(plan['threads']))
        print(f'Starting {device}/{name}/cap_{cap}_tokens_{tokens}: {attempt}',flush=True)
        forced=None;low=0;start=time.monotonic();last_progress=start
        with (attempt/'run.log').open('w') as log,(attempt/'memory.csv').open('w',newline='') as mem:
            writer=csv.writer(mem)
            writer.writerow(['elapsed_s','available_mib','system_ram_est_mib','swap_used_mib','process_rss_mib','phase','image','cap_px','target_tokens','round'])
            # Sample memory outside request timing and stop stalled or memory-starved jobs.
            with subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,env=env) as child:
                while child.poll() is None:
                    phase=json.loads(state.read_text())
                    values=memory(child.pid)
                    writer.writerow([time.monotonic()-start,*values,*[phase.get(k) for k in ['phase','image','cap_px','target_tokens','round']]])
                    mem.flush()
                    if time.monotonic()-last_progress >= 60:
                        print(f"Progress {device}/{name}/cap_{cap}_tokens_{tokens}: phase={phase['phase']} image={phase.get('image')} cap={phase.get('cap_px')} tokens={phase.get('target_tokens')} round={phase.get('round')}",flush=True)
                        last_progress=time.monotonic()
                    low=low+1 if values[0]<256 else 0
                    limit=1800 if phase['phase']=='loading' else 7200
                    if low>=4 or time.monotonic()-phase['phase_started_monotonic']>limit:
                        forced='Low-memory guard' if low>=4 else 'Phase timeout'
                        child.terminate()
                        try:child.wait(timeout=10)
                        except subprocess.TimeoutExpired:child.kill();child.wait()
                        break
                    time.sleep(.5)
        profile=attempt/'profile.json'
        data=json.loads(profile.read_text()) if profile.exists() else {}
        status={'host':args.host,'device':device,'model':name,'exit_code':child.returncode,
                'memory_after_exit_mib':memory(os.getpid()),'swap_counters_after':swap_counters(),
                'forced_stop':forced,'complete':bool(data.get('complete')) and child.returncode==0 and not forced,
                'saved_requests':len(data.get('images',[])),'planned_requests':30,'cap_px':cap,'target_tokens':tokens,
                'ended_utc':datetime.now(timezone.utc).isoformat(),'attempt':str(attempt)}
        save(attempt/'status.json',status)
        print(json.dumps(status),flush=True)
    print('Queue finished. Inspect status.json for each model/device; incomplete attempts are preserved.',flush=True)


def now():
    """Return an ISO-formatted UTC timestamp for saved experiment records."""
    return datetime.now(timezone.utc).isoformat()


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


def build_worker_parser():
    """Extend the main profiler's CLI with workload-specific state options.

    Compatibility flags retain the existing E234 invocation. Each request still
    contains one image, uses fixed output tokens and saves progress incrementally."""
    parser = pipeline_parser()
    parser.description = __doc__
    parser.add_argument('--state-file', type=Path)
    parser.add_argument('--joint-images', action='store_true',
                        help='Retain the E234 prompt; requests still contain one image each')
    parser.add_argument('--fixed-output-tokens', action='store_true',
                        help='Compatibility flag; E234 always uses fixed output lengths')
    parser.add_argument('--save-progress', action='store_true',
                        help='Compatibility flag; E234 always saves after each request')
    return parser


def run_workload(args, image_paths, profiler):
    """Run all image conditions for one fixed model/device/workload combination.

    Warm up every image separately, then rotate and reverse the measured image
    order across rounds. Reuse the supplied profiler's loaded model, save each
    request or failure, and return the final result record."""
    generation_kwargs = overrides(args.max_new_tokens)
    generation_kwargs.pop('min_length', None)
    cells = [(path, args.max_image_side, args.max_new_tokens) for path in image_paths]
    record = {
        "schema": "e234-independent-workload-v2", **profiler.metadata,
        "batch_size": 1, "images_per_request": 1,
        "workload": {"cap_px": args.max_image_side, "target_tokens": args.max_new_tokens},
        "process_isolation": "Fresh process/model load for this device/model/workload; three single-image conditions share only this fixed workload.",
        "created_utc": now(), "system_at_load": system_context(),
        "image_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in image_paths},
        "workloads": [{"image": str(p), "cap_px": c, "target_tokens": n} for p,c,n in cells],
        "planned_measured_requests": len(cells) * args.request_repeats,
        "warmups": [], "images": [], "failures": [], "complete": False,
        "schedule": "Fixed workload for the entire process. Warm up all three images once, then rotate and reverse image order across ten repeat blocks.",
        "cache_policy": "Each request builds fresh inputs; no past_key_values or conversation is shared across requests.",
        "memory_scope": "CUDA allocator peaks reset per request; external memory.csv includes loading and labeled request phases.",
    }
    save(args.output, record)
    failed = set()
    execution = 0

    def execute(cell, measured, round_id):
        """Measure and validate one warm-up or formal request, then save progress.

        Check the generated token count and stage-duration closure. Record errors
        and exclude that image condition from later rounds after a failure; other
        conditions continue. Always persist the result and update the worker phase.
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
            if item['generated_tokens_including_special_tokens'] != tokens:
                raise RuntimeError(f"Expected exactly {tokens} generated tokens")
            stages = item.get('stages_seconds')
            if not stages or any(v < 0 for v in stages.values()):
                raise RuntimeError('Missing or negative stage measurements')
            closure = abs(sum(stages.values()) - item['latency_seconds'])
            if closure > max(1e-6, item['latency_seconds'] * 1e-6):
                raise RuntimeError(f'Stage closure failed: {closure}')
            item.update(cap_px=cap, target_tokens=tokens, generation=dict(generation_kwargs),
                        round=round_id, execution_index=execution,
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

    # Warm-ups follow the same measurement path but stay outside formal statistics.
    for cell in cells:
        execute(cell, False, 0)
    # Rotate image order each round and reverse even rounds to balance ordering effects.
    for round_id in range(1, args.request_repeats + 1):
        offset = (round_id - 1) % len(cells)
        ordered = cells[offset:] + cells[:offset]
        if round_id % 2 == 0:
            ordered = ordered[::-1]
        for cell in ordered:
            if (str(cell[0]), cell[1], cell[2]) not in failed:
                execute(cell, True, round_id)
    record['complete'] = len(record['images']) == record['planned_measured_requests'] and not record['failures']
    record['ended_utc'] = now()
    save(args.output, record)
    save(args.state_file, {'phase':'finished', 'phase_started_monotonic':time.monotonic()})
    print(f"Finished: complete={record['complete']} requests={len(record['images'])} failures={len(record['failures'])}", flush=True)

    return record


def run_worker(argv=None):
    """Execute one isolated workload through the shared PipelineProfiler.

    Validate worker arguments and output paths, select the original E234 prompt
    and fixed generation settings, then load one model session. The context manager
    releases its timing hooks and model references when the workload finishes."""
    parser = build_worker_parser()
    args = parser.parse_args(argv)
    if args.check_env:
        print(json.dumps(versions(), indent=2))
        return
    image_paths = collect_image_paths(args, parser)
    if args.output is None or args.state_file is None:
        parser.error('--output and --state-file are required')
    if args.output.exists():
        parser.error('Use a new --output path; existing results are never overwritten')
    if args.stage_profiling != 'on' or args.no_warmup:
        parser.error('E234 requires stage profiling and a separate warm-up for every image')
    if args.joint_images and args.task != 'caption':
        parser.error('--joint-images requires --task caption')
    prompt = 'Briefly describe the provided images.' if args.joint_images else None
    generation = overrides(args.max_new_tokens)
    generation.pop('min_length', None)
    with PipelineProfiler(args, image_paths, prompt=prompt,
                          generation_settings=generation,
                          include_visual_metadata=True) as profiler:
        run_workload(args, image_paths, profiler)


def main(argv=None):
    """Dispatch to one workload worker or to the full campaign scheduler.

    The scheduler launches this same file with --worker as its first argument,
    preserving process isolation while keeping both execution modes in one file."""
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == '--worker':
        return run_worker(argv[1:])
    return run_campaign(argv)


if __name__ == '__main__':
    main()
