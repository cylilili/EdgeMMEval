"""Run E2/E3/E4 campaigns and individual workloads through the shared profiler.

run_campaign() manages isolated processes, memory and timeouts. run_worker()
loads one shared PipelineProfiler; run_workload() owns image scheduling and saves.
The internal --worker entry starts a fresh process for each fixed workload.
"""
import argparse
import csv
import hashlib
from functools import partial
from itertools import product
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from diagnostic_capture import utc_now
from final_exe.workload import (
    CAPTION_PROMPT,
    IMAGES,
    MEMORY_LOG_COLUMNS,
    MODELS,
    caption_generation_settings,
    read_memory_mib,
    run_workload,
    watch_worker,
    workload_parser,
)
from pipeline_profile import (
    PipelineProfiler,
    collect_image_paths,
    save_json,
    versions,
)

WORKLOADS = ((384, 16), (768, 16), (768, 64), (384, 64))
FORMAL_ROUNDS = 10
COOLDOWN_SECONDS = 30
LIMITS = {'load_timeout_s': 1800, 'request_timeout_s': 7200, 'low_memory_mib': 256,
          'low_memory_consecutive_samples': 4, 'sample_interval_s': 0.5}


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
    jobs = list(product(devices, MODELS, WORKLOADS))
    requests_per_process = len(images) * FORMAL_ROUNDS
    # Pin inputs, workload settings and shared source hashes for reproducibility.
    sources = [Path(__file__).resolve(), ROOT/'pipeline_profile.py',
               ROOT/'weight_quantization.py', ROOT/'diagnostic_capture.py',
               Path(__file__).with_name('workload.py')]
    plan = {'schema':'e234-independent-workload-v2', 'host':args.host, 'rounds':FORMAL_ROUNDS,
            'images':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in images},
            'caps_px':sorted({cap for cap, _ in WORKLOADS}),
            'generated_tokens':sorted({tokens for _, tokens in WORKLOADS}), 'devices':devices,
            'models':[{'name':n,'checkpoint':m,'revision':r,'quantization':q} for n,m,r,q in MODELS],
            'formal_requests':len(jobs)*requests_per_process,
            'model_processes':len(jobs),
            'requests_per_process':requests_per_process,
            'cooldown_seconds':COOLDOWN_SECONDS,
            'threads':6 if args.host=='jetson' else 4,
            'scheduling':'One new process per model/device/cap/token workload. Three images per process. CUDA then CPU on Jetson. No simultaneous jobs. Swap and OS caches are never cleared.',
            'limits':LIMITS,
            'code_sha256':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}}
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
        save_json(planpath,plan)

    run_jobs(args.out, plan, jobs, images,
             worker_command=[sys.executable, '-u', str(Path(__file__).resolve()), '--worker'])
    print('Queue finished. Inspect status.json for each model/device; incomplete attempts are preserved.',flush=True)


def completed_workload(path, cap, tokens, *, requests_per_process):
    """Keep the original E234 completion check for its saved profiles."""
    profile = json.loads(path.read_text())
    requests = profile.get('images', [])
    return (
        profile.get('complete')
        and len(requests) == requests_per_process
        and all(row.get('cap_px') == cap and row.get('target_tokens') == tokens for row in requests)
    )


def stop_worker(child):
    """Terminate a running latency worker after a timeout or interruption."""
    if child.poll() is None:
        child.terminate()
        try:
            child.wait(timeout=10)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait()


def run_jobs(out, plan, jobs, images, *, worker_command, is_complete=None, stop_process=None,
             cooldown_before_first=False):
    """Run isolated caption jobs with the E234 diagnostics and process limits."""
    host = plan['host']
    rounds = plan['rounds']
    requests_per_process = plan['requests_per_process']
    phase_timeouts = {'loading': plan['limits']['load_timeout_s']}
    if 'idle_baseline_timeout_s' in plan['limits']:
        phase_timeouts['idle_baseline'] = plan['limits']['idle_baseline_timeout_s']
    if is_complete is None:
        is_complete = partial(completed_workload, requests_per_process=requests_per_process)
    terminate = stop_process or stop_worker
    # Each job gets a fresh process; three single-image conditions share its model.
    needs_cooldown = cooldown_before_first
    completed_jobs = 0
    for device, (name, model, revision, quantization), (cap, tokens) in jobs:
        job=out/device/name/f'cap_{cap}_tokens_{tokens}'
        job.mkdir(parents=True,exist_ok=True)
        # Resume only fully completed workloads; incomplete attempts remain archived.
        if any(is_complete(path, cap, tokens) for path in job.glob('attempt_*/profile.json')):
            completed_jobs += 1
            print(f'Skipping completed job: {device}/{name}/cap_{cap}_tokens_{tokens}',flush=True)
            continue
        if needs_cooldown:
            cooldown = plan['cooldown_seconds']
            print(f'Cooling down for {cooldown} seconds after the previous process exited; swap unchanged.',flush=True)
            time.sleep(cooldown)
        needs_cooldown = True
        attempt_numbers = (path.name.removeprefix('attempt_') for path in job.glob('attempt_*'))
        last_attempt = max((int(number) for number in attempt_numbers if number.isdecimal()), default=0)
        attempt = job / f'attempt_{last_attempt + 1:03d}'
        attempt.mkdir()
        context = {'platform':os.uname()._asdict() if hasattr(os.uname(), '_asdict') else list(os.uname()),
                   'memory_before_load_mib':read_memory_mib(os.getpid()), 'swap_counters_before':swap_counters(),
                   'swap_policy':'Unchanged; no swapoff, swapon or OS cache clearing.'}
        if host == 'jetson':
            try:
                query = subprocess.run(['nvpmodel','-q'],capture_output=True,text=True,timeout=5)
                context['power_mode_query'] = {'exit_code':query.returncode,'stdout':query.stdout,'stderr':query.stderr}
            except (OSError,subprocess.TimeoutExpired) as error:
                context['power_mode_query_error'] = str(error)
        save_json(attempt/'system_context.json',context)
        state=attempt/'state.json'
        save_json(state,{'phase':'loading','phase_started_monotonic':time.monotonic()})
        command=[*worker_command,'--model-id',model,'--revision',revision,
                 '--device',device,'--dtype','float32','--quantization',quantization,'--task','caption',
                 '--max-new-tokens',str(tokens),'--max-image-side',str(cap),
                 '--local-files-only','--stage-profiling','on','--request-repeats',str(rounds),
                 '--output',str(attempt/'profile.json'),'--state-file',str(state)]
        for image in images:
            command.extend(['--image',str(image)])
        env=dict(os.environ,HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_DEACTIVATE_ASYNC_LOAD='1',
                 MAX_JOBS='1',OMP_NUM_THREADS=str(plan['threads']),MKL_NUM_THREADS=str(plan['threads']))

        print(f'Starting {device}/{name}/cap_{cap}_tokens_{tokens}: {attempt}',flush=True)
        started_at = time.monotonic()
        with (attempt/'run.log').open('w') as log, (attempt/'memory.csv').open('w', newline='') as mem:
            csv.writer(mem).writerow(MEMORY_LOG_COLUMNS)
            # Sample memory outside request timing and stop stalled or memory-starved jobs.
            with subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=env,
                                  start_new_session=stop_process is not None) as child:
                try:
                    forced = watch_worker(
                        child, state, mem, started_at, job=job.relative_to(out),
                        phase_timeouts=phase_timeouts, request_timeout=plan['limits']['request_timeout_s'],
                    )
                finally:
                    terminate(child)
        profile=attempt/'profile.json'
        data=json.loads(profile.read_text()) if profile.exists() else {}
        status={'host':host,'device':device,'model':name,'exit_code':child.returncode,
                'memory_after_exit_mib':read_memory_mib(os.getpid()),'swap_counters_after':swap_counters(),
                'forced_stop':forced,'complete':bool(data.get('complete')) and child.returncode==0 and not forced,
                'saved_requests':len(data.get('images',[])),'planned_requests':requests_per_process,'cap_px':cap,'target_tokens':tokens,
                'ended_utc':utc_now(),'attempt':str(attempt)}
        save_json(attempt/'status.json',status)
        print(json.dumps(status),flush=True)
        completed_jobs += status['complete']
    return completed_jobs


def run_worker(argv=None, *, schema='e234-independent-workload-v2'):
    """Run one stage-timed caption workload in an isolated process."""
    parser = workload_parser(__doc__)
    args = parser.parse_args(argv)
    if args.check_env:
        print(json.dumps(versions(), indent=2))
        return
    images = collect_image_paths(args, parser)
    if args.output is None or args.state_file is None:
        parser.error('--output and --state-file are required')
    if args.output.exists():
        parser.error('Use a new --output path; existing results are never overwritten')
    if args.task != 'caption' or args.stage_profiling != 'on' or args.no_warmup:
        parser.error('This worker requires captioning, stage profiling and per-image warm-ups')
    generation = caption_generation_settings(args.max_new_tokens)
    with PipelineProfiler(args, images, prompt=CAPTION_PROMPT,
                          generation_settings=generation,
                          include_visual_metadata=True) as profiler:
        run_workload(
            args, images, profiler, generation,
            schema=schema,
            schedule=(
                'Fixed workload for the entire process. Warm up all three images once, then rotate and reverse image order '
                f'across {"ten" if args.request_repeats == FORMAL_ROUNDS else args.request_repeats} repeat blocks.'
            ),
        )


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
