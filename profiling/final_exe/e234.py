"""Run E2/E3/E4 campaigns and individual workloads through the shared profiler.

run_campaign() manages isolated processes, memory and timeouts. run_worker()
loads one shared PipelineProfiler; run_workload() owns image scheduling and saves.
The internal --worker entry starts a fresh process for each fixed workload.
"""
import argparse
import csv
import hashlib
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
    sources = [Path(__file__).resolve(), ROOT/'pipeline_profile.py',
               ROOT/'weight_quantization.py', ROOT/'diagnostic_capture.py',
               Path(__file__).with_name('workload.py')]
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
                   'memory_before_load_mib':read_memory_mib(os.getpid()), 'swap_counters_before':swap_counters(),
                   'swap_policy':'Unchanged; no swapoff, swapon or OS cache clearing.'}
        if args.host == 'jetson':
            try:
                query = subprocess.run(['nvpmodel','-q'],capture_output=True,text=True,timeout=5)
                context['power_mode_query'] = {'exit_code':query.returncode,'stdout':query.stdout,'stderr':query.stderr}
            except (OSError,subprocess.TimeoutExpired) as error:
                context['power_mode_query_error'] = str(error)
        save_json(attempt/'system_context.json',context)
        state=attempt/'state.json'
        save_json(state,{'phase':'loading','phase_started_monotonic':time.monotonic()})
        # Re-enter this file in worker mode instead of loading models in the scheduler.
        command=[sys.executable,'-u',str(Path(__file__).resolve()),'--worker','--model-id',model,'--revision',revision,
                 '--device',device,'--dtype','float32','--quantization',quantization,'--task','caption',
                 '--max-new-tokens',str(tokens),'--max-image-side',str(cap),
                 '--local-files-only','--stage-profiling','on','--request-repeats','10',
                 '--output',str(attempt/'profile.json'),'--state-file',str(state)]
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
                    values=read_memory_mib(child.pid)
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
                'memory_after_exit_mib':read_memory_mib(os.getpid()),'swap_counters_after':swap_counters(),
                'forced_stop':forced,'complete':bool(data.get('complete')) and child.returncode==0 and not forced,
                'saved_requests':len(data.get('images',[])),'planned_requests':30,'cap_px':cap,'target_tokens':tokens,
                'ended_utc':utc_now(),'attempt':str(attempt)}
        save_json(attempt/'status.json',status)
        print(json.dumps(status),flush=True)
    print('Queue finished. Inspect status.json for each model/device; incomplete attempts are preserved.',flush=True)


def run_worker(argv=None):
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
        parser.error('E234 requires captioning, stage profiling and per-image warm-ups')
    generation = caption_generation_settings(args.max_new_tokens)
    with PipelineProfiler(args, images, prompt=CAPTION_PROMPT,
                          generation_settings=generation,
                          include_visual_metadata=True) as profiler:
        run_workload(
            args, images, profiler, generation,
            schema='e234-independent-workload-v2',
            schedule='Fixed workload for the entire process. Warm up all three images once, then rotate and reverse image order across ten repeat blocks.',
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
