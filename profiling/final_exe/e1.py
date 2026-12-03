"""Run the latest E1 single-image feasibility campaign through the shared profiler.

run_campaign() replaces the shell queue. Each configuration gets a fresh supervisor
(run_configuration), which monitors a separate --worker process and records e1.json.
run_worker() delegates all model loading and inference to PipelineProfiler. Formal
runs use one excluded warm-up, five requests, 384 px and exactly 16 output tokens.
"""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pipeline_profile import (
    PipelineProfiler,
    build_parser as pipeline_parser,
    collect_image_paths,
    fixed_generation_settings,
    save_json,
    summarize_measurements,
    versions,
)

MODELS = {
    'smol500': ('HuggingFaceTB/SmolVLM2-500M-Video-Instruct', '7b375e1b73b11138ff12fe22c8f2822d8fe03467'),
    'qwen3': ('Qwen/Qwen3-VL-2B-Instruct', '89644892e4d85e24eaac8bacfd4f463576704203'),
    'smol22': ('HuggingFaceTB/SmolVLM2-2.2B-Instruct', '482adb537c021c86670beed01cd58990d01e72e4'),
}
IMAGE_IDS = (139,)
CONFIGS = ('jetson-cuda', 'jetson-cpu', 'pi-cpu')
SAMPLE_SECONDS = 0.25
FORMAL_ROUNDS = 5


def utc_now():
    """Return an ISO-formatted UTC timestamp for E1 records."""
    return datetime.now(timezone.utc).isoformat()


def write_csv(path, rows):
    """Write configuration or summary rows using a shared CSV column order."""
    with path.open('w', newline='') as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def sys_memory():
    """Read available RAM, estimated system RAM use and swap use from Linux /proc."""
    fields = dict(re.findall(r'^(\w+):[ \t]+(\d+) kB', Path('/proc/meminfo').read_text(), re.M))
    available, total, swap_total, swap_free = (int(fields[k])/1024 for k in
        ('MemAvailable', 'MemTotal', 'SwapTotal', 'SwapFree'))
    return available, total - available, swap_total - swap_free


def run_configuration(args):
    """Monitor one fresh model worker and save its feasibility/memory record.

    Keep the existing timeout, low-memory guard, failure classification, five-round
    validation and whole-process memory accounting. No model is loaded here."""
    import resource

    if sys.platform != 'linux':
        raise SystemExit('Run the E1 experiment on the Linux testbed.')
    driver = Path(__file__).resolve()
    images = [args.image_dir / f'{i:012d}.jpg' for i in IMAGE_IDS[:args.images]]
    for image in images:
        if not image.is_file():
            raise SystemExit(f'Missing input image: {image}')
    model_id, revision = MODELS[args.model]
    device = args.config.split('-')[1]
    rounds = 1 if args.pilot else FORMAL_ROUNDS
    out = args.out / args.config / args.model / args.dtype
    if args.quantization != 'none':
        out = out / args.quantization
    if args.stage_profiling == 'on':
        out = out / 'stage_on'
    out = out / f'n{args.images}' / ('pilot' if args.pilot else 'formal')
    out.mkdir(parents=True, exist_ok=False)
    # This supervisor launches a model worker from the same file and samples memory externally.
    command = [sys.executable, '-u', str(driver), '--worker', '--model-id', model_id, '--revision', revision,
               '--device', device, '--dtype', args.dtype, '--task', 'caption', '--local-files-only',
               '--joint-images', '--quantization', args.quantization, '--stage-profiling', args.stage_profiling,
               '--max-image-side', '384',
               '--max-new-tokens', '16', '--fixed-output-tokens', '--request-repeats', str(rounds),
               '--save-progress', '--output', str(out / 'profile.json')]
    for image in images:
        command.extend(['--image', str(image)])
    if args.pilot:
        command.append('--no-warmup')

    start_utc = utc_now()
    baseline_available, baseline_ram, baseline_swap = sys_memory()
    available, used, swap = baseline_available, baseline_ram, baseline_swap
    print(f'Running {args.config} {args.model} {args.dtype} | {args.images} images | {rounds} rounds: {out}', flush=True)
    forced = None
    with (out / 'run.log').open('w') as log, (out / 'memory.csv').open('w', newline='') as mem:
        writer = csv.writer(mem)
        writer.writerow(['elapsed_s','mem_available_mib','system_ram_used_est_mib','system_swap_used_mib','process_rss_mib'])
        env = dict(os.environ, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
        if args.quantization != 'none':
            # Bound loading memory by converting each weight before materializing the next.
            env['HF_DEACTIVATE_ASYNC_LOAD'] = '1'
        with subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=env) as child:
            start = time.monotonic()
            low_samples = 0
            while child.poll() is None:
                elapsed = time.monotonic() - start
                avail, ram, used_swap = sys_memory()
                try:
                    match = re.search(r'^VmRSS:[ \t]+(\d+) kB', Path(f'/proc/{child.pid}/status').read_text(), re.M)
                except FileNotFoundError:
                    match = None
                writer.writerow([elapsed, avail, ram, used_swap, int(match[1])/1024 if match else None])
                mem.flush()
                available, used, swap = min(available, avail), max(used, ram), max(swap, used_swap)
                low_samples = low_samples + 1 if avail < 256 else 0
                if elapsed >= args.timeout or low_samples >= 4:
                    forced = 'Timeout' if elapsed >= args.timeout else 'Guard stop'
                    try:
                        child.terminate()
                        child.wait(timeout=3)
                    except subprocess.TimeoutExpired:
                        child.kill()
                        child.wait()
                    except ProcessLookupError:
                        pass
                    break
                time.sleep(SAMPLE_SECONDS)

    # Preserve observed failure causes; a killed process is not automatically confirmed OOM.
    log = (out / 'run.log').read_text(errors='replace')
    profile_path = out / 'profile.json'
    profile = json.loads(profile_path.read_text()) if profile_path.exists() else {}
    requests = profile.get('images', [])
    expected_images = [p.name for p in images]
    valid = [r for r in requests if r['generated_tokens_including_special_tokens'] == 16 and
             [Path(p).name for p in r.get('joint_images', [r['image']])] == expected_images]
    profile_matches = (profile.get('quantization', 'none') == args.quantization and
                       profile.get('stage_profiling', 'off') == args.stage_profiling)
    if args.quantization == 'quanto-int4':
        profile_matches = profile_matches and bool(
            (profile.get('quantization_details') or {}).get('quantized_linear_count'))
    if not profile_matches:
        valid = []
    attempted = len(re.findall(r'^Measuring (?:request|image) \d+/', log, re.M))
    error = log.lower()
    if forced:
        status = forced
    elif child.returncode == 0 and profile.get('complete') and len(valid) == rounds:
        status = 'Pass'
    elif child.returncode == -9:
        status = 'Killed (unconfirmed)'
    elif any(s in error for s in ('out of memory', "can't allocate memory", 'std::bad_alloc', 'memoryerror')):
        status = 'OOM'
    elif any(s in error for s in ('cached files', 'cached snapshot', 'localentrynotfounderror', 'disk cache')):
        status = 'Cache missing'
    elif any(s in error for s in ('cuda is unavailable', 'not implemented for', 'cannot import name', 'modulenotfounderror')):
        status = 'Unsupported'
    elif 'expected exactly' in error or 'did not generate exactly' in error or (child.returncode == 0 and len(valid) != rounds):
        status = 'Invalid output'
    else:
        status = 'Error'
    values = sorted(r['latency_seconds'] for r in valid)
    gpu = [r['memory']['peak_allocated_mb'] for r in valid if 'peak_allocated_mb' in r['memory']]
    reserved = [r['memory']['peak_reserved_mb'] for r in valid if 'peak_reserved_mb' in r['memory']]
    # Whole-process peaks include model loading and warm-up, while latency excludes warm-up.
    record = dict(config=args.config, host=os.uname().nodename, kernel=os.uname().release,
        model=args.model, model_id=model_id, revision=revision, dtype=args.dtype, image_count=args.images,
        quantization=args.quantization, stage_profiling=args.stage_profiling,
        load_environment={'HF_DEACTIVATE_ASYNC_LOAD': env.get('HF_DEACTIVATE_ASYNC_LOAD')},
        quantization_details=profile.get('quantization_details'),
        stage_summary=profile.get('summary', {}).get('stages'),
        image_ids=expected_images, image_sha256=[hashlib.sha256(p.read_bytes()).hexdigest() for p in images],
        batch_size=1, cap_px=384, output_tokens=16, mode='pilot' if args.pilot else 'formal',
        start_utc=start_utc, end_utc=utc_now(), status=status, exit_code=child.returncode,
        failure_phase=None if status=='Pass' else 'inference' if attempted else 'warmup' if 'Warm-up:' in log else 'load/setup',
        load_succeeded='Model loaded in' in log, load_s=profile.get('load_seconds_including_download_if_needed'),
        warmup_passed=profile.get('warmup_request', {}).get('generated_tokens_including_special_tokens') == 16,
        planned=rounds, attempted=attempted, passed=len(valid), unattempted=max(0,rounds-attempted),
        median_s=statistics.median(values) if values else None,
        p90_s=values[math.ceil(.9 * len(values))-1] if values else None,
        min_s=min(values, default=None), max_s=max(values, default=None),
        ram_at_start_mib=baseline_ram, peak_system_ram_est_mib=used, min_available_mib=available,
        peak_process_rss_mib=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss/1024,
        swap_at_start_mib=baseline_swap, peak_system_swap_mib=swap, peak_swap_increase_mib=swap-baseline_swap,
        peak_cuda_allocated_mib=max(gpu, default=None), peak_cuda_reserved_mib=max(reserved, default=None),
        sample_interval_s=SAMPLE_SECONDS, environment=profile.get('environment'), command=command)
    (out / 'e1.json').write_text(json.dumps(record, indent=2) + '\n')
    print(f'{status}: {len(valid)}/{attempted} attempted; {rounds} planned; {out}', flush=True)
    return 0 if status == 'Pass' else 1



def active_experiments():
    """Find another E1/E234/E5 job before starting the complete device queue."""
    rows = subprocess.run(['ps', '-u', str(os.getuid()), '-o', 'pid=,args='],
                          capture_output=True, text=True, check=True).stdout.splitlines()
    markers = [
        'final_exe/e1.py', 'final_exe/e234.py', 'final_exe/e5.py',
        'profiling.final_exe.e1', 'profiling.final_exe.e234', 'profiling.final_exe.e5',
        'e1/run_matrix.py', 'e1_feasibility.py run', 'e1_stageoff_r5/launch.sh',
        'e234/run_matrix.py', 'e5/run_matrix.py', 'e5/e5_profile.py',
        'e5_10ms_r3/run_matrix.py', 'e5_10ms_r3/e5_profile.py',
    ]
    return [row.strip() for row in rows
            if any(marker in row for marker in markers)
            and not row.lstrip().startswith(str(os.getpid()) + ' ')]


def run_campaign(argv=None):
    """Print a pinned single-image plan, or execute all device configurations serially.

    Each supervisor is itself a fresh process so process-peak RSS does not inherit
    a previous configuration's RUSAGE_CHILDREN maximum. The original 30 s pauses,
    thread limits, stage-off settings, five repeats and failure continuation remain.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--host', choices=['jetson', 'rpi5'], required=True)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args(argv)
    image = ROOT/'pics/coco/000000000139.jpg'
    if not image.is_file():
        parser.error(f'Missing image: {image}')
    configs = ['jetson-cuda', 'jetson-cpu'] if args.host == 'jetson' else ['pi-cpu']
    jobs = [(config, model, quant) for config in configs for model in MODELS
            for quant in ['none', 'quanto-int4']]
    sources = [Path(__file__).resolve(), ROOT/'pipeline_profile.py',
               ROOT/'diagnostic_capture.py',
               ROOT/'weight_quantization.py']
    plan = {
        'schema': 'e1-single-image-stageoff-r5-v1', 'host': args.host,
        'models': {name: {'checkpoint': model, 'revision': revision}
                   for name, (model, revision) in MODELS.items()},
        'configurations': configs, 'quantization': ['none', 'quanto-int4'],
        'image': str(image), 'image_sha256': hashlib.sha256(image.read_bytes()).hexdigest(),
        'images_per_request': 1, 'cap_px': 384, 'output_tokens': 16,
        'task': 'caption', 'prompt': 'Briefly describe the provided images.',
        'dtype': 'float32', 'stage_profiling': 'off', 'formal_rounds': FORMAL_ROUNDS,
        'warmups_per_configuration': 1, 'planned_configurations': len(jobs),
        'planned_measured_requests': len(jobs)*FORMAL_ROUNDS,
        'threads': 6 if args.host == 'jetson' else 4, 'cooldown_seconds': 30,
        'limits': {'timeout_s': 14400, 'low_memory_mib': 256,
                   'consecutive_low_samples': 4, 'sample_interval_s': SAMPLE_SECONDS},
        'memory_scope': 'Fresh supervisor and model processes per configuration; peaks include loading, warm-up and measured requests.',
        'swap_policy': 'Swap and OS caches unchanged.',
        'code_sha256': {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
    }
    print(json.dumps(plan, indent=2), flush=True)
    if not args.execute:
        return 0
    if sys.platform != 'linux':
        parser.error('Run the full E1 campaign on the Linux testbed; --worker also supports local validation')
    active = active_experiments()
    if active:
        raise RuntimeError('Another experiment is active:\n' + '\n'.join(active))
    if shutil.which('ninja') is None:
        raise RuntimeError('ninja is required for the INT4 configurations')
    env = dict(os.environ, MAX_JOBS='1', HF_DEACTIVATE_ASYNC_LOAD='1',
               HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
               OMP_NUM_THREADS=str(plan['threads']), MKL_NUM_THREADS=str(plan['threads']))
    subprocess.run([sys.executable, '-c', 'import torch, optimum.quanto'], env=env, check=True)
    if args.out is None:
        parent = ROOT/'results/e1_stageoff_r5'
        parent.mkdir(parents=True, exist_ok=True)
        output = Path(tempfile.mkdtemp(prefix=args.host+'.', dir=parent))
    else:
        output = args.out
        output.mkdir(parents=True, exist_ok=False)
    save_json(output/'plan.json', plan)
    failures = []
    with (output/'queue.log').open('w') as log:
        def emit(message):
            """Mirror queue and child-supervisor output to the terminal and queue log."""
            print(message, flush=True)
            log.write(message+'\n')
            log.flush()
        emit(f'E1 output: {output}')
        emit('Stage profiling: off; formal repeats: 5; separate warm-up; no pilot.')
        for index, (config, model, quant) in enumerate(jobs):
            if index:
                time.sleep(30)
            command = [sys.executable, '-u', str(Path(__file__).resolve()), 'run',
                       '--config', config, '--model', model, '--dtype', 'float32',
                       '--quantization', quant, '--stage-profiling', 'off', '--images', '1',
                       '--image-dir', str(image.parent), '--timeout', '14400', '--out', str(output)]
            emit(f'Running configuration: {config} {model} {quant}')
            with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  text=True, env=env) as child:
                for line in child.stdout:
                    emit(line.rstrip('\n'))
                code = child.wait()
            if code:
                failures.append({'config': config, 'model': model, 'quantization': quant, 'exit_code': code})
                emit('Configuration failed or stopped; records preserved. Continuing.')
        save_json(output/'queue_status.json', {'ended_utc': utc_now(), 'planned_configurations': len(jobs),
                                         'successful_configurations': len(jobs)-len(failures),
                                         'failed_configurations': failures, 'all_complete': not failures})
        emit(f'E1 queue finished. Inspect every e1.json for configuration status: {output}')
    return 0


def build_worker_parser():
    """Extend shared profiling arguments for E1's fixed single-image worker."""
    parser = pipeline_parser()
    parser.description = __doc__
    parser.set_defaults(max_new_tokens=16, max_image_side=384, request_repeats=FORMAL_ROUNDS,
                        stage_profiling='off', task='caption')
    parser.add_argument('--joint-images', action='store_true', help='Compatibility flag; only one image is supported')
    parser.add_argument('--fixed-output-tokens', action='store_true')
    parser.add_argument('--save-progress', action='store_true')
    return parser


def run_worker(argv=None):
    """Load one shared profiler and preserve E1's warm-up, repeat and profile schema."""
    parser = build_worker_parser()
    args = parser.parse_args(argv)
    if args.check_env:
        print(json.dumps(versions(), indent=2))
        return 0
    images = collect_image_paths(args, parser)
    if len(images) != 1:
        parser.error('The current E1 experiment supports exactly one image per request')
    if args.task != 'caption' or args.max_new_tokens != 16 or args.max_image_side != 384:
        parser.error('E1 uses caption, a 384 px cap and exactly 16 generated tokens')
    if args.output is None or args.output.exists():
        parser.error('Provide a new --output path; existing profiles are never overwritten')
    generation = fixed_generation_settings(16)
    generation.pop('min_length', None)
    with PipelineProfiler(args, images, prompt='Briefly describe the provided images.',
                          generation_settings=generation, include_visual_metadata=True) as profiler:
        meta = profiler.metadata
        # Keep E1 profile fields stable so existing e1.json validation still applies.
        record = {
            'purpose': 'single-image feasibility; warm-up excluded from measured statistics',
            'model': meta['model'], 'task': 'caption', 'device': meta['device'], 'dtype': meta['dtype'],
            'attention_backend': meta['attention_backend'], 'quantization': meta['quantization'],
            'quantization_details': meta['quantization_details'], 'revision': meta['revision'],
            'load_on_cpu_first': args.load_on_cpu_first, 'prompt': meta['prompt'],
            'max_new_tokens': 16, 'max_image_side': 384, 'generation': generation,
            'load_seconds_including_download_if_needed': meta['load_seconds'],
            'warmup': not args.no_warmup, 'images': [], 'environment': meta['environment'],
            'stage_profiling': args.stage_profiling, 'complete': False,
        }
        save_json(args.output, record)
        def measure(measured, index):
            """Call the shared request path and retain the E1 result fields and token check."""
            item = profiler.measure(images[0], measured=measured, execution_index=index,
                                    repeat_index=index if measured else 0)
            # These extra shared visual fields were not part of the E1 profile schema.
            for key in ['image_grid_thw', 'visual_placeholder_token_id', 'visual_placeholder_tokens']:
                item.pop(key, None)
            item.update(round=index if measured else 0, execution_index=index)
            return item
        # Warm-up uses the same shared request implementation but stays outside the formal list.
        if not args.no_warmup:
            print(f'Warm-up: {images[0]}', flush=True)
            item = measure(False, 0)
            record['warmup_request'] = item
            save_json(args.output, record)
            if item['generated_tokens_including_special_tokens'] != 16:
                raise RuntimeError('Warm-up did not generate exactly 16 tokens')
        # Save every formal result before validating its length, preserving partial evidence on failure.
        for index in range(1, args.request_repeats+1):
            print(f'Measuring request {index}/{args.request_repeats}: 1 images', flush=True)
            item = measure(True, index)
            record['images'].append(item)
            save_json(args.output, record)
            if item['generated_tokens_including_special_tokens'] != 16:
                raise RuntimeError('Request did not generate exactly 16 tokens')
            print(f"  latency={item['latency_seconds']:.3f}s, generated_tokens=16", flush=True)
        record['summary'] = summarize_measurements(record['images'])
        record['complete'] = True
        save_json(args.output, record)
    return 0


def report(args):
    """Export single-image configuration tables and PNG feasibility/memory figures."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    records = []
    seen = set()
    for path in sorted(args.input.rglob('e1.json')):
        row = json.loads(path.read_text())
        if row['image_count'] != 1:
            raise SystemExit('Use current single-image E1 records; legacy multi-image reports are not supported')
        row.setdefault('quantization', 'none')
        row.setdefault('stage_profiling', 'off')
        key = tuple(row[k] for k in ['config', 'model', 'dtype', 'quantization', 'stage_profiling', 'mode'])
        if key in seen:
            raise SystemExit(f'Duplicate configuration {key}; choose one campaign for the report.')
        seen.add(key)
        records.append(row)
    if not records:
        raise SystemExit(f'No E1 results found under {args.input}')
    if len({(tuple(r['image_ids']), tuple(r['image_sha256'])) for r in records}) != 1:
        raise SystemExit('Image contents/order differ among single-image configurations')
    args.out.mkdir(parents=True, exist_ok=False)
    excluded = {'command', 'environment', 'load_environment', 'image_ids', 'image_sha256', 'quantization_details', 'stage_summary'}
    write_csv(args.out/'e1_runs.csv', [{k:v for k,v in r.items() if k not in excluded} for r in records])
    labels = [f"{r['config']} / {r['model']} / {r['dtype']} / {r['quantization']} / stages {r['stage_profiling']}" for r in records]
    def number(value):
        """Format unavailable measurements explicitly instead of plotting them as zero."""
        return '-' if value is None else f'{value:.2f}'
    table_rows = [{'configuration': label, 'result': f"{r['passed']}/{r['planned']} {r['status']}",
                   'median_s': r.get('median_s'), 'p90_s': r.get('p90_s'),
                   'peak_rss_mib': r.get('peak_process_rss_mib'), 'swap_increase_mib': r.get('peak_swap_increase_mib')}
                  for label, r in zip(labels, records)]
    write_csv(args.out/'e1_feasibility_matrix.csv', table_rows)
    fig, ax = plt.subplots(figsize=(16, 1.6+.42*len(records)))
    ax.axis('off')
    cells = [[r['configuration'], r['result'], number(r['median_s']), number(r['p90_s']),
              number(r['peak_rss_mib']), number(r['swap_increase_mib'])] for r in table_rows]
    table = ax.table(cellText=cells, colLabels=['Configuration', 'Result', 'Median (s)', 'P90 (s)', 'Peak RSS (MiB)', 'Swap delta (MiB)'],
                     colWidths=[.43,.17,.1,.1,.1,.1], cellLoc='center', bbox=[0,0,1,.88])
    table.auto_set_font_size(False);table.set_fontsize(8)
    for (r,c),cell in table.get_celld().items():
        cell.set_edgecolor('white')
        cell.set_facecolor('#213954' if r==0 else '#d9efe4' if records[r-1]['status']=='Pass' else '#f5dcd8')
        if r==0:cell.get_text().set_color('white')
    ax.set_title('E1 single-image deployment feasibility', loc='left', fontweight='bold')
    fig.tight_layout();fig.savefig(args.out/'e1_feasibility_matrix.png',dpi=180);plt.close(fig)
    metrics = [('peak_system_ram_est_mib','Estimated system RAM in use'), ('peak_process_rss_mib','Process peak RSS'),
               ('peak_cuda_allocated_mib','CUDA peak allocated during inference'), ('peak_swap_increase_mib','Peak system swap increase')]
    fig, axes = plt.subplots(2,2,figsize=(16,max(9,.5*len(records))))
    for ax,(key,title) in zip(axes.flat,metrics):
        values = [r.get(key) if r['status']=='Pass' else None for r in records]
        ax.barh(range(len(records)),[v if v is not None else math.nan for v in values],color='#3d7c9e')
        ax.set_yticks(range(len(records)), labels, fontsize=6)
        ax.invert_yaxis();ax.set_title(title);ax.set_xlabel('MiB');ax.grid(axis='x',alpha=.2)
    fig.suptitle('E1 single-image memory footprint (successful configurations)',fontweight='bold')
    fig.tight_layout();fig.savefig(args.out/'e1_peak_memory.png',dpi=180);plt.close(fig)
    print(f'Summarized {len(records)} E1 configurations in {args.out}')
    return 0


def cache(args):
    """Download the pinned checkpoint for the requested model into the Hugging Face cache."""
    from huggingface_hub import snapshot_download
    model_id, revision = MODELS[args.model]
    print(snapshot_download(model_id, revision=revision, allow_patterns=['*.json','*.safetensors','*.txt','*.jinja','*.model']))
    return 0


def run_command(argv=None):
    """Parse a single-configuration run, result report or pinned-model cache command."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command_name', required=True)
    runner = commands.add_parser('run')
    runner.add_argument('--config', required=True, choices=CONFIGS)
    runner.add_argument('--model', required=True, choices=MODELS)
    runner.add_argument('--dtype', default='float32', choices=('float32','float16','bfloat16'))
    runner.add_argument('--quantization', default='none', choices=('none', 'quanto-int4'))
    runner.add_argument('--stage-profiling', default='off', choices=('off', 'on'))
    runner.add_argument('--images', required=True, type=int, choices=(1,))
    runner.add_argument('--image-dir', type=Path, default=ROOT/'pics/coco')
    runner.add_argument('--pilot', action='store_true')
    runner.add_argument('--timeout', type=int, default=14400)
    runner.add_argument('--out', required=True, type=Path)
    renderer = commands.add_parser('report')
    renderer.add_argument('--input', required=True, type=Path)
    renderer.add_argument('--out', required=True, type=Path)
    downloader = commands.add_parser('cache')
    downloader.add_argument('--model', required=True, choices=MODELS)
    args = parser.parse_args(argv)
    if args.command_name == 'run' and args.timeout < 1:
        parser.error('--timeout must be positive')
    if args.command_name == 'run' and args.stage_profiling == 'on' and args.images != 1:
        parser.error('Stage profiling currently supports --images 1')
    return {'run':run_configuration, 'report':report, 'cache':cache}[args.command_name](args)



def main(argv=None):
    """Dispatch campaign, compatibility run/report/cache commands, or an isolated worker."""
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ['--worker']:
        return run_worker(argv[1:])
    if argv and argv[0] in {'run', 'report', 'cache'}:
        return run_command(argv)
    return run_campaign(argv)


if __name__ == '__main__':
    sys.exit(main())
