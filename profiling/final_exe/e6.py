"""Run E6: Joint Characterization of Latency and Energy Trade-offs."""
import argparse
import fcntl
from functools import partial
import hashlib
from itertools import product
import json
from pathlib import Path
import sys

SCRIPT = Path(__file__).resolve()
ROOT = SCRIPT.parents[1]
sys.path.insert(0, str(ROOT))
from diagnostic_capture import utc_now
from final_exe import e234
from final_exe.workload import CAPTION_PROMPT, IMAGES, MODELS
from pipeline_profile import save_json

SCHEMA = 'e6-independent-workload-v1'
E6_MODELS = tuple(model for model in MODELS if model[0] in ('smol500_int4', 'qwen3_int4'))
CAPS = (384, 768)
TOKENS = (16, 32, 48, 64)
DEVICES = {'jetson': ('cuda', 'cpu'), 'rpi5': ('cpu',)}


def completed_attempt(path, cap, tokens, *, expected, energy):
    """Check that the attempt has every warm-up and measured round for the job."""
    status = path.with_name('status.json')
    if status.exists() and not json.loads(status.read_text()).get('complete'):
        return False
    profile = json.loads(path.read_text())
    if not profile.get('complete'):
        return False
    measured = profile['images']
    warmups = profile['warmups']
    actual = {(Path(row['image']).name, row['round'], is_measured)
              for rows, is_measured in ((warmups, False), (measured, True)) for row in rows
              if row['cap_px'] == cap and row['target_tokens'] == tokens and row['measured'] is is_measured}
    return (
        len(warmups) + len(measured) == len(expected)
        and actual == expected
        and (not energy or all(row.get('power', {}).get('valid') for row in measured))
    )


def run_campaign(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--host', choices=DEVICES, required=True)
    parser.add_argument('--out', type=Path, help='Output directory for one independent session')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--dry-run', action='store_true', help='Print the plan without starting workers (default)')
    mode.add_argument('--execute', action='store_true', help='Start or resume the session')
    parser.add_argument('--models', nargs='+', choices=[model[0] for model in E6_MODELS])
    parser.add_argument('--devices', nargs='+', choices=DEVICES['jetson'])
    parser.add_argument('--caps', nargs='+', type=int, choices=CAPS)
    parser.add_argument('--output-lengths', nargs='+', type=int, choices=TOKENS)
    parser.add_argument('--repeats', type=int, default=5, help='Measured requests per image (default: 5)')
    parser.add_argument('--energy', action='store_true', help='Enable the E5 10ms power protocol')
    args = parser.parse_args(argv)
    if args.repeats < 1:
        parser.error('--repeats must be positive')
    if args.execute and args.out is None:
        parser.error('--out is required with --execute')
    if args.host == 'rpi5' and 'cuda' in (args.devices or ()):
        parser.error('Raspberry Pi 5 supports CPU only')

    images = [ROOT / 'pics/coco' / name for name in IMAGES]
    for image in images:
        if not image.is_file():
            parser.error(f'Missing image: {image}')
    models = [model for model in E6_MODELS if not args.models or model[0] in args.models]
    devices = [device for device in DEVICES[args.host] if not args.devices or device in args.devices]
    caps = [cap for cap in CAPS if not args.caps or cap in args.caps]
    lengths = [tokens for tokens in TOKENS if not args.output_lengths or tokens in args.output_lengths]
    jobs = list(product(devices, models, product(caps, lengths)))
    requests_per_process = len(images) * args.repeats
    sources = [SCRIPT, Path(e234.__file__).resolve(), SCRIPT.with_name('workload.py'),
               ROOT / 'pipeline_profile.py', ROOT / 'weight_quantization.py', ROOT / 'diagnostic_capture.py']
    plan = {
        'schema': SCHEMA, 'host': args.host, 'rounds': args.repeats,
        'images': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in images},
        'task': 'caption', 'prompt': CAPTION_PROMPT, 'dtype': 'float32', 'stage_profiling': 'on',
        'devices': devices, 'caps_px': caps, 'generated_tokens': lengths,
        'models': [{'name': n, 'checkpoint': m, 'revision': r, 'quantization': q} for n, m, r, q in models],
        'configurations': [{'device': device, 'model': model[0], 'cap_px': cap, 'target_tokens': tokens}
                           for device, model, (cap, tokens) in jobs],
        'model_processes': len(jobs),
        'formal_requests': len(jobs) * requests_per_process,
        'requests_per_process': requests_per_process,
        'warmup_requests': len(jobs) * len(images), 'warmups_per_process': len(images),
        'cooldown_seconds': e234.COOLDOWN_SECONDS, 'threads': 6 if args.host == 'jetson' else 4,
        'scheduling': 'One fresh process and model load per configuration. Warm up each image once and rotate and reverse image order across measured rounds.',
        'cache_policy': 'No KV cache reuse across requests. OS cache and swap are left unchanged.',
        'power_monitoring': 'on' if args.energy else 'off',
        'limits': dict(e234.LIMITS),
    }
    worker = SCRIPT
    worker_options = []
    stop_process = None
    if args.energy:
        from final_exe import e5

        protocol = e5.PROTOCOLS['10ms']
        worker = Path(e5.__file__).resolve()
        stop_process = e5.stop_group
        sources.extend([worker, ROOT / 'power_monitor.py'])
        plan.update(power_protocol='10ms', power_interval_ms=protocol.interval_ms, loaded_idle_seconds=30,
                    power_boundary={'jetson': 'Jetson INA3221 VDD_IN module input',
                                    'rpi5': 'Sum of monitored uncalibrated Pi PMIC output rails'}[args.host])
        worker_options = ['--protocol', plan['power_protocol'], '--power-source', args.host,
                          '--power-interval-ms', str(plan['power_interval_ms']),
                          '--power-idle-seconds', str(plan['loaded_idle_seconds'])]
        plan['limits']['idle_baseline_timeout_s'] = 600
    plan['code_sha256'] = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    print(json.dumps(plan, indent=2), flush=True)
    if not args.execute:
        return
    if not sys.platform.startswith('linux'):
        parser.error('--execute requires the Linux Jetson or Raspberry Pi host')

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    with (out / '.session.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error(f'E6 session is already running: {out}')
        plan_path = out / 'plan.json'
        if plan_path.exists():
            if json.loads(plan_path.read_text()) != plan:
                parser.error('Existing E6 session plan or code differs; use a new --out directory')
        else:
            save_json(plan_path, plan)

        expected = {(image.name, round_id, round_id > 0) for image in images
                    for round_id in range(args.repeats + 1)}
        complete = e234.run_jobs(
            out, plan, jobs, images,
            worker_command=[sys.executable, '-u', str(worker), '--worker', *worker_options],
            is_complete=partial(completed_attempt, expected=expected, energy=args.energy),
            stop_process=stop_process,
            cooldown_before_first=any(out.glob('*/*/cap_*_tokens_*/attempt_*')),
        )
        save_json(out / 'queue_status.json', {
            'ended_utc': utc_now(), 'complete_processes': complete,
            'planned_processes': len(jobs), 'all_complete': complete == len(jobs),
        })
    print(f'E6 queue finished: {complete}/{len(jobs)} configurations complete.', flush=True)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == '--worker':
        return e234.run_worker(argv[1:], schema=SCHEMA)
    return run_campaign(argv)


if __name__ == '__main__':
    main()
