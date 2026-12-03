"""Prepare a pinned fixed-length comparison. Default/dry-run never loads ML libraries.

Only --execute (or the internal --worker used by it) performs device work.
Analysis reads saved records only. Resume preserves completed requests and attempts.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from datetime import datetime, timezone

PROFILING_ROOT = Path(__file__).resolve().parent
ROOT = PROFILING_ROOT.parent
sys.path.insert(0, str(PROFILING_ROOT))
IMAGE_MANIFEST = PROFILING_ROOT / 'docs/configs/fixed_length_phase4_images.json'
MODELS = ('qwen_2b', 'smol_500m')
LENGTHS = (16, 64, 128, 256)


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def prepare(mode):
    cohort = json.loads(IMAGE_MANIFEST.read_text())
    image_ids = tuple(i['image_id'] for i in cohort['images'])
    if len(image_ids) != 10 or len(set(image_ids)) != 10:
        raise ValueError('The fixed Phase4 manifest must contain ten unique images')
    for source in cohort['sources']:
        if sha(source['path']) != source['sha256']:
            raise ValueError('Phase4 source changed')
        historical=json.loads(Path(source['path']).read_text())
        if tuple(Path(i['image']).stem for i in historical['images']) != image_ids:
            raise ValueError('Manifest order differs from Phase4 common cohort')
    for image in cohort['images']:
        if sha(image['path']) != image['sha256']:
            raise ValueError('Manifest image changed')
    models = {}
    for name in MODELS:
        source = ROOT / f'profiling/results/19_visual_input_scale_20261102/{name}_records.json'
        m = json.loads(source.read_text())['metadata']
        models[name] = {'model_id': m['model_id'], 'revision': m['resolved_revision'],
                        'processor_class': m['processor_class'], 'image_processor_class': m['image_processor_class'],
                        'processor_config': m['actual_processor'], 'chat_template': m['processor_identity']['chat_template'],
                        'prompt': m['project_overrides']['prompt'], 'source': str(source), 'source_sha256': sha(source)}
    lengths = (8,) if mode == 'smoke' else LENGTHS
    images = ('000000000802',) if mode == 'smoke' else image_ids
    base = [(image, n) for j, n in enumerate(lengths) for image in images[j % len(images):] + images[:j % len(images)]]
    processes = []
    rounds = (1,) if mode == 'smoke' else (1, 2)
    for round_id in rounds:
        for model in (MODELS if round_id == 1 else MODELS[::-1]):
            order = base if round_id == 1 else base[::-1]
            requests = [{'request_id': f'r{round_id}_{model}_{image}_n{n}', 'image_id': image,
                         'target_tokens': n, 'round': round_id, 'model': model} for image, n in order]
            processes.append({'process_order': len(processes)+1, 'model': model, 'round': round_id,
                              'warmups': [{'image_id': images[0], 'target_tokens': n} for n in lengths],
                              'requests': requests})
    return {'schema': 'fixed-length-phase4-ten-images-v2',
            'image_manifest':str(IMAGE_MANIFEST), 'image_manifest_sha256':sha(IMAGE_MANIFEST),
            'mode': mode, 'models': models, 'processes': processes, 'lengths': lengths,
            'images': {i: next({'path': entry['path'], 'sha256': entry['sha256']}
                              for entry in cohort['images'] if entry['image_id']==i) for i in images},
            'settings': {'device': 'mps', 'dtype': 'float16', 'backend': 'eager', 'batch_size': 1, 'external_cap': 384},
            'warmup_rule': 'Every new process: one full request on the same first image for EACH target length, ascending; all warmups saved. Recovery repeats these warmups and is flagged as a new process context.',
            'wait_seconds_between_processes': 30, 'formal_requests': sum(len(p['requests']) for p in processes),
            'slow_request_flag_ratio': 2.0, 'slow_request_action': 'Save and continue; never stop solely for elapsed time.',
            'source_hashes': {str(path.relative_to(PROFILING_ROOT)): sha(path) for path in
                              (Path(__file__).resolve(), PROFILING_ROOT/'mac_ex/minimal_smol_baseline.py',
                               PROFILING_ROOT/'diagnostic_capture.py', PROFILING_ROOT/'pipeline_profile.py')},
            'scope': 'Fixed generation steps; no language quality evaluation. No internal visual budget changes.'}


def overrides(n):
    return dict(min_new_tokens=n, max_new_tokens=n, do_sample=False, num_beams=1, num_return_sequences=1,
                use_cache=True, forced_eos_token_id=None, forced_bos_token_id=None, min_length=0,
                max_time=None, stop_strings=None, is_assistant=False, return_dict_in_generate=False,
                output_scores=False, output_logits=False, output_attentions=False, output_hidden_states=False)


def worker(output, index, recovery=False):
    # Heavy imports and any device access are restricted to this explicit worker path.
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    import torch
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration, SmolVLMForConditionalGeneration
    from diagnostic_capture import model_metadata, snapshot, system_metadata, utc_now
    from mac_ex.minimal_smol_baseline import run_request, require_no_hooks
    from pipeline_profile import versions
    plan = json.loads((output/'plan.json').read_text())
    process = plan['processes'][index]
    spec = plan['models'][process['model']]
    attempt = output/'attempts'/f'p{index+1}_{time.time_ns()}'
    attempt.mkdir(parents=True)
    meta = {'attempt': str(attempt), 'pid': os.getpid(), 'process': process, 'model': spec,
            'settings': plan['settings'], 'software': versions(), 'system': system_metadata(),
            'started_utc': now(), 'recovery_invocation': recovery}
    save(attempt/'metadata.json', meta)
    try:
        if not torch.backends.mps.is_available():
            raise RuntimeError('MPS unavailable')
        if meta['software']['transformers'] != '5.2.0':
            raise RuntimeError('This experiment requires the inspected Transformers 5.2.0')
        meta['before_load'] = snapshot(torch, 'mps', 'before_load')
        meta['load_start_utc'] = now()
        started = time.perf_counter()
        processor = AutoProcessor.from_pretrained(spec['model_id'], revision=spec['revision'], local_files_only=True)
        cls = Qwen3VLForConditionalGeneration if process['model'] == 'qwen_2b' else SmolVLMForConditionalGeneration
        model = cls.from_pretrained(spec['model_id'], revision=spec['revision'], local_files_only=True,
                                    dtype=torch.float16, device_map={'': 'mps'}, attn_implementation='eager').eval()
        torch.mps.synchronize()
        meta['load_seconds'] = time.perf_counter()-started
        meta['loaded_utc'] = now()
        identity = type(processor).__module__+'.'+type(processor).__name__
        if identity != spec['processor_class'] or processor.chat_template != spec['chat_template'] or processor.to_dict() != spec['processor_config']:
            raise RuntimeError('Pinned processor or template does not match inspected configuration')
        meta['hooks'] = require_no_hooks(model)
        meta['runtime'] = model_metadata(model, processor)
        meta['runtime'].pop('resolved_generation_config', None)
        meta['runtime'].pop('generate_overrides', None)
        meta['effective_generation_by_length'] = {str(n): model._prepare_generation_config(None, **overrides(n))[0].to_dict() for n in plan['lengths']}
        meta['before_requests'] = snapshot(torch, 'mps', 'before_warmups_and_formal_requests')
        save(attempt/'metadata.json', meta)
        sequence = 0
        def visual_check(inputs):
            if 'image_grid_thw' in inputs:
                grid=inputs['image_grid_thw'].detach().cpu().tolist()
                return {'image_grid_thw':grid, 'effective_image_views':len(grid),
                        'method':'Observed grid; no spatial padding slots in this single-image processor output.'}
            pixels=inputs['pixel_values'][0]
            retained=(pixels!=0).any(dim=(-1,-2,-3))
            retained[0] |= ~retained.any()
            return {'effective_image_views':int(retained.sum().item()),
                    'pixel_mask_valid_counts':inputs['pixel_attention_mask'].sum((-1,-2)).detach().cpu().tolist(),
                    'method':'Exact installed Smol all-zero view filter on actual FP16 inputs, after request timing.'}
        def request(item, warmup):
            nonlocal sequence
            meta['active_request']={**item, 'warmup':warmup}
            image = plan['images'][item['image_id']]
            if sha(image['path']) != image['sha256']:
                raise RuntimeError('Image file changed')
            sequence += 1
            p = {'image': image['path'], 'workload': {'prompt': spec['prompt']},
                 'generation_overrides': overrides(item['target_tokens']), 'reference_inputs': {}, 'reference_output_ids': []}
            result = run_request(model, processor, p, 0 if warmup else sequence, torch.mps.synchronize, visual_check)
            # Natural-EOS OFF outputs are not the reference for forced-step requests.
            result.pop('same_inputs_as_reference_off', None)
            result.pop('same_output_ids_as_reference_off', None)
            result.update(item, warmup=warmup, execution_order=sequence, pid=os.getpid(), attempt=str(attempt),
                          model=spec, settings=plan['settings'], software=meta['software'],
                          image_sha256=image['sha256'], length_pass=result['output_tokens']==item['target_tokens'])
            result['boundary_state_file']=str(attempt/'metadata.json')
            previous=[json.loads(f.read_text()) for f in (output/'requests').glob('*.json')]
            previous=[r for r in previous if r['model']['model_id']==spec['model_id'] and r['image_id']==item['image_id'] and r['target_tokens']==item['target_tokens']]
            result['same_condition_previous_time_ratio']=result['total_s']/previous[-1]['total_s'] if previous and not warmup else None
            ratio=result['same_condition_previous_time_ratio']
            result['slow_request_flag']=ratio is not None and ratio >= plan['slow_request_flag_ratio']
            result['slow_request_action']='Saved and continued; not an exception' if result['slow_request_flag'] else None
            # Small IDs/masks and shapes only: no retained pixel tensors or periodic probes.
            if warmup:
                save(attempt/f'warmup_n{item["target_tokens"]}.json', result)
            else:
                save(output/'requests'/f'{item["request_id"]}.json', result)
            if not result['length_pass']:
                raise RuntimeError('Length validation failed; saved request, stopping without changing settings')
        for item in process['warmups']:
            request(item, True)
        for item in process['requests']:
            if not (output/'requests'/f'{item["request_id"]}.json').exists():
                request(item, False)
        meta['complete'] = True
    except BaseException as error:
        meta.update(complete=False, error_type=type(error).__name__, error=str(error))
        save(attempt/'error.json', {'time_utc':now(), 'pid':os.getpid(),
                                  'request':meta.get('active_request'),
                                  'error_type':type(error).__name__, 'error':str(error)})
        raise
    finally:
        meta['ended_utc'] = now()
        if torch.backends.mps.is_available():
            meta['after_requests'] = snapshot(torch, 'mps', 'after_attempt')
        save(attempt/'metadata.json', meta)


def analyze(output):
    # Imports below are rendering-only; neither transformers nor torch is imported.
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from analysis.analyze_model_comparison import render_table
    plan = json.loads((output/'plan.json').read_text())
    entries = [json.loads(p.read_text()) for p in sorted((output/'requests').glob('*.json'))]
    groups, checks, rows = {}, [], []
    for model in MODELS:
        for image in plan['images']:
            for n in plan['lengths']:
                groups[(model,image,n)]=[]
    for r in entries:
        name = next(k for k,v in plan['models'].items() if v['model_id']==r['model']['model_id'])
        groups.setdefault((name,r['image_id'],r['target_tokens']),[]).append(r)
    for key, values in groups.items():
        values.sort(key=lambda v:v['round'])
        times = [r['total_s'] for r in values]
        ids_equal = all(r['generated_token_ids']==values[0]['generated_token_ids'] for r in values) if len(values)==2 else None
        inputs_equal = all(r['inputs']==values[0]['inputs'] and r.get('visual_input_check')==values[0].get('visual_input_check') for r in values) if len(values)==2 else None
        # Actual processor pixels were not read back; metadata equality has this explicit limit.
        repeat_ratio = max(times)/min(times) if len(times)==2 else None
        review = repeat_ratio>1.1 if repeat_ratio is not None else None
        lengths_valid=bool(values) and all(r['length_pass'] and r['output_tokens']==r['target_tokens']==len(r['generated_token_ids']) for r in values)
        valid = len(times)==2 and lengths_valid and ids_equal and inputs_equal and not review
        check = dict(model=key[0],image=key[1],target=key[2],times=times,range_s=max(times)-min(times) if times else None,
                     repeat_max_min_ratio=repeat_ratio, missing_repeats=max(0,2-len(values)),
                     length_checks_pass=lengths_valid, observed_repeats=len(times),
                     repeat_over_10_percent=review,ids_equal=ids_equal,input_metadata_equal=inputs_equal,eligible=valid)
        checks.append(check)
        rows.append([*key, len(values), str([r['output_tokens'] for r in values]), str(times),
                     'N/A' if not times else f'{check["range_s"]:.3f}', ids_equal, inputs_equal,
                     'Not enough repeats' if review is None else review])
    for image in plan['images']:
        fig,ax=plt.subplots(figsize=(8,5))
        for model in MODELS:
            for round_id in (1,2):
                values=sorted([r for r in entries if r['image_id']==image and r['model']['model_id']==plan['models'][model]['model_id'] and r['round']==round_id],key=lambda r:r['output_tokens'])
                if values: ax.plot([r['output_tokens'] for r in values],[r['total_s'] for r in values],'o-' if round_id==1 else 's--',label=f'{model} / repeat {round_id}')
        ax.set(xlabel='Actual added tokens (including special tokens)',ylabel='Complete request latency (s)',title=f'Image {image} | All recorded repeats')
        if ax.lines: ax.legend()
        ax.grid(alpha=.2);fig.tight_layout();fig.savefig(output/f'latency_{image}.png',dpi=180);plt.close(fig)
    decisions=[]
    lookup={(c['model'],c['image'],c['target']):c for c in checks}
    for image in plan['images']:
        winners=[]
        for n in plan['lengths']:
            a,b=(lookup.get((m,image,n)) for m in MODELS)
            winner=None
            if a and b and a['eligible'] and b['eligible']:
                spread=max(a['range_s'],b['range_s'])
                if min(b['times'])-max(a['times'])>spread:winner=MODELS[0]
                elif min(a['times'])-max(b['times'])>spread:winner=MODELS[1]
            winners.append((n,winner))
        crossings=[(a[0],b[0]) for a,b in zip(winners,winners[1:]) if a[1] and b[1] and a[1]!=b[1]]
        complete=all(w for _,w in winners)
        message=('Candidate crossing intervals: '+str(crossings)) if crossings else ('No crossover observed in the 16-256 token range.' if complete and plan['mode']=='formal' else 'Undetermined: incomplete data, overlapping repeat ranges, failed checks or instability. Smoke tests do not establish crossover.')
        decisions.append({'image':image,'rankings':winners,'assessment':message})
    save(output/'analysis.json',{'requests_found':len(entries),'expected':plan['formal_requests'],'checks':checks,'decisions':decisions,
         'limitations':'10% is an initial screen, not a statistical standard. Range separation is descriptive with two repeats. Input checks do not hash complete pixel tensors. Ten fixed images do not establish generalization. Recovery changes warm-up/system history; inspect attempt metadata.'})
    render_table(output/'repeats.png','Fixed Length | Individual Repeats and Checks',[
        'Times list all repeats, not just averages. >10% = max/min > 1.10, a preliminary review rule only.',
        'All requests retained. Input equality covers shapes, token IDs and masks, not complete pixel contents.'],
        ['Model','Image','Target','Repeats','Actual tokens','Times s','Range s','Same IDs','Same inputs','Review'],rows,
        footer='EdgeMMEval | Fixed generation steps | No stage hooks or request memory sampler')
    render_table(output/'crossings.png','Fixed Length | Candidate Ranking Changes',[
        'Only length-valid, matching and repeatable pairs with separated observed ranges receive a ranking.',
        'The between-range gap must exceed the larger within-condition range; otherwise ranking is uncertain.',
        'A candidate interval is not a fitted crossover point or proof of generalization.'],['Image','Assessment'],[[d['image'],d['assessment']] for d in decisions],footer='EdgeMMEval | Descriptive comparison; two repeats per condition')
    warmups=[json.loads(f.read_text()) for f in sorted((output/'attempts').glob('*/warmup_n*.json'))]
    render_table(output/'warmups.png','Fixed Length | All Warm-up Observations',[
        'Every new process repeats all planned warmups, including recovery processes. None are formal measurements.'],
        ['Attempt','Image','Target','Actual','Time s','Length pass'],
        [[Path(r['attempt']).name,r['image_id'],r['target_tokens'],r['output_tokens'],f"{r['total_s']:.3f}",r['length_pass']] for r in warmups],
        footer='EdgeMMEval | Warm-up history retained')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--mode',choices=('formal','smoke'),default='formal')
    actions=parser.add_mutually_exclusive_group()
    actions.add_argument('--execute',action='store_true')
    actions.add_argument('--dry-run',action='store_true')
    actions.add_argument('--analyze',action='store_true')
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--worker',type=int,help=argparse.SUPPRESS)
    args=parser.parse_args(); output=args.output_dir.resolve()
    if args.worker is not None:
        if not args.execute:parser.error('Worker requires --execute')
        worker(output,args.worker,args.resume);return
    if args.analyze:analyze(output);return
    plan=prepare(args.mode)
    if not args.execute:
        print(json.dumps(plan,indent=2));return
    if output.exists():
        if not args.resume:parser.error('Existing output: use --resume or a new directory')
        if json.loads((output/'plan.json').read_text())!=json.loads(json.dumps(plan)):
            parser.error('Plan or source changed; refusing to resume')
    else:
        output.mkdir(parents=True);save(output/'plan.json',plan)
    for index,process in enumerate(plan['processes']):
        if all((output/'requests'/f'{r["request_id"]}.json').exists() for r in process['requests']):continue
        logfile=output/f'process_{index+1}_{time.time_ns()}.log'
        with logfile.open('x') as log:
            command=[sys.executable,str(Path(__file__).resolve()),'--output-dir',str(output),'--execute','--worker',str(index)]
            if args.resume:command.append('--resume')
            child=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,cwd=ROOT)
            try: code=child.wait()
            except KeyboardInterrupt:
                child.send_signal(2);child.wait();raise
        if code:raise SystemExit(f'Process failed. Completed requests preserved. Inspect {logfile}; no automatic retry.')
        if index<len(plan['processes'])-1:time.sleep(plan['wait_seconds_between_processes'])
    print(f'Completed. Run --analyze separately: {output}')


if __name__=='__main__':main()
