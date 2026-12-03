"""CPU/MPS FP32 five-stage comparison. Default is a standard-library-only plan.

Only --execute starts model workers. --analyze reads files without ML imports.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

PROFILING_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROFILING_ROOT))
import time

from mac_ex.fixed_length_comparison import MODELS, now, prepare as fixed_plan, sha
from pipeline_profile import fixed_generation_settings, save_json

ROOT = PROFILING_ROOT.parent
STAGES = ('image_preprocessing','vision_encoder','multimodal_projection','llm_prefill','token_generation')
LABELS = ('Preprocessing','Vision','Projection / preparation','LLM Prefill','Generation')
TITLE = 'Stage profiling ON | CPU / MPS FP32'
NOTES = {
    'total': 'Independent perf_counter interval: image open/RGB/thumbnail, processor, transfer, generate, final text decode and endpoint synchronization. Load, checks, probes and logs excluded.',
    'preprocessing': 'Direct wall interval ending after input-transfer synchronization (MPS only). Includes image I/O and processor.',
    'vision_qwen': 'Visual parent timer minus all main/deepstack merger timers. Remaining hook overhead and synchronization waits remain; not isolated GPU compute.',
    'vision_smol': 'Vision module timer; connector is outside vision module.',
    'projection': 'First root forward minus Vision minus first language-model and LM-head timers. Includes merger/connector and residual embedding preparation, Python/hook overhead and waits. Not pure projection.',
    'prefill': 'First language forward plus first LM-head forward. Computes first output-token logits; token selection belongs to Generation.',
    'generation': 'Total minus preprocessing minus first root forward. Includes subsequent forwards, token selection/loop, generate setup outside first forward, final text decode and residual waits. Not pure decode GPU time.',
    'synchronization': 'CPU: perf_counter wall time, synchronization callable is a no-op. MPS: synchronize at total/preprocessing boundaries and hook entry/exit. Stage intervals include end-sync waits and nested hook costs; pre-hook sync waits are in enclosing/residual intervals. Root, language and visual timers overlap and are never simply summed.',
    'closure': 'Residual construction enforces closure; closure is not evidence of correct causal attribution.',
}


def prepare(threads):
    original = fixed_plan('formal')
    configs = [(m,d) for m in MODELS for d in ('cpu','mps')]
    images = list(original['images'])
    processes=[]
    for round_id in (1,2):
        for model,device in (configs if round_id==1 else configs[::-1]):
            requests=[{'request_id':f'r{round_id}_{model}_{device}_{image}', 'model':model,'device':device,
                       'image_id':image,'round':round_id,'target_tokens':16}
                      for image in (images if round_id==1 else images[::-1])]
            processes.append({'model':model,'device':device,'round':round_id,'requests':requests,
                              'warmup':{'image_id':images[0],'target_tokens':16}})
    return {'schema':'cpu-mps-fp32-stage-v1','models':original['models'],'images':original['images'],
            'image_manifest':original['image_manifest'],'image_manifest_sha256':original['image_manifest_sha256'],
            'processes':processes,'formal_requests':80,'cpu_threads':threads,'interop_threads':1,
            'settings':{'dtype':'float32','backend':'eager','batch_size':1,'external_cap':384,
                        'stage_profiling':'on','request_memory_sampler':False,'generation':fixed_generation_settings(16)},
            'warmup_rule':'Each new process: one full fixed-16 request on image139 before pending formal requests. Save all warmups, including recovery warmups.',
            'wait_seconds':30,'measurement_notes':NOTES,
            'source_hashes':{str(path.relative_to(PROFILING_ROOT)):sha(path) for path in
                             (Path(__file__).resolve(), Path(__file__).with_name('fixed_length_comparison.py'),
                              PROFILING_ROOT/'pipeline_profile.py', PROFILING_ROOT/'diagnostic_capture.py')}}


def worker(output,index,recovery):
    plan=json.loads((output/'plan.json').read_text()); config=plan['processes'][index]
    device=config['device']; spec=plan['models'][config['model']]
    os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1'
    os.environ['OMP_NUM_THREADS']=str(plan['cpu_threads']);os.environ['MKL_NUM_THREADS']=str(plan['cpu_threads'])
    import torch
    from PIL import Image
    from transformers import AutoProcessor,Qwen3VLForConditionalGeneration,SmolVLMForConditionalGeneration
    from pipeline_profile import ModuleTimer,decompose_stage_timings,calculate_preprocessing_stage,audit_stage_hooks,versions
    from diagnostic_capture import input_metadata,model_metadata,system_metadata,snapshot
    torch.set_num_threads(plan['cpu_threads']);torch.set_num_interop_threads(1)
    attempt=output/'attempts'/f'p{index+1}_{time.time_ns()}';attempt.mkdir(parents=True)
    meta={'pid':os.getpid(),'config':config,'spec':spec,'settings':plan['settings'],'started_utc':now(),
          'recovery_invocation':recovery,'software':versions(),'system':system_metadata(),
          'cpu_threads_actual':torch.get_num_threads(),'interop_threads_actual':torch.get_num_interop_threads(),
          'measurement_notes':NOTES}
    save_json(attempt/'metadata.json',meta)
    model=None;handles=[]
    def sync():
        if device=='mps':torch.mps.synchronize()
    try:
        if meta['software']['transformers']!='5.2.0':raise RuntimeError('Requires inspected Transformers 5.2.0')
        if device=='mps' and not torch.backends.mps.is_available():raise RuntimeError('MPS unavailable')
        meta['before_load']=snapshot(torch,device,'before_load');meta['load_start_utc']=now()
        started=time.perf_counter()
        processor=AutoProcessor.from_pretrained(spec['model_id'],revision=spec['revision'],local_files_only=True)
        cls=Qwen3VLForConditionalGeneration if config['model']=='qwen_2b' else SmolVLMForConditionalGeneration
        model=cls.from_pretrained(spec['model_id'],revision=spec['revision'],local_files_only=True,
                                 dtype=torch.float32,device_map={'':device},attn_implementation='eager').eval()
        sync();meta['load_seconds']=time.perf_counter()-started;meta['load_end_utc']=now()
        if processor.chat_template!=spec['chat_template'] or processor.to_dict()!=spec['processor_config']:
            raise RuntimeError('Processor/template differ from pinned reference')
        meta['runtime']=model_metadata(model,processor,16)
        meta['effective_generation']=model._prepare_generation_config(None,**fixed_generation_settings(16))[0].to_dict()
        meta['runtime'].pop('resolved_generation_config',None);meta['runtime'].pop('generate_overrides',None)
        if meta['runtime']['parameter_dtypes']!=['torch.float32'] or any(not d.startswith(device) for d in meta['runtime']['parameter_devices']):
            raise RuntimeError('Actual parameter dtype/device mismatch')
        if config['model']=='qwen_2b':
            visual=model.model.visual; language=model.model.language_model
            mergers=[visual.merger,*visual.deepstack_merger_list];inside=True
        else:
            visual=model.model.vision_model;language=model.model.text_model
            mergers=[model.model.connector];inside=False
        meta['actual_attention_backends']={name:getattr(module.config,'_attn_implementation',None)
                                          for name,module in [('model',model),('vision',visual),('language',language)]}
        if any(value!='eager' for value in meta['actual_attention_backends'].values()):
            raise RuntimeError('Actual attention backend mismatch')
        timers={k:ModuleTimer(sync) for k in ('vision','projection','root','language','head')}
        for module,key in [(visual,'vision'),*[(m,'projection') for m in mergers],(model,'root'),(language,'language'),(model.lm_head,'head')]:
            handles.extend([module.register_forward_pre_hook(timers[key].before_forward),module.register_forward_hook(timers[key].after_forward)])
        meta['hook_audit']=audit_stage_hooks(model,True)
        meta['before_requests']=snapshot(torch,device,'before_warmup_and_formal_block')
        save_json(attempt/'metadata.json',meta);sequence=0
        def request(item,warmup):
            nonlocal sequence
            sequence+=1;meta['active_request']={**item,'warmup':warmup}
            source=plan['images'][item['image_id']]
            if sha(source['path'])!=source['sha256']:raise RuntimeError('Image changed')
            for timer in timers.values():timer.reset()
            sync();start_utc=now();started=time.perf_counter()
            with Image.open(source['path']) as image:picture=image.convert('RGB')
            original_size=list(picture.size);picture.thumbnail((384,384),Image.Resampling.LANCZOS)
            messages=[{'role':'user','content':[{'type':'image','image':picture},{'type':'text','text':spec['prompt']}]}]
            inputs=processor.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,
                        return_dict=True,return_tensors='pt').to(device)
            if 'pixel_values' in inputs:inputs['pixel_values']=inputs['pixel_values'].to(dtype=torch.float32)
            preprocessing=calculate_preprocessing_stage(started,sync)
            with torch.inference_mode():
                inference_enabled=torch.is_inference_mode_enabled()
                output_ids=model.generate(**inputs,**fixed_generation_settings(16))
            generated=output_ids[0,inputs['input_ids'].shape[-1]:]
            text=processor.decode(generated,skip_special_tokens=True).strip()
            sync();total=time.perf_counter()-started;end_utc=now()
            # Everything below is outside independent total timing.
            result={'request':item,'pid':os.getpid(),'attempt':str(attempt),'boundary_state_file':str(attempt/'metadata.json'),
                    'warmup':warmup,'execution_order':sequence,'start_utc':start_utc,'end_utc':end_utc,
                    'model':spec,'device':device,'dtype':'float32','backend':'eager','software':meta['software'],
                    'cpu_threads':meta['cpu_threads_actual'],'total_s':total,'text':text,
                    'generated_token_ids':generated.detach().cpu().tolist(),'actual_tokens':generated.numel(),
                    'length_pass':generated.numel()==16,'input_metadata':input_metadata(inputs),
                    'image_sha256':source['sha256'],'original_size_wh':original_size,'external_size_wh':list(picture.size),
                    'stage_profiling':'on','request_memory_sampler':False}
            result.update(inference_mode_enabled=inference_enabled,model_training=model.training,
                          actual_attention_backends=meta['actual_attention_backends'])
            target=attempt/'warmup.json' if warmup else output/'requests'/f'{item["request_id"]}.json'
            # Save raw timing and IDs even if decomposition itself raises.
            result['raw_module_timers']={k:{'calls':t.call_count,'durations_s':list(t.durations_seconds)} for k,t in timers.items()}
            save_json(target,result)
            stages,diagnostics=decompose_stage_timings(preprocessing,total,timers['vision'],timers['projection'],len(mergers),
                                         timers['root'],timers['language'],timers['head'],inside)
            result.update(stages_seconds=stages,stage_diagnostics=diagnostics,measurement_complete=True)
            previous=[json.loads(f.read_text()) for f in (output/'requests').glob('*.json') if f!=target]
            previous=[r for r in previous if r['request']['model']==config['model'] and r['device']==device and r['request']['image_id']==item['image_id']]
            ratio=total/previous[-1]['total_s'] if previous and not warmup else None
            result['previous_time_ratio']=ratio;result['slow_flag']=ratio is not None and ratio>=2
            result['slow_action']='Flag only; continue'
            save_json(target,result)
            if not result['length_pass']:raise RuntimeError('Actual generation length is not 16; record saved')
            if any(v['device'].split(':')[0]!=device or (k=='pixel_values' and v['dtype']!='torch.float32') for k,v in result['input_metadata']['tensor_metadata'].items()):
                raise RuntimeError('Actual input device/dtype mismatch; record saved')
        request(config['warmup'],True)
        for item in config['requests']:
            file=output/'requests'/f'{item["request_id"]}.json'
            if not file.exists() or not json.loads(file.read_text()).get('measurement_complete'):
                if file.exists():save_json(attempt/f'previous_incomplete_{item["request_id"]}.json',json.loads(file.read_text()))
                request(item,False)
        meta['complete']=True
    except BaseException as error:
        meta.update(complete=False,error_type=type(error).__name__,error=str(error))
        save_json(attempt/'error.json',{'time_utc':now(),'active_request':meta.get('active_request'),'type':type(error).__name__,'message':str(error)})
        raise
    finally:
        meta['ended_utc']=now()
        save_json(attempt/'metadata.json',meta)
        try:meta['after_requests']=snapshot(torch,device,'after_attempt')
        except BaseException as error:meta['after_snapshot_error']=str(error)
        finally:
            save_json(attempt/'metadata.json',meta)
            for handle in handles:handle.remove()


def analyze(output):
    import statistics as stats
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from analysis.analyze_model_comparison import render_table
    plan=json.loads((output/'plan.json').read_text())
    all_rows=[json.loads(f.read_text()) for f in sorted((output/'requests').glob('*.json'))]
    groups={(m,d,i):[] for m in MODELS for d in ('cpu','mps') for i in plan['images']}
    for r in all_rows:groups[(r['request']['model'],r['device'],r['request']['image_id'])].append(r)
    summaries={};rows=[];ratios=[];cross=[]
    for key,values in groups.items():
        values.sort(key=lambda r:r['request']['round'])
        complete=[r for r in values if r.get('measurement_complete')]
        times=[r['total_s'] for r in complete]
        repeat_ratio=max(times)/min(times) if len(times)==2 else None
        inputs_same=None;ids_same=None
        if len(complete)==2:
            inputs_same=complete[0]['input_metadata']==complete[1]['input_metadata']
            ids_same=complete[0]['generated_token_ids']==complete[1]['generated_token_ids']
        summaries[key]={'count':len(complete),'lengths_pass':all(r['length_pass'] for r in complete) if complete else None,
                        'repeat_ratio':repeat_ratio,'input_metadata_equal':inputs_same,'output_ids_equal':ids_same}
        rows.append([*key,str([round(v,6) for v in times]),len(complete),summaries[key]['lengths_pass'],inputs_same,ids_same,
                     'Missing' if repeat_ratio is None else f'{100*(repeat_ratio-1):.1f}%'])
    def normalized(inputs):
        return {k:v for k,v in inputs.items() if k!='tensor_metadata'} | {'tensor_metadata':{k:{x:y for x,y in v.items() if x!='device'} for k,v in inputs['tensor_metadata'].items()}}
    for model in MODELS:
        for image in plan['images']:
            for round_id in (1,2):
                pair=[]
                for device in ('cpu','mps'):
                    matches=[r for r in groups[(model,device,image)] if r['request']['round']==round_id and r.get('measurement_complete') and r['length_pass']]
                    pair.append(matches[0] if len(matches)==1 else None)
                cpu,mps=pair
                if cpu is None or mps is None:
                    ratios.append([model,image,round_id,*['N/A']*6]);continue
                cross.append({'model':model,'image':image,'round':round_id,
                              'output_ids_equal':cpu['generated_token_ids']==mps['generated_token_ids'],
                              'input_metadata_equal_excluding_device':normalized(cpu['input_metadata'])==normalized(mps['input_metadata'])})
                ratios.append([model,image,round_id,f"{cpu['total_s']/mps['total_s']:.3f}",
                               *[f"{cpu['stages_seconds'][s]/mps['stages_seconds'][s]:.3f}" if mps['stages_seconds'][s]>0 else 'N/A' for s in STAGES]])
    aggregations=[]
    for model in MODELS:
        for device in ('cpu','mps'):
            values=[r for r in all_rows if r['request']['model']==model and r['device']==device and r.get('measurement_complete') and r['length_pass']]
            if values:
                aggregations.append({'model':model,'device':device,'count':len(values),'total_mean_s':stats.mean(r['total_s'] for r in values),
                                     'stage_mean_s':{s:stats.mean(r['stages_seconds'][s] for r in values) for s in STAGES}})
    save_json(output/'analysis.json',{'found':len(all_rows),'expected':80,'conditions':[{'model':k[0],'device':k[1],'image':k[2],**v} for k,v in summaries.items()],
         'cross_device_checks':cross,'aggregations':aggregations,'notes':NOTES,
         'caveats':'Total latency is measured with stage profiling ON. Not unprofiled performance. Cross-device output differences are recorded, not automatically failures. Means across images are descriptive; check repeats and missing data.'})
    footer='EdgeMMEval | Total latency measured with stage profiling ON; not unprofiled performance'
    render_table(output/'repeats.png',TITLE+' | Per-image Repeats',[
        'All repeats retained. >10% max/min difference is a preliminary review flag only. Missing data is explicit.',
        'Output IDs may differ across CPU/MPS without a length-control failure. See analysis.json cross-device checks.'],
        ['Model','Device','Image','Times s','Count','Length pass','Same inputs','Same IDs','Variation'],rows,footer=footer)
    render_table(output/'cpu_mps_ratios.png',TITLE+' | CPU / MPS Time Ratios',[
        'Matched same model/image/round. Ratios >1 mean CPU took longer. These are instrumented host wall times.'],
        ['Model','Image','Round','Total',*LABELS],ratios,footer=footer)
    render_table(output/'cross_device_checks.png',TITLE+' | Cross-device Output Checks',[
        'Different CPU/MPS output IDs are recorded, not automatically a failed request.',
        'Input comparison ignores device labels but retains dtype, shapes, IDs and masks. Full pixel tensor contents were not hashed.'],
        ['Model','Image','Round','Same output IDs','Same normalized input metadata'],
        [[r['model'],r['image'],r['round'],r['output_ids_equal'],r['input_metadata_equal_excluding_device']] for r in cross],footer=footer)
    for model in MODELS:
        individual=[r for r in all_rows if r['request']['model']==model and r.get('measurement_complete')]
        individual.sort(key=lambda r:(r['request']['image_id'],r['device'],r['request']['round']))
        render_table(output/f'{model}_individual_stages.png',TITLE+' | '+model+' Individual Stages',[
            'All measured requests, including flagged slow requests. Values are seconds; residual stages are not pure module time.'],
            ['Image','Device','Round','Total s',*LABELS],
            [[r['request']['image_id'],r['device'],r['request']['round'],f"{r['total_s']:.4f}",
              *[f"{r['stages_seconds'][s]:.4f}" for s in STAGES]] for r in individual],footer=footer)
    stage_rows=[]
    for a in aggregations:
        stage_rows.append([a['model'],a['device'],a['count'],f"{a['total_mean_s']:.4f}",
                          *[f"{a['stage_mean_s'][s]:.4f} s / {100*a['stage_mean_s'][s]/a['total_mean_s']:.1f}%" for s in STAGES]])
    render_table(output/'stage_seconds_and_shares.png',TITLE+' | Seconds and Shares',[
        'Each stage cell keeps absolute seconds beside its share of total. Means across available images/repeats, not repeatability evidence.',
        'Projection/preparation and Generation are residual categories. Additive closure is enforced by construction.'],
        ['Model','Device','Count','Total mean s',*LABELS],stage_rows,footer=footer)
    fig,axes=plt.subplots(1,2,figsize=(14,6),layout='constrained')
    names=[a['model']+' / '+a['device'] for a in aggregations];x=list(range(len(names)))
    axes[0].bar(x,[a['total_mean_s'] for a in aggregations])
    bottom=[0.0]*len(names)
    for s,label in zip(STAGES,LABELS):
        values=[a['stage_mean_s'][s] for a in aggregations]
        axes[1].bar(x,values,bottom=bottom,label=label);bottom=[a+b for a,b in zip(bottom,values)]
    for ax in axes:ax.set_xticks(x,names,rotation=25,ha='right');ax.set_ylabel('Mean wall latency (s)');ax.grid(axis='y',alpha=.2)
    axes[0].set_title('Independent complete request interval');axes[1].set_title('Five-stage absolute wall times')
    axes[1].legend(fontsize=8);fig.suptitle(TITLE+' | Not unprofiled performance');fig.savefig(output/'total_and_stages.png',dpi=180);plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--cpu-threads',type=int,default=4)
    action=parser.add_mutually_exclusive_group();action.add_argument('--execute',action='store_true');action.add_argument('--analyze',action='store_true');action.add_argument('--dry-run',action='store_true')
    parser.add_argument('--resume',action='store_true');parser.add_argument('--worker',type=int,help=argparse.SUPPRESS)
    args=parser.parse_args();output=args.output_dir.resolve()
    if args.cpu_threads<1:parser.error('CPU threads must be positive')
    if args.worker is not None:
        if not args.execute:parser.error('Worker requires --execute')
        worker(output,args.worker,args.resume);return
    if args.analyze:analyze(output);return
    plan=prepare(args.cpu_threads)
    if not args.execute:print(json.dumps(plan,indent=2));return
    if output.exists():
        if not args.resume:parser.error('Use a new directory or --resume')
        if json.loads((output/'plan.json').read_text())!=plan:parser.error('Plan/source changed; refusing resume')
    else:output.mkdir(parents=True);save_json(output/'plan.json',plan)
    for index,config in enumerate(plan['processes']):
        def done(item):
            f=output/'requests'/f'{item["request_id"]}.json'
            return f.exists() and json.loads(f.read_text()).get('measurement_complete',False)
        if all(done(item) for item in config['requests']):continue
        log=output/f'process_{index+1}_{time.time_ns()}.log'
        with log.open('x') as stream:
            command=[sys.executable,str(Path(__file__).resolve()),'--output-dir',str(output),'--execute','--worker',str(index)]
            if args.resume:command.append('--resume')
            child=subprocess.Popen(command,stdout=stream,stderr=subprocess.STDOUT,cwd=ROOT)
            try:code=child.wait()
            except KeyboardInterrupt:child.send_signal(2);child.wait();raise
        if code:raise SystemExit(f'Actual exception; partial data preserved. See {log}')
        if index<len(plan['processes'])-1:time.sleep(plan['wait_seconds'])
    print(f'Completed instrumented experiment: {output}')


if __name__=='__main__':main()
