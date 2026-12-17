"""Frozen ViCrop inputs, three-stage actual decoder intervention; no labels."""
import argparse,hashlib,json,sys,time
from pathlib import Path
import numpy as np
import torch
import transformers
from PIL import Image
from transformers import AutoProcessor,Qwen2_5_VLForConditionalGeneration

root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root))
from tracecrop.universal_guidance import guidance
from tracecrop.decoder_guidance import DecoderGuidance
p=argparse.ArgumentParser()
for key in ['questions','model','upstream','output','config']:p.add_argument('--'+key,required=True)
p.add_argument('--precreated-isolated-output',action='store_true');args=p.parse_args()
cfg=json.loads(Path(args.config).read_text());layer=cfg.get('layer',22)
assert cfg.get('global_cap',256)==256
out=Path(args.output)
if args.precreated_isolated_output:assert sorted(x.name for x in out.iterdir())==['isolation.json']
else:out.mkdir(parents=True,exist_ok=False)
sys.path.insert(0,args.upstream)
from utils import prepare_qwen2_5_input,bbox_from_att_image_adaptive
processor=AutoProcessor.from_pretrained(args.model,max_pixels=256*784,use_fast=False,local_files_only=True)
processor.image_processor.size['longest_edge']=256*784
model=Qwen2_5_VLForConditionalGeneration.from_pretrained(args.model,torch_dtype=torch.bfloat16,attn_implementation='eager',local_files_only=True).to('cuda').eval()
assert layer<model.config.num_hidden_layers
stats={'calls':0,'visual_tokens':0,'dense_attention_pairs':0}
def account(module,pos,kw):
    stats['calls']+=1
    ids=kw.get('input_ids')
    if ids is not None:
        if kw.get('pixel_values') is not None:stats['visual_tokens']+=int((ids==model.config.image_token_id).sum())
        stats['dense_attention_pairs']+=int(ids.shape[1]*kw['attention_mask'].shape[-1])
model.register_forward_pre_hook(account,with_kwargs=True)
def prepare(images,prompt):
    content=[*({'type':'image','image':im} for im in images),{'type':'text','text':prompt}]
    return prepare_qwen2_5_input([{'role':'user','content':content}],processor).to(model.device,torch.bfloat16)
def vis(inputs):return torch.nonzero(inputs.input_ids[0]==model.config.image_token_id).flatten()
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
manifest={'config':cfg,'runner_sha256':sha(__file__),'questions_sha256':sha(args.questions),'transformers_version':transformers.__version__,
 'module_sha256':{s:sha(root/s) for s in ['tracecrop/universal_guidance.py','tracecrop/decoder_guidance.py']},
 'model_provenance':json.loads((root/'verified_model.json').read_text()),'generation_config':model.generation_config.to_dict(),
 'generation_overrides':{'do_sample':False,'max_new_tokens':20},'layer':layer,
 'scope':'Previously unblinded development; frozen original ViCrop pixels/crop; actual eager decoder attention intervention; extra probes charged'}
(out/'manifest.json').write_text(json.dumps(manifest,indent=2))
methods=cfg.get('methods',['original','A','B','C','AB','AC','BC','ABC'])
with torch.inference_mode(),(out/'predictions.jsonl').open('x') as stream:
 for i,row in enumerate(json.loads(line) for line in Path(args.questions).read_text().splitlines()):
    assert set(row)=={'sample_id','image_path','question'}
    trace=out/str(i);trace.mkdir();started=time.perf_counter();before=dict(stats)
    image=Image.open(row['image_path']).convert('RGB');q=row['question']+' Answer the question using a single word or phrase.'
    generic='Write a general description of the image. Answer the question using a single word or phrase.'
    native=prepare([image],q);indices=vis(native);means=[]
    for prompt in [q,generic]:
        inp=prepare([image],prompt);assert torch.equal(inp.pixel_values,native.pixel_values)
        output=model(**inp,output_attentions=True,use_cache=False)
        means.append(output.attentions[22][0,:,-1,indices].mean(0).float().cpu().numpy());del output
    shape=tuple((native.image_grid_thw[0,1:]//2).tolist());attention=(means[0]/means[1]).reshape(shape)
    box=tuple(map(int,bbox_from_att_image_adaptive(attention,image.size,224)))
    images=[image,image.crop(box)];inputs=prepare(images,q);indices=vis(inputs);idx=indices.tolist()
    assert torch.equal(inputs.pixel_values[:native.pixel_values.shape[0]],native.pixel_values)
    np.save(trace/'attention.npy',attention)
    text_start=int(torch.nonzero(inputs.input_ids[0]==model.config.vision_end_token_id)[-1])+1
    target=processor.tokenizer.encode(row['question'],add_special_tokens=False);ids=inputs.input_ids[0].tolist()
    starts=[j for j in range(text_start,len(ids)-len(target)+1) if ids[j:j+len(target)]==target]
    assert starts,'Question token sequence not aligned'
    qrows=list(range(starts[0],starts[0]+len(target)))
    probes=[];features=None
    for prompt in [q,generic,' Answer the question using a single word or phrase.']:
        inp=prepare(images,prompt)
        assert torch.equal(inp.pixel_values,inputs.pixel_values) and torch.equal(inp.image_grid_thw,inputs.image_grid_thw)
        output=model(**inp,output_attentions=True,output_hidden_states=prompt==q,use_cache=False)
        a=output.attentions[layer][0]
        probes.append(a[:,qrows,:][:,:,indices].mean(0).float().cpu().numpy() if prompt==q else a[:,-1,indices].mean(0).float().cpu().numpy())
        if prompt==q:features=output.hidden_states[layer][0,indices].float().cpu().numpy();base=a[:,-1,indices].mean(0).float().cpu().numpy()
        del output
    xy=[]
    for grid,bbox in zip(inputs.image_grid_thw.tolist(),[(0,0,*image.size),box]):
        _,hh,ww=grid;hh//=2;ww//=2
        xy.extend([[(bbox[0]+(x+.5)*(bbox[2]-bbox[0])/ww)/image.width,(bbox[1]+(y+.5)*(bbox[3]-bbox[1])/hh)/image.height] for y in range(hh) for x in range(ww)])
    np.savez_compressed(trace/'probe.npz',base=base,generic=np.stack(probes[1:]),text=probes[0],features=features,positions=xy)
    controller=DecoderGuidance(model.model.layers[layer].self_attn,idx,text_start)
    if cfg.get('audit_zero_bias',False):
        controller.set_bias(None);reference_logits=model(**inputs,use_cache=False).logits.detach().clone()
        reference_ids=model.generate(**inputs,do_sample=False,max_new_tokens=20)
        controller.set_bias(np.zeros(len(idx)));zero_logits=model(**inputs,use_cache=False).logits
        assert torch.equal(reference_logits,zero_logits),'Zero bias changed logits'
        assert torch.equal(reference_ids,model.generate(**inputs,do_sample=False,max_new_tokens=20)),'Zero bias changed generation'
        del reference_logits,zero_logits,reference_ids
        (trace/'zero_bias_audit.json').write_text(json.dumps({'logits_exact':True,'generated_tokens_exact':True,'upstream_forward_sha256':controller.upstream_forward_sha256}))
    predictions={};diagnostics={}
    for name in methods:
        if name=='original':controller.set_bias(None)
        else:
            options={k:cfg[k] for k in ['suppression','text_mix','restart','neighbors','temperature','spatial_scale','bias_clip'] if k in cfg}
            result=guidance(base,np.stack(probes[1:]),probes[0],features,xy,suppress='A' in name,text='B' in name,graph='C' in name,**options)
            controller.set_bias(result['visual_bias']);np.save(trace/(name+'_bias.npy'),result['visual_bias'])
        old_calls=controller.calls
        generated=model.generate(**inputs,do_sample=False,max_new_tokens=20)[:,inputs.input_ids.shape[1]:]
        predictions[name]={'status':'ok','answer':processor.batch_decode(generated,skip_special_tokens=True)[0],
          'generated_token_ids':generated[0].tolist(),'final_visual_tokens':len(idx),'bbox':box}
        diagnostics[name]={'intervention_calls':controller.calls-old_calls,'max_visual_mass_roundoff':controller.max_mass_error,
          **{k:getattr(controller,k) for k in ['max_total_mass_error','modified_entries','masked_zero_entries_checked','nonvisual_exact','unmodified_rows_exact','upstream_forward_sha256']}}
        if name!='original' and controller.bias is not None:assert controller.calls>old_calls
    controller.close()
    data={**row,'status':'ok','image_sha256':sha(row['image_path']),'predictions':predictions,'diagnostics':diagnostics,
       'bbox':box,'global_pixels_exactly_unchanged':True,'image_grid_thw':inputs.image_grid_thw.tolist(),'costs':{k:stats[k]-before[k] for k in stats},'seconds':time.perf_counter()-started}
    (trace/'input.json').write_text(json.dumps({'input_ids':inputs.input_ids.tolist(),'image_grid_thw':inputs.image_grid_thw.tolist()}))
    stream.write(json.dumps(data)+'\n');stream.flush();print(json.dumps({'sample':i,'answers':{k:v['answer'] for k,v in predictions.items()}}),flush=True)
