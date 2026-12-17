"""Independent v2 source, reproduction and runtime-invariant audit."""
import argparse,hashlib,json,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tracecrop.universal_guidance import guidance
p=argparse.ArgumentParser()
for k in ['predictions','reference','questions','plan','output']:p.add_argument('--'+k,required=True)
p.add_argument('--expected-samples',type=int,required=True)
a=p.parse_args();read=lambda f:json.loads(Path(f).read_text());rows=lambda f:[json.loads(s) for s in Path(f).read_text().splitlines()]
sha=lambda f:hashlib.sha256(Path(f).read_bytes()).hexdigest()
source=Path(a.predictions).parent;reference=Path(a.reference).parent
manifest=read(source/'manifest.json');plan=read(a.plan);root=Path(a.plan).resolve().parents[2]
rs=rows(a.predictions);old={r['sample_id']:(i,r) for i,r in enumerate(rows(a.reference))}
assert len(rs)==a.expected_samples==len({r['sample_id'] for r in rs})
assert [r['sample_id'] for r in rs]==[r['sample_id'] for r in rows(a.questions)]
assert manifest['questions_sha256']==sha(a.questions)
assert manifest['runner_sha256']==plan['files']['scripts/research_universal_v2.py']
for f,d in manifest['module_sha256'].items():assert plan['files'][f]==d
for f,d in plan['files'].items():assert sha(root/f)==d
assert sha(root/'configs/universal_guidance_v2.json')==plan['config_sha256']
assert manifest['config']==read(root/'configs/universal_guidance_v2.json')
proof=read(source/'isolation.json');proofs=proof.get('shard_reports',[proof])
for proof in proofs:
    assert proof['landlock_abi']>=3
    assert {x['file'] for x in proof['ground_truth_read_probes']}=={'ground_truth.jsonl','val.json'}
    assert all(x['result']=='PermissionError' for x in proof['ground_truth_read_probes'])
for shard in manifest.get('shards',[]):
    path=Path(shard['source']);other=read(path/'manifest.json')
    assert sha(path/'predictions.jsonl')==shard['predictions_sha256']
    for k in ['config','runner_sha256','module_sha256','generation_config','generation_overrides','model_provenance']:assert manifest[k]==other[k]
methods={'original','mass_only','ABC_v1_single','ABC_multilayer_nomass','ABC_mass_multilayer'}
total_changes=0;max_error=0.;upstream=set();mass_observations=0
for i,r in enumerate(rs):
    j,prev=old[r['sample_id']];assert r['status']=='ok'
    assert r['image_sha256']==prev['image_sha256'] and r['bbox']==prev['bbox']
    for new,prior in [('original','original'),('ABC_v1_single','ABC')]:
        assert r['predictions'][new]['answer']==prev['predictions'][prior]['answer']
        assert r['predictions'][new]['generated_token_ids']==prev['predictions'][prior]['generated_token_ids']
    assert read(source/str(i)/'input.json')==read(reference/str(j)/'input.json')
    assert np.array_equal(np.load(source/str(i)/'attention.npy'),np.load(reference/str(j)/'attention.npy'))
    assert r['global_pixels_exactly_unchanged']
    assert set(r['predictions'])==methods
    assert {x['final_visual_tokens'] for x in r['predictions'].values()}=={prev['predictions']['original']['final_visual_tokens']}
    with np.load(source/str(i)/'probe.npz',allow_pickle=False) as probe:
        options={k:manifest['config'][k] for k in ['suppression','text_mix','restart','neighbors','temperature','spatial_scale','bias_clip']}
        expected=guidance(probe['base'],probe['generic'],probe['text'],probe['features'],probe['positions'],**options)['visual_bias']
        np.testing.assert_allclose(expected,np.load(source/str(i)/'ABC_bias.npy'),rtol=0,atol=1e-10)
    for name,diagnostic in r['diagnostics'].items():
        for layer,d in diagnostic['layers'].items():
            upstream.add(d['upstream_forward_sha256']);max_error=max(max_error,d['max_total_mass_error'])
            assert d['max_total_mass_error']<.01 and d['unmodified_rows_exact'] and d['final_unmodified_rows_exact']
            active=name!='original' and (name!='ABC_v1_single' or int(layer)==22)
            if not active:assert d['intervention_calls']==0 and d['modified_entries']==d['mass_modified_entries']==0
            else:
                assert d['intervention_calls']>0
                total_changes+=d['modified_entries']+d['mass_modified_entries']
            if name in ['mass_only','ABC_mass_multilayer']:
                assert d['nonvisual_common_scale_exact'] and d['mass_observations']>0
                assert d['mass_increase_sum']>0 and d['mass_modified_entries']>0
                mass_observations+=d['mass_observations']
            else:
                assert d['nonvisual_exact'] and d['mass_observations']==d['mass_modified_entries']==0
assert len(upstream)==1 and total_changes>0
report={'status':'passed','samples':len(rs),'frozen_sources_and_configuration':True,'original_and_v1_single_answers_and_tokens_exact':True,
    'original_inputs_boxes_maps_grids_budget_exact':True,'all_ABC_bias_vectors_reconstructed':True,
    'normal_global_pixels_runtime_asserted_equal':True,'label_denial_processes_checked':len(proofs),
    'actual_modified_attention_entries':total_changes,'mass_increase_observations':mass_observations,
    'largest_total_mass_roundoff':max_error,'BF16_mass_tolerance':.01,
    'mass_policies_nonvisual_semantics':'Final nonvisual probabilities share a common scale; NOT unchanged probabilities.',
    'causal_zero_checks':'Assertions inside frozen controller; original forbidden zeros preserved',
    'predictions_sha256':sha(a.predictions),'reference_sha256':sha(a.reference),
    'scope':'Engineering/source/runtime audit only, no accuracy or causal guarantee'}
Path(a.output).write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
