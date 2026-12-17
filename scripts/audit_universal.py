"""Independent post-run input, original-answer and intervention audit."""
import argparse,hashlib,json,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from tracecrop.universal_guidance import guidance

p=argparse.ArgumentParser()
p.add_argument('--predictions',required=True)
p.add_argument('--reference',required=True,help='Original V7 bank predictions for the same IDs')
p.add_argument('--output',required=True)
p.add_argument('--plan')
p.add_argument('--questions')
p.add_argument('--expected-samples',type=int)
a=p.parse_args()
read=lambda f:json.loads(Path(f).read_text())
rows=lambda f:[json.loads(s) for s in Path(f).read_text().splitlines()]
source=Path(a.predictions).parent;reference=Path(a.reference).parent
old={r['sample_id']:(i,r) for i,r in enumerate(rows(a.reference))}
manifest=read(source/'manifest.json');rs=rows(a.predictions)
sha=lambda path:hashlib.sha256(Path(path).read_bytes()).hexdigest()
if a.expected_samples is not None: assert len(rs)==a.expected_samples
assert len(rs)==len({r['sample_id'] for r in rs})
if a.questions:
    assert [r['sample_id'] for r in rs]==[r['sample_id'] for r in rows(a.questions)]
    assert manifest['questions_sha256']==sha(a.questions)
if a.plan:
    plan=read(a.plan);root=Path(a.plan).resolve().parents[2]
    assert manifest['runner_sha256']==plan['files']['scripts/research_universal.py']
    for name,digest in manifest['module_sha256'].items(): assert plan['files'][name]==digest
    for name,digest in plan['files'].items(): assert sha(root/name)==digest
    assert sha(root/'configs/universal_guidance_prototype.json')==plan['config_sha256']
    assert manifest['config']==read(root/'configs/universal_guidance_prototype.json')
proof=read(source/'isolation.json');proofs=proof.get('shard_reports',[proof])
for proof in proofs:
    assert proof['landlock_abi']>=3
    denied=proof['ground_truth_read_probes']
    assert {x['file'] for x in denied}=={'ground_truth.jsonl','val.json'}
    assert all(x['result']=='PermissionError' for x in denied)
for shard in manifest.get('shards',[]):
    path=Path(shard['source']);other=read(path/'manifest.json')
    assert sha(path/'predictions.jsonl')==shard['predictions_sha256']
    for key in ['config','runner_sha256','module_sha256','generation_config','generation_overrides','model_provenance']:
        assert manifest[key]==other[key]
changes=0;largest=0.
upstream=set()
for i,row in enumerate(rs):
    j,previous=old[row['sample_id']]
    assert row['status']=='ok'
    assert row['image_sha256']==previous['image_sha256']
    assert row['predictions']['original']['answer']==previous['predictions']['vicrop']['answer']
    assert list(row['bbox'])==previous['reference_bbox']
    assert np.array_equal(np.load(source/str(i)/'attention.npy'),np.load(reference/str(j)/'attention.npy'))
    inp=read(source/str(i)/'input.json');prev=read(reference/str(j)/'view0_input.json')
    assert inp==prev, 'Original final reader input IDs/grids changed'
    assert row['global_pixels_exactly_unchanged']
    with np.load(source/str(i)/'probe.npz',allow_pickle=False) as probe:
        options={k:manifest['config'][k] for k in ['suppression','text_mix','restart','neighbors','temperature','spatial_scale','bias_clip'] if k in manifest['config']}
        for name in ['A','B','C','AB','AC','BC','ABC']:
            expected=guidance(probe['base'],probe['generic'],probe['text'],probe['features'],probe['positions'],
                suppress='A' in name,text='B' in name,graph='C' in name,**options)['visual_bias']
            np.testing.assert_allclose(expected,np.load(source/str(i)/(name+'_bias.npy')),rtol=0,atol=1e-10)
    counts={r['final_visual_tokens'] for r in row['predictions'].values()}
    assert set(row['predictions'])=={'original','A','B','C','AB','AC','BC','ABC'}
    assert counts=={previous['predictions']['vicrop']['final_visual_tokens']}
    for name,d in row['diagnostics'].items():
        upstream.add(d['upstream_forward_sha256'])
        assert d['nonvisual_exact'] and d['unmodified_rows_exact']
        assert d['max_visual_mass_roundoff']<.01 and d['max_total_mass_error']<.01
        largest=max(largest,d['max_total_mass_error'])
        if name=='original': assert d['intervention_calls']==0 and d['modified_entries']==0
        else: changes+=d['modified_entries']
assert changes>0,'No actual attention entries changed in any variant'
assert len(upstream)==1
report={'status':'passed','samples':len(rs),'original_answers_boxes_attention_exact_parity':True,
    'original_input_ids_grids_budget_exact_parity':True,'normal_global_pixels_runtime_asserted_equal':True,
    'nonvisual_and_unmodified_rows_exact':True,'actual_modified_attention_entries':changes,
    'largest_total_attention_mass_roundoff':largest,'BF16_mass_tolerance':.01,
    'source_freeze_checked':bool(a.plan),'label_denial_processes_checked':len(proofs),'upstream_forward_sha256':next(iter(upstream)),
    'all_seven_bias_vectors_reconstructed_from_frozen_probe_inputs':True,
    'predictions_sha256':hashlib.sha256(Path(a.predictions).read_bytes()).hexdigest(),
    'reference_sha256':hashlib.sha256(Path(a.reference).read_bytes()).hexdigest(),
    'scope':'Engineering invariants and original reproduction only; no accuracy or causal guarantee'}
Path(a.output).write_text(json.dumps(report,indent=2));print(json.dumps(report))
