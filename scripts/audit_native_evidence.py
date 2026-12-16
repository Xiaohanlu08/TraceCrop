"""Post-inference reconstruction; never imported by a prediction process."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from PIL import Image

root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
from tracecrop.visual_evidence import choose_outputs
from tracecrop.evidence_critic import critic_outputs
read=lambda p:json.loads(Path(p).read_text())
rows=lambda p:[json.loads(s) for s in Path(p).read_text().splitlines()]
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()

def audit(name,bank,replay,questions,target):
    a,b=rows(bank/'predictions.jsonl'),rows(replay/'predictions.jsonl')
    qs=rows(questions); manifest=read(bank/'manifest.json'); cfg=manifest['config']
    assert [r['sample_id'] for r in a]==[r['sample_id'] for r in b]==[q['sample_id'] for q in qs]
    rm=read(replay/'manifest.json')
    assert rm['source_bank_sha256']==sha(bank/'predictions.jsonl')
    assert rm['source_v7_manifest']==manifest
    assert rm['critic_module_sha256']==sha(root/'tracecrop/evidence_critic.py')
    for path,digest in manifest['module_sha256'].items():
        assert sha(root/path)==digest
    nulls=0
    for i,(q,row,new) in enumerate(zip(qs,a,b)):
        assert row['status']=='ok' and row['global_pixels_exactly_unchanged']
        assert sha(q['image_path'])==row['image_sha256']
        with Image.open(q['image_path']) as im: w,h=im.size
        boxes=[row['reference_bbox'],row['alternative_bbox']]
        assert all(0<=x0<x1<=w and 0<=y0<y1<=h for x0,y0,x1,y1 in boxes)
        assert [boxes[0][2]-boxes[0][0],boxes[0][3]-boxes[0][1]]==[boxes[1][2]-boxes[1][0],boxes[1][3]-boxes[1][1]]
        counts=[]; grids=[]; trace=bank/str(i)
        p0=row['predictions']['vicrop']; budget=p0['global_visual_tokens']+p0['crop_token_upper_bound']
        for view in range(4):
            inp=read(trace/('view'+str(view)+'_input.json')); grid=np.asarray(inp['image_grid_thw'])
            assert grid[0].tolist()==row['native_grid'][0]
            n=inp['input_ids'][0].count(manifest['image_token_id'])
            assert n==int(np.prod(grid,axis=1).sum()//4) and n<=budget
            counts.append(n); grids.append(grid)
            for condition in ['blur','shuffle']:
                for j in range(len(grid)-1):
                    f=trace/f'view{view}_{condition}_{j}.png'
                    if not f.exists(): continue
                    with Image.open(f) as x,Image.open(trace/f'view{view}_real_{j}.png') as y:
                        assert x.size==y.size
                        if condition=='shuffle':
                            xx,yy=np.asarray(x),np.asarray(y)
                            for c in range(3):
                                assert np.array_equal(np.bincount(xx[:,:,c].ravel(),minlength=256),np.bincount(yy[:,:,c].ravel(),minlength=256))
                    nulls+=1
        assert np.array_equal(grids[2],grids[3]) and counts[2]==counts[3]
        ll=np.zeros((3,3,3)) if row['score_bank'] is None else np.asarray(row['score_bank'])
        sel,_=choose_outputs(row['generated_answers'],ll,row['selection_diagnostic']['first_token_entropy'],cfg['numerical_tolerance'])
        sel['random_select']=int(hashlib.sha256(row['sample_id'].encode()).hexdigest()[:8],16)%3
        sel['duplicate_pair']=3
        answers=row['generated_answers']+[row['duplicate_pair_answer']]
        for method,p in row['predictions'].items():
            assert p['selected_view']==sel[method] and p['answer']==answers[sel[method]]
            assert p['final_visual_tokens']==counts[sel[method]]
            assert new['predictions'][method]==p
        chosen,_=critic_outputs(row['generated_answers'],ll,row['pair_enabled'],boxes[0]==boxes[1],1e-6)
        for method,j in chosen.items():
            assert new['predictions'][method]['selected_view']==j
            assert new['predictions'][method]['answer']==answers[j]
        assert set(new['predictions'])==set(row['predictions'])|set(chosen)
    proofs=read(bank/'isolation.json')
    proofs=proofs.get('shard_reports',[proofs])+[read(replay/'isolation.json')]
    for proof in proofs:
        assert proof['landlock_abi']>=3
        assert all(p['result']=='PermissionError' for p in proof['ground_truth_read_probes'])
    target.mkdir(parents=True,exist_ok=True)
    report={'status':'passed','samples':len(a),'null_files_checked':nulls,'all_21_decisions_reconstructed':True,
        'native_global_grid_and_runtime_pixel_assertions':True,'reader_tokens_within_original':True,
        'all_original_13_outputs_unchanged_by_replay':True,'label_denial_processes_checked':len(proofs)}
    (target/'audit.json').write_text(json.dumps(report,indent=2))
    print(json.dumps({'cohort':name,**report}),flush=True)

for name,questions in [('dev81','data/research_split/dev/questions.jsonl'),('dev501','data/fresh_validation500/questions.jsonl')]:
    bank=root/'outputs'/('evidence_v7_'+name); replay=root/'outputs'/('evidence_v8_'+name)
    target=root/'reports/evidence_critic_v8'/name
    audit(name,bank,replay,root/questions,target)
    import shutil
    for f in ['predictions.jsonl','manifest.json','isolation.json','scores.json']:
        shutil.copyfile(replay/f,target/f)
    index=[{'path':p.relative_to(replay).as_posix(),'bytes':p.stat().st_size,'sha256':sha(p)} for p in sorted(replay.rglob('*')) if p.is_file()]
    (target/'artifact_index.json').write_text(json.dumps(index,indent=2))
data=root/'data/native_evidence_confirmation1000'
plan=read(data/'plan.json')
assert plan['prior_id_overlap']==plan['prior_sha256_overlap']==0
for p,d in plan['frozen_files'].items(): assert sha(root/p)==d
assert sha(data/'questions.jsonl')==plan['questions_sha256']
audit('confirmation',root/'outputs/native_confirm_bank',root/'outputs/native_confirm_replay',data/'questions.jsonl',root/'reports/native_evidence_confirmation')
