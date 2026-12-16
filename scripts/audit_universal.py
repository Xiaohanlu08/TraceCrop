"""Independent post-run input, original-answer and intervention audit."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np

p=argparse.ArgumentParser()
p.add_argument('--predictions',required=True)
p.add_argument('--reference',required=True,help='Original V7 bank predictions for the same IDs')
p.add_argument('--output',required=True)
a=p.parse_args()
read=lambda f:json.loads(Path(f).read_text())
rows=lambda f:[json.loads(s) for s in Path(f).read_text().splitlines()]
source=Path(a.predictions).parent;reference=Path(a.reference).parent
old={r['sample_id']:(i,r) for i,r in enumerate(rows(a.reference))}
manifest=read(source/'manifest.json');rs=rows(a.predictions)
changes=0;largest=0.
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
    counts={r['final_visual_tokens'] for r in row['predictions'].values()}
    assert counts=={previous['predictions']['vicrop']['final_visual_tokens']}
    for name,d in row['diagnostics'].items():
        assert d['nonvisual_exact'] and d['unmodified_rows_exact']
        assert d['max_visual_mass_roundoff']<.01 and d['max_total_mass_error']<.01
        largest=max(largest,d['max_total_mass_error'])
        if name=='original': assert d['intervention_calls']==0 and d['modified_entries']==0
        else: changes+=d['modified_entries']
assert changes>0,'No actual attention entries changed in any variant'
report={'status':'passed','samples':len(rs),'original_answers_boxes_attention_exact_parity':True,
    'original_input_ids_grids_budget_exact_parity':True,'normal_global_pixels_runtime_asserted_equal':True,
    'nonvisual_and_unmodified_rows_exact':True,'actual_modified_attention_entries':changes,
    'largest_total_attention_mass_roundoff':largest,'BF16_mass_tolerance':.01,
    'predictions_sha256':hashlib.sha256(Path(a.predictions).read_bytes()).hexdigest(),
    'reference_sha256':hashlib.sha256(Path(a.reference).read_bytes()).hexdigest(),
    'scope':'Engineering invariants and original reproduction only; no accuracy or causal guarantee'}
Path(a.output).write_text(json.dumps(report,indent=2));print(json.dumps(report))
