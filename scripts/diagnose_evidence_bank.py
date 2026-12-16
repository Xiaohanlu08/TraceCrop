"""Posthoc CPU diagnostics of an already-unblinded bank, never inference."""
import hashlib
import json
from pathlib import Path
import statistics

root=Path(__file__).resolve().parents[1]
source=root/'reports/native_evidence_confirmation/replay'
read=lambda p:json.loads(p.read_text())
rows=[json.loads(s) for s in (source/'predictions.jsonl').read_text().splitlines()]
scores=read(source/'scores.json')['per_sample_scores']
methods=['vicrop','query_crop','paired_crop','confidence_select','shared_mean','plausible_adaptive']
names=['vicrop','query_crop','paired_crop']
def value(row,name): return scores[row['sample_id']][name]
def summary(group):
    return {'samples':len(group),'accuracy_percent':{m:100*statistics.mean(value(r,m) for r in group) for m in methods},
        'posthoc_candidate_oracle_percent':100*statistics.mean(max(value(r,m) for m in names) for r in group)}
same=[r for r in rows if r['scoring_skipped_identical_answers']]
different=[r for r in rows if not r['scoring_skipped_identical_answers']]
pair=[r for r in rows if r['pair_enabled']]
assert len(rows)==1001 and len(same)==776 and len(different)==225 and len(pair)==530
files={}
for name in ['predictions.jsonl','scores.json']:
    data=(source/name).read_bytes()
    files[name]={'sha256':hashlib.sha256(data).hexdigest(),
        'LF_normalized_sha256':hashlib.sha256(data.replace(b'\r\n',b'\n')).hexdigest()}
all_zero=sum(all(value(r,m)==0 for m in names) for r in rows)
report={'scope':'Posthoc diagnosis of previously unblinded 1001 questions; labels enter only through stored evaluation scores. No new confirmation, tuning or inference.',
    'source_files':files,'groups':{'all':summary(rows),'identical_answers':summary(same),'different_answers':summary(different),'pair_enabled':summary(pair)},
    'all_three_candidates_zero_samples':all_zero,
    'fixed_bank_max_remaining_over_confidence_pp':summary(rows)['posthoc_candidate_oracle_percent']-summary(rows)['accuracy_percent']['confidence_select'],
    'pair_diagnostics':{'better_than_both_single_views':sum(value(r,'paired_crop')>max(value(r,'vicrop'),value(r,'query_crop')) for r in pair),
        'worse_than_both_single_views':sum(value(r,'paired_crop')<min(value(r,'vicrop'),value(r,'query_crop')) for r in pair),
        'mean_original_local_tokens':statistics.mean(r['predictions']['vicrop']['final_visual_tokens']-r['predictions']['vicrop']['global_visual_tokens'] for r in pair),
        'mean_pair_local_tokens_combined':statistics.mean(r['predictions']['paired_crop']['final_visual_tokens']-r['predictions']['vicrop']['global_visual_tokens'] for r in pair)},
    'interpretation_limits':['Oracle is not deployable or a promised improvement.',
        'Candidate agreement and all-zero scores do not identify localization versus recognition or reasoning failure.',
        'Pair outcome comparisons are descriptive and do not identify causal synergy or the reason for degradation.']}
assert all_zero==171
out=root/'reports/EVIDENCE_BANK_DIAGNOSIS.json'
out.write_text(json.dumps(report,indent=2))
print(json.dumps({'samples':len(rows),'identical':len(same),'different':len(different),'all_three_zero':all_zero,
    'oracle_remaining_pp':report['fixed_bank_max_remaining_over_confidence_pp'],'pair_diagnostics':report['pair_diagnostics']}))
