"""Development-only paired and cost diagnostics; no new inference or selection."""
import json
from pathlib import Path
import statistics
import subprocess
import sys
import numpy as np

source=Path(sys.argv[1])
root=Path(__file__).resolve().parents[1]
rows=[json.loads(line) for line in (source/"predictions.jsonl").read_text().splitlines()]
names=list(rows[0]["predictions"])
report={"phase":"development only; no independent confirmation claimed","samples":len(rows),"methods":{}}
for name in names:
    pred=[r["predictions"][name] for r in rows]
    method={key:statistics.mean(p[key] for p in pred) for key in ["standalone_prefill_visual_tokens","standalone_forward_calls","standalone_dense_attention_pairs","standalone_accounted_seconds","standalone_peak_allocated_bytes"]}
    if "layer_weights" in pred[0]:
        weights=np.asarray([p["layer_weights"] for p in pred])
        method.update({"layers":pred[0]["layer_ids"],"mean_weights":weights.mean(axis=0).tolist(),
            "std_weights":weights.std(axis=0).tolist(),"mean_effective_layers":float(np.exp(-(weights*np.log(np.maximum(weights,1e-300))).sum(axis=1)).mean())})
    report["methods"][name]=method
contrasts=[("consensus7","uniform7"),("gated_consensus7","consensus7"),("gated_consensus7","gated_uniform7"),
    ("gated_consensus7","gated22"),("gated_consensus7","support_only"),("consensus7","vicrop"),
    ("gated_consensus7","vicrop"),("consensus7","budget_direct"),("gated_consensus7","budget_direct")]
report["paired_contrasts"]={}
for a,b in contrasts:
    destination=source/(a+"_minus_"+b+".json")
    subprocess.run([sys.executable,str(root/"scripts/analyze_paired_scores.py"),"--scores",str(source/"scores.json"),
        "--predictions",str(source/"predictions.jsonl"),"--a",a,"--b",b,"--output",str(destination)],check=True,stdout=subprocess.DEVNULL)
    report["paired_contrasts"][a+" minus "+b]=json.loads(destination.read_text())
(source/"diagnostics.json").write_text(json.dumps(report,indent=2))
print(json.dumps({"samples":len(rows),"status":"development_diagnostics_completed"}))
