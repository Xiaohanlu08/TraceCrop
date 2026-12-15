"""Read public source metadata only; do not print benchmark answer values."""
import json
import requests

repos=["lmms-lab-encoder/DocVQA","lmms-lab-encoder/ChartQA","craigwu/vstar_bench","DreamMr/HR-Bench"]
for repo in repos:
    response=requests.get("https://huggingface.co/api/datasets/"+repo,timeout=40)
    response.raise_for_status()
    data=response.json()
    files=[p["rfilename"] for p in data["siblings"]]
    relevant=[p for p in files if ("validation" in p and p.startswith("DocVQA/")) or ("test" in p and p.endswith("parquet")) or p in ["test_questions.jsonl","hr_bench_4k.parquet","hr_bench_8k.parquet"]]
    result={"repo":repo,"revision":data["sha"],"files":relevant}
    if repo=="craigwu/vstar_bench":
        text=requests.get(f'https://huggingface.co/datasets/{repo}/resolve/{data["sha"]}/test_questions.jsonl',timeout=40)
        text.raise_for_status()
        rows=[json.loads(line) for line in text.text.splitlines()]
        result.update({"questions":len(rows),"field_types":{k:type(v).__name__ for k,v in rows[0].items()}})
    print(json.dumps(result),flush=True)
