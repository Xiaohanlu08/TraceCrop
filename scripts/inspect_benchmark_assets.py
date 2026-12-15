import collections
import json
from pathlib import Path
import pyarrow.parquet as pq

root=Path(__file__).resolve().parents[1]/"data/multibench_v1/cache"
for name,file in [("docvqa","validation-00000-of-00006.parquet"),("chartqa","test-00000-of-00001.parquet"),("hrbench4k","hr_bench_4k.parquet")]:
    path=root/name/file
    if not path.is_file():
        continue
    parquet=pq.ParquetFile(path)
    fields=parquet.schema_arrow.names
    row=parquet.read_row_group(0).slice(0,1).to_pylist()[0]
    result={"dataset":name,"rows":parquet.metadata.num_rows,"fields":{k:type(v).__name__ for k,v in row.items()},
        "image_field_type":str(parquet.schema_arrow.field("image").type)}
    if name in ["chartqa","hrbench4k"]:
        for key in ["type","category","cycle_category"]:
            if key in fields:
                result[key+"_counts"]=dict(collections.Counter(parquet.read(columns=[key])[key].to_pylist()))
    print(json.dumps(result),flush=True)
rows=[json.loads(line) for line in (root/"vstar/test_questions.jsonl").read_text().splitlines()]
print(json.dumps({"dataset":"vstar","question_text_example_without_label":rows[0]["text"],"categories":dict(collections.Counter(r["category"] for r in rows))}))
