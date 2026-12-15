"""Pinned reference metrics and deterministic MC parsing for cross-domain tests."""
import ast
from functools import lru_cache
import hashlib
from pathlib import Path
import re

PINS={"lmms_metrics.py":"27860c909f3466fd8a6c05defd5703014a46497f",
      "chartqa_utils.py":"50da6f5a1f882257f9689d288e7f3734a05f0b50"}

@lru_cache(None)
def references(directory):
    namespace={}
    for filename,names in [("lmms_metrics.py",{"levenshtein_distance","anls"}),("chartqa_utils.py",{"relaxed_correctness"})]:
        content=(Path(directory)/filename).read_bytes()
        actual=hashlib.sha1(b"blob "+str(len(content)).encode()+b"\0"+content).hexdigest()
        if actual!=PINS[filename]:
            raise ValueError("Reference source hash mismatch: "+filename)
        tree=ast.parse(content.decode())
        functions=[node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name in names]
        if {node.name for node in functions}!=names:
            raise ValueError("Missing reference metric")
        for node in functions:
            node.decorator_list=[]
        exec(compile(ast.Module(body=functions,type_ignores=[]),filename,"exec"),namespace)
    return namespace

def parse_choice(answer,choices=("A","B","C","D")):
    text=answer.strip()
    match=re.fullmatch(r"(?:(?:the\s+)?answer\s*(?:is\s*)?[:：]?\s*)?[\(\[]?([A-Da-d])[\)\]]?[.!]?",text,re.IGNORECASE)
    value=match.group(1).upper() if match else None
    return value if value in choices else None

def score_answer(answer,label,reference_directory):
    metric=label["metric"]
    if metric=="choice_letter":
        parsed=parse_choice(answer,label["choices"])
        return float(parsed==label["answer"]),parsed is None
    ref=references(str(reference_directory))
    if metric=="anls_lmms":
        return float(ref["anls"](label["answers"],[answer])["anls"]),False
    if metric=="chartqa_relaxed":
        return float(any(ref["relaxed_correctness"](answer,target) for target in label["answers"])),False
    raise ValueError(metric)
