"""Exact-cover assembly of independently generated inference fragments."""


def assemble_rows(questions, sources, image_hashes=None):
    expected={}
    for question in questions:
        if set(question)!={"sample_id","image_path","question"}:
            raise ValueError("Questions must contain only inference inputs")
        sid=question["sample_id"]
        if sid in expected:
            raise ValueError("Duplicate question ID: "+sid)
        expected[sid]=question
    found={}
    locations={}
    for source,rows in sources:
        for index,row in enumerate(rows):
            sid=row["sample_id"]
            if sid not in expected or sid in found:
                raise ValueError("Unexpected or repeated prediction ID: "+sid)
            if row["status"]!="ok" or row["question"]!=expected[sid]["question"]:
                raise ValueError("Failed prediction or changed question: "+sid)
            if image_hashes is not None and row["image_sha256"]!=image_hashes[sid]:
                raise ValueError("Image content mismatch: "+sid)
            found[sid]=row
            locations[sid]=(source,index)
    if set(found)!=set(expected):
        raise ValueError("Missing prediction IDs")
    return [found[q["sample_id"]] for q in questions],locations
