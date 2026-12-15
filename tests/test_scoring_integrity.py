import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


class ScoringIntegrity(unittest.TestCase):
    def invoke(self, ids):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            labels=[{"sample_id":"a","labels":["42"]},{"sample_id":"b","labels":["yes"]}]
            predictions=[{"sample_id":sid,"status":"ok","direct":"42","vicrop":"42","random_crop":"42"} for sid in ids]
            for name,rows in [("labels",labels),("predictions",predictions)]:
                (root/name).write_text("".join(json.dumps(r)+"\n" for r in rows))
            result=subprocess.run([sys.executable,str(Path(__file__).resolve().parents[1]/"scripts/evaluate_smoke.py"),
                "--predictions",str(root/"predictions"),"--labels",str(root/"labels"),"--output",str(root/"score")],capture_output=True)
            return result, json.loads((root/"score").read_text()) if (root/"score").exists() else None

    def test_complete_predictions(self):
        result,score=self.invoke(["a","b"])
        self.assertEqual(result.returncode,0,result.stderr)
        self.assertEqual(score["correct"]["direct"],1)

    def test_duplicate_rejected(self):
        result,_=self.invoke(["a","a","b"])
        self.assertNotEqual(result.returncode,0)
        self.assertIn(b"Duplicate predictions",result.stderr)

    def test_missing_rejected(self):
        result,_=self.invoke(["a"])
        self.assertNotEqual(result.returncode,0)
        self.assertIn(b"Missing/extra predictions",result.stderr)


if __name__=="__main__":
    unittest.main()
