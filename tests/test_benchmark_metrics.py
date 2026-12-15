from pathlib import Path
import unittest
from tracecrop.benchmarks import parse_choice,score_answer,references

REFERENCE=Path(__file__).resolve().parents[1]/"external/benchmark_metrics"

class BenchmarkMetrics(unittest.TestCase):
    def test_choice_is_unambiguous_and_label_independent(self):
        for text in ["A","(b)","Answer: C","The answer is D."]:
            self.assertIn(parse_choice(text),"ABCD")
        for text in ["A or B","Probably A, but B is possible","orange","AB",""]:
            self.assertIsNone(parse_choice(text))

    @unittest.skipUnless(REFERENCE.exists(),"Fetch pinned public reference code first")
    def test_numeric_percentage_tolerance_and_zero_reference_behavior(self):
        label={"metric":"chartqa_relaxed","answers":["100"]}
        self.assertEqual(score_answer("105",label,REFERENCE)[0],1)
        self.assertEqual(score_answer("106",label,REFERENCE)[0],0)
        self.assertEqual(score_answer("50%",{"metric":"chartqa_relaxed","answers":["0.5"]},REFERENCE)[0],1)
        # Preserve the upstream zero-target exact-string behavior explicitly.
        self.assertEqual(score_answer("0.0",{"metric":"chartqa_relaxed","answers":["0"]},REFERENCE)[0],0)

    @unittest.skipUnless(REFERENCE.exists(),"Fetch pinned public reference code first")
    def test_anls_case_whitespace_and_threshold_boundary(self):
        label={"metric":"anls_lmms","answers":["A  B"]}
        self.assertEqual(score_answer("a b",label,REFERENCE)[0],1)
        self.assertEqual(score_answer("ac",{"metric":"anls_lmms","answers":["ab"]},REFERENCE)[0],.5)
        self.assertEqual(score_answer("zzz",{"metric":"anls_lmms","answers":["abc"]},REFERENCE)[0],0)

    def test_metric_source_tampering_rejected(self):
        import tempfile
        with tempfile.TemporaryDirectory() as folder:
            Path(folder,"lmms_metrics.py").write_text("def anls(): return 1")
            with self.assertRaises(ValueError):
                references(folder)
