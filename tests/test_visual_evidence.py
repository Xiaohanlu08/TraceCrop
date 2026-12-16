import unittest
import numpy as np
from PIL import Image
from tracecrop.visual_evidence import null_crop,query_proposal,choose_outputs


class VisualEvidenceTest(unittest.TestCase):
    def test_shuffle_preserves_pixels_dimensions_and_original(self):
        pixels=np.random.default_rng(4).integers(0,256,(19,23,3),dtype=np.uint8)
        original=Image.fromarray(pixels)
        transformed=np.asarray(null_crop(original,"shuffle",3))
        self.assertEqual(sorted(map(tuple,pixels.reshape(-1,3))),sorted(map(tuple,transformed.reshape(-1,3))))
        self.assertTrue(np.array_equal(np.asarray(original),pixels))
        self.assertFalse(np.array_equal(transformed,pixels))
        self.assertTrue(np.array_equal(transformed,np.asarray(null_crop(original,"shuffle",3))))

    def test_blur_preserves_size_and_mode(self):
        image=Image.new("RGB",(41,37),"white")
        result=null_crop(image,"blur",9)
        self.assertEqual(result.size,image.size)
        self.assertEqual(result.mode,"RGB")

    def test_query_signal_selects_active_layer(self):
        q=np.ones((2,2,2,2))
        null=q.copy()
        q[1,:,0,0]=10
        _,info=query_proposal(q,null,[17,22])
        self.assertEqual(info["layer"],22)
        self.assertFalse(info["no_positive_signal"])

    def test_absent_query_signal_is_flagged(self):
        maps=np.ones((2,2,2,2))
        _,info=query_proposal(maps,maps,[17,22])
        self.assertTrue(info["no_positive_signal"])

    def test_requires_both_nulls_and_positive_real_preference(self):
        ll=np.full((3,3,3),-3.)
        ll[1,0,1]=-1
        selected,_=choose_outputs(["old","new","old"],ll,[1,1,1])
        self.assertEqual(selected["robust_evidence"],1)
        ll[1,2,1]=-1
        selected,_=choose_outputs(["old","new","old"],ll,[1,1,1])
        self.assertEqual(selected["robust_evidence"],0)
        self.assertEqual(selected["single_null_margin"],1)
        ll[1,0,1]=-4
        ll[1,1,1]=ll[1,2,1]=-8
        selected,_=choose_outputs(["old","new","old"],ll,[1,1,1])
        self.assertEqual(selected["robust_evidence"],0)

    def test_common_confidence_shift_cancels_from_margins(self):
        ll=np.random.default_rng(5).normal(size=(3,3,3))-4
        shifted=ll+np.arange(9).reshape(3,3,1)
        a,info_a=choose_outputs(["a","b","c"],ll,[1,2,3])
        b,info_b=choose_outputs(["a","b","c"],shifted,[1,2,3])
        self.assertEqual(a["robust_evidence"],b["robust_evidence"])
        np.testing.assert_allclose(info_a["robust_margin"],info_b["robust_margin"],atol=1e-12)

    def test_equal_answers_keep_original_under_robust_gate(self):
        ll=np.random.default_rng(7).normal(size=(3,3,3))
        selected,_=choose_outputs(["RED"," red ","Red"],ll,[1,2,3])
        self.assertEqual(selected["robust_evidence"],0)

    def test_corroboration_is_a_separate_constraint(self):
        ll=np.full((3,3,3),-3.)
        ll[1,0,1]=-1
        a,_=choose_outputs(["old","new","old"],ll,[1,1,1])
        self.assertEqual(a["robust_evidence"],1)
        self.assertEqual(a["corroborated_evidence"],0)
        b,_=choose_outputs(["old","new","new"],ll,[1,1,1])
        self.assertEqual(b["corroborated_evidence"],1)
        self.assertEqual(b["consensus_only"],1)
