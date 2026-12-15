import unittest
import numpy as np
from tracecrop.attention import fuse_maps,match_box_geometry,normalize_map,normalized_entropy


class AttentionTests(unittest.TestCase):
    def test_zero_map_is_finite_uniform(self):
        result=normalize_map(np.zeros((3,5)))
        self.assertTrue(np.isfinite(result).all())
        self.assertAlmostEqual(float(result.sum()),1)
        self.assertTrue(np.allclose(result,1/15))

    def test_nan_rejected(self):
        with self.assertRaises(ValueError):
            normalize_map([[np.nan]])

    def test_fusion_invariant_to_layer_scale(self):
        a=np.array([[1.,3.],[2.,1.]])
        b=np.array([[4.,1.],[1.,1.]])
        for mode in ["mean","median","entropy_select"]:
            self.assertTrue(np.allclose(fuse_maps([a,b],mode),fuse_maps([a*1e9,b*1e-8],mode)))

    def test_geometry_preserves_size_near_boundaries(self):
        box=match_box_geometry((3900,0,4000,15),(0,0,224,20),(4000,20))
        self.assertEqual(box[2]-box[0],224)
        self.assertEqual(box[3]-box[1],20)
        self.assertTrue(0<=box[0]<box[2]<=4000)
        self.assertTrue(0<=box[1]<box[3]<=20)

    def test_unknown_fusion_rejected(self):
        with self.assertRaises(ValueError):
            fuse_maps([np.ones((2,2))],"oracle")

    def test_entropy_limits(self):
        self.assertAlmostEqual(normalized_entropy(np.ones((3,5))),1)
        self.assertEqual(normalized_entropy(np.array([[0.,0.],[0.,1.]])),0)
