import unittest
import numpy as np
from PIL import Image
from tracecrop.reliability import agreement_fusion,visual_support


class ReliabilityTests(unittest.TestCase):
    def test_identical_layers_preserve_distribution(self):
        p=np.array([[1.,2.],[0.,1.]])
        out,meta=agreement_fusion([p,p,p])
        np.testing.assert_allclose(out,p/p.sum())
        np.testing.assert_allclose(meta["weights"],[1/3]*3)

    def test_coherent_layers_downweight_isolated_opposite_peak(self):
        a=np.array([[10.,1.],[1.,1.]])
        b=np.array([[1.,1.],[1.,10.]])
        out,meta=agreement_fusion([a,a*2,a*.1,b])
        self.assertLess(meta["weights"][3],meta["weights"][0])
        self.assertEqual(np.unravel_index(out.argmax(),out.shape),(0,0))

    def test_layer_permutation_and_rescaling_invariance(self):
        maps=[np.array([[1.,3.],[2.,1.]]),np.array([[2.,4.],[1.,1.]]),np.array([[9.,1.],[1.,1.]])]
        a,_=agreement_fusion(maps)
        b,_=agreement_fusion([maps[2]*1e8,maps[0]*.001,maps[1]])
        np.testing.assert_allclose(a,b)

    def test_blank_image_is_neutral_not_an_artificial_border(self):
        support=visual_support(Image.new("RGB",(224,112),"white"),(4,8))
        np.testing.assert_array_equal(support,0)
        p=np.arange(32).reshape(4,8)
        a,_=agreement_fusion([p])
        b,_=agreement_fusion([p],support)
        np.testing.assert_allclose(a,b)

    def test_soft_prior_retains_low_support_locations(self):
        p=np.ones((2,2))
        out,_=agreement_fusion([p],np.array([[0.,0.],[0.,1.]]))
        self.assertTrue((out>0).all())
        self.assertGreater(out[1,1],out[0,0])

    def test_invalid_support_and_nan_rejected(self):
        for support in [np.ones((3,3)),np.full((2,2),np.nan),np.full((2,2),2.)]:
            with self.assertRaises(ValueError):
                agreement_fusion([np.ones((2,2))],support)
        with self.assertRaises(ValueError):
            agreement_fusion([np.full((2,2),np.nan)])
