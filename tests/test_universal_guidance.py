import unittest
import numpy as np
from tracecrop.universal_guidance import guidance,redistribute_visual_attention


class UniversalGuidanceTest(unittest.TestCase):
    def inputs(self):
        return dict(base_scores=[1,1,1],generic_attention=[[8,1,1],[9,1,1]],
            text_attention=[[1,1,8]],features=np.eye(3),positions=[[0,0],[.5,.5],[1,1]])

    def test_disabled_pipeline_is_identity(self):
        r=guidance(**self.inputs(),suppress=False,text=False,graph=False)
        np.testing.assert_array_equal(r['visual_bias'],np.zeros(3))

    def test_soft_suppression_keeps_support_and_text_moves_mass(self):
        r=guidance(**self.inputs(),graph=False)
        self.assertTrue((r['retention']>=.6).all())
        self.assertTrue((r['distribution']>0).all())
        self.assertGreater(r['distribution'][2],r['distribution'][0])
        changed=self.inputs();changed['text_attention']=[[8,1,1]]
        q=guidance(**changed,suppress=False,graph=False)
        self.assertGreater(q['distribution'][0],q['distribution'][2])

    def test_graph_probability_and_fixed_point(self):
        r=guidance(**self.inputs())
        np.testing.assert_allclose(r['transition'].sum(axis=1),1)
        self.assertAlmostEqual(r['distribution'].sum(),1)
        self.assertTrue((r['distribution']>=0).all())
        self.assertLess(r['fixed_point_error_bound_l1'],1e-8)

    def test_intervention_preserves_mass_nonvisual_and_causal_zeros(self):
        p=np.array([[.1,.2,0,.3,.4],[.5,0,0,0,.5]])
        out=redistribute_visual_attention(p,[1,2,3],[-2,1000,2])
        np.testing.assert_array_equal(out[:,[0,4]],p[:,[0,4]])
        np.testing.assert_allclose(out[:,1:4].sum(axis=1),p[:,1:4].sum(axis=1))
        np.testing.assert_array_equal(out[p==0],np.zeros(np.count_nonzero(p==0)))
        self.assertGreater(out[0,3],p[0,3])
        np.testing.assert_allclose(out.sum(axis=1),p.sum(axis=1))

    def test_invalid_alignment_and_parameters_rejected(self):
        with self.assertRaises(ValueError): guidance(**self.inputs(),restart=1)
        args=self.inputs();args['positions']=[[0,0]]
        with self.assertRaises(ValueError): guidance(**args)
        with self.assertRaises(ValueError): redistribute_visual_attention([.5,.5],[1,1],[0,0])


if __name__=='__main__': unittest.main()
