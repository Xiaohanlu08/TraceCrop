import unittest
import numpy as np
from tracecrop.evidence_critic import critic_outputs


class EvidenceCriticTest(unittest.TestCase):
    def test_common_conditional_bias_cancels_in_shared_scores(self):
        bank=np.random.default_rng(3).normal(size=(3,3,3))
        _,a=critic_outputs(["old","new","third"],bank,True,False)
        _,b=critic_outputs(["old","new","third"],bank+np.arange(9).reshape(3,3,1),True,False)
        for key in a["scores"]:
            np.testing.assert_allclose(a["scores"][key],b["scores"][key],atol=1e-10)

    def test_duplicate_views_are_not_counted_as_votes(self):
        bank=np.zeros((3,3,3))
        _,info=critic_outputs(["a","b","a"],bank,False,False)
        self.assertEqual(info["unique_view_indices"],[0,1])
        _,info=critic_outputs(["a","a","a"],bank,False,True)
        self.assertEqual(info["unique_view_indices"],[0])

    def test_joint_critic_needs_supported_counterevidence(self):
        bank=np.full((3,3,3),-5.)
        bank[1,0,1]=-1
        bank[2,0,0]=-2
        selected,info=critic_outputs(["old","new","old"],bank,True,False)
        self.assertEqual(info["confidence_winner"],1)
        self.assertEqual(selected["joint_critic"],0)
        bank[2,1,0]=-2
        selected,_=critic_outputs(["old","new","old"],bank,True,False)
        self.assertEqual(selected["joint_critic"],1)

    def test_no_joint_view_keeps_confidence_baseline(self):
        bank=np.full((3,3,3),-5.)
        bank[1,0,1]=-1
        selected,info=critic_outputs(["old","new","old"],bank,False,False)
        self.assertFalse(info["joint_veto"])
        self.assertEqual(selected["joint_critic"],1)
