"""Independent probability/linear-system controls for the guidance reference."""
import unittest
import numpy as np
from tracecrop.universal_guidance import guidance,redistribute_visual_attention


class GuidanceIndependentAudit(unittest.TestCase):
    def test_stationary_solution_matches_linear_system(self):
        rng=np.random.default_rng(11)
        args=dict(base_scores=rng.uniform(.1,1,7),generic_attention=rng.uniform(.1,1,(2,7)),
            text_attention=rng.uniform(.1,1,(4,7)),features=rng.normal(size=(7,5)),positions=rng.uniform(0,1,(7,2)))
        seed=guidance(**args,graph=False)['distribution']
        r=guidance(**args,restart=.7,max_steps=256,tolerance=1e-12)
        exact=np.linalg.solve(np.eye(7)-.7*r['transition'].T,.3*seed)
        error=np.abs(r['distribution']-exact).sum()
        self.assertLessEqual(error,r['fixed_point_error_bound_l1']+1e-14)
        self.assertLess(error,1e-10)

    def test_token_permutation_preserves_operator_without_knn_ties(self):
        rng=np.random.default_rng(19);n=9
        args=dict(base_scores=rng.uniform(.1,1,n),generic_attention=rng.uniform(.1,1,(2,n)),
            text_attention=rng.uniform(.1,1,(4,n)),features=rng.normal(size=(n,6)),positions=rng.uniform(0,1,(n,2)))
        r=guidance(**args,neighbors=4)
        order=rng.permutation(n)
        permuted={k:(v[:,order] if k.endswith('attention') else v[order]) for k,v in args.items()}
        q=guidance(**permuted,neighbors=4)
        np.testing.assert_allclose(q['distribution'],r['distribution'][order],atol=1e-12)

    def test_absolute_visual_keys_work_for_single_decode_query(self):
        rng=np.random.default_rng(23)
        # [batch,head,one cached-decoding query,long absolute key prefix]
        p=rng.uniform(.01,1,(2,3,1,31));p[:,:,:,11]=0
        p/=p.sum(axis=-1,keepdims=True)
        indices=np.array([7,11,13,20])
        q=redistribute_visual_attention(p,indices,[-2,2,.2,1])
        other=np.setdiff1d(np.arange(31),indices)
        np.testing.assert_array_equal(q[...,other],p[...,other])
        np.testing.assert_array_equal(q[...,11],p[...,11])
        np.testing.assert_allclose(q[...,indices].sum(axis=-1),p[...,indices].sum(axis=-1),atol=1e-14)

    def test_bias_constant_has_no_effect_and_zero_visual_rows_stay_zero(self):
        p=np.array([[.2,0,.3,.5],[.2,0,0,.8]])
        q=redistribute_visual_attention(p,[1,2],[100,100])
        np.testing.assert_allclose(q,p,atol=1e-14)


if __name__=='__main__': unittest.main()
