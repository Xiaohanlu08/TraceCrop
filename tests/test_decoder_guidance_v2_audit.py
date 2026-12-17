"""Independent CPU Torch controls; skipped where torch is not installed."""
import unittest
from types import SimpleNamespace
try:
    import torch
except ImportError:
    torch=None


@unittest.skipIf(torch is None,'Torch unavailable in this environment')
class DecoderV2IndependentAudit(unittest.TestCase):
    def controller(self,cls):
        c=cls.__new__(cls)
        c.module=SimpleNamespace(q_proj=SimpleNamespace(weight=torch.zeros(1)))
        c.indices=[1,3];c.text_start=5;c.calls=0;c.changed_rows=0
        c.original=lambda:None;c.patched=lambda:None
        return c

    def inputs(self):
        weights=torch.tensor([[[[.1,.2,0,.3,.4],[.4,0,0,0,.6]]]],dtype=torch.float32)
        return weights,torch.tensor([5,6])

    def test_mass_only_matches_direct_odds_formula(self):
        from tracecrop.decoder_guidance_v2 import DecoderGuidanceV2
        c=self.controller(DecoderGuidanceV2);c.set_policy([0,0],.5)
        w,pos=self.inputs();out=c.apply(w,pos)
        expected=w.clone();factor=torch.exp(torch.tensor(.5))
        mass=w[...,[1,3]].sum(-1,keepdim=True)
        expected/=1+(factor-1)*mass
        expected[...,[1,3]]*=factor
        torch.testing.assert_close(out,expected,atol=1e-7,rtol=1e-6)
        self.assertTrue(torch.equal(out[w==0],w[w==0]))
        torch.testing.assert_close(out.sum(-1),w.sum(-1),atol=1e-7,rtol=1e-6)
        self.assertTrue(c.nonvisual_common_scale_exact)
        self.assertGreater(c.mass_increase_sum,0)

    def test_nomass_is_exact_v1_operator(self):
        from tracecrop.decoder_guidance import DecoderGuidance
        from tracecrop.decoder_guidance_v2 import DecoderGuidanceV2
        a=self.controller(DecoderGuidance);a.set_bias([-.8,.8])
        b=self.controller(DecoderGuidanceV2);b.set_policy([-.8,.8],0)
        w,pos=self.inputs()
        self.assertTrue(torch.equal(a.apply(w,pos),b.apply(w,pos)))

    def test_zero_policy_restores_original_forward(self):
        from tracecrop.decoder_guidance_v2 import DecoderGuidanceV2
        c=self.controller(DecoderGuidanceV2);c.set_policy([0,0],0)
        self.assertIsNone(c.bias)
        self.assertIs(c.module.forward,c.original)

    def test_visual_queries_and_zero_rows_untouched(self):
        from tracecrop.decoder_guidance_v2 import DecoderGuidanceV2
        c=self.controller(DecoderGuidanceV2);c.set_policy([-.8,.8],.5)
        w,pos=self.inputs();pos=torch.tensor([4,6])
        out=c.apply(w,pos)
        self.assertTrue(torch.equal(out[:,:,0,:],w[:,:,0,:]))
        self.assertTrue(torch.equal(out[:,:,1,:],w[:,:,1,:]))


if __name__=='__main__':unittest.main()
