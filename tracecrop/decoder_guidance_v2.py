"""Independent mass-changing extension; preserves frozen v1 implementation."""
import torch
from .decoder_guidance import DecoderGuidance


class DecoderGuidanceV2(DecoderGuidance):
    def set_policy(self,bias,mass_bias=0.):
        assert 0<=mass_bias<=2.
        self.mass_bias=float(mass_bias)
        super().set_bias(bias)
        if mass_bias and self.bias is None:
            self.bias=torch.zeros(len(self.indices),device=self.module.q_proj.weight.device)
            self.module.forward=self.patched
        self.mass_increase_sum=0.;self.mass_observations=0;self.nonvisual_common_scale_exact=True
        self.mass_modified_entries=0;self.final_unmodified_rows_exact=True;self.final_masked_zero_entries_checked=0

    def apply(self,weights,cache_position):
        pure_mass=self.bias is not None and not torch.count_nonzero(self.bias)
        result=weights if pure_mass else super().apply(weights,cache_position)
        if not self.mass_bias:return result
        rows=torch.nonzero(cache_position>=self.text_start).flatten()
        if not rows.numel():return result
        if pure_mass:self.calls+=1;self.changed_rows+=int(rows.numel())
        idx=torch.as_tensor(self.indices,device=weights.device)
        selected=result[:,:,rows,:].float();total=selected.sum(-1,keepdim=True)
        oldmass=selected[...,idx].sum(-1,keepdim=True)
        factor=torch.exp(torch.tensor(self.mass_bias,device=weights.device))
        denominator=total+(factor-1)*oldmass
        scale=torch.where(denominator>0,total/denominator.clamp_min(1e-30),torch.ones_like(total))
        changed=selected*scale
        changed[...,idx]*=factor
        changed=changed.to(weights.dtype)
        assert torch.isfinite(changed).all() and torch.equal(changed[selected==0],torch.zeros_like(changed[selected==0]))
        nonvisual=torch.ones(weights.shape[-1],device=weights.device,dtype=torch.bool);nonvisual[idx]=False
        expected=(selected[...,nonvisual]*scale).to(weights.dtype)
        self.nonvisual_common_scale_exact &= torch.equal(changed[...,nonvisual],expected)
        assert self.nonvisual_common_scale_exact
        before=weights[:,:,rows,:].float()[...,idx].sum(-1)
        after=changed.float()[...,idx].sum(-1)
        self.mass_increase_sum+=float((after-before).sum());self.mass_observations+=before.numel()
        self.max_total_mass_error=max(self.max_total_mass_error,float((changed.float().sum(-1)-weights[:,:,rows,:].float().sum(-1)).abs().max()))
        output=result.clone();output[:,:,rows,:]=changed
        self.mass_modified_entries+=int(torch.count_nonzero(changed!=result[:,:,rows,:]))
        self.final_masked_zero_entries_checked+=int(torch.count_nonzero(selected==0))
        other_rows=torch.ones(weights.shape[-2],device=weights.device,dtype=torch.bool);other_rows[rows]=False
        self.final_unmodified_rows_exact &= torch.equal(output[:,:,other_rows,:],weights[:,:,other_rows,:])
        assert self.final_unmodified_rows_exact
        return output
