"""Version-checked Qwen2.5 eager attention intervention before attention@V."""
import inspect
import hashlib
import textwrap
import torch


class DecoderGuidance:
    def __init__(self,module,indices,text_start):
        self.module=module;self.indices=indices;self.text_start=text_start
        self.bias=None;self.calls=0;self.changed_rows=0;self.max_mass_error=0.
        self.original=module.forward
        source=textwrap.dedent(inspect.getsource(type(module).forward))
        self.upstream_forward_sha256=hashlib.sha256(source.encode()).hexdigest()
        anchor='attn_weights = nn.functional.dropout(attn_weights, p=self.attention_dropout, training=self.training)'
        assert source.count(anchor)==1,'Unsupported attention implementation'
        readout='torch.matmul(attn_weights, value_states)'
        assert source.count(readout)==1 and source.index(anchor)<source.index(readout),'Intervention must precede attention@V'
        assert source.index(readout)<source.index('return '),'Expected attention readout before return'
        source=source.replace(anchor,'attn_weights = self._universal_controller.apply(attn_weights, cache_position)\n    '+anchor)
        namespace=dict(self.original.__func__.__globals__)
        exec(compile(source,'<audited_universal_qwen_attention>','exec'),namespace)
        self.patched=namespace['forward'].__get__(module,type(module))
        module._universal_controller=self

    def set_bias(self,bias):
        self.bias=None if bias is None else torch.as_tensor(bias,device=self.module.q_proj.weight.device,dtype=torch.float32)
        if self.bias is not None:
            assert self.bias.ndim==1 and len(self.bias)==len(self.indices) and torch.isfinite(self.bias).all()
            assert len(set(self.indices))==len(self.indices) and min(self.indices)>=0
            if not torch.count_nonzero(self.bias):self.bias=None
        self.max_mass_error=0.;self.max_total_mass_error=0.
        self.modified_entries=0;self.masked_zero_entries_checked=0
        self.nonvisual_exact=True;self.unmodified_rows_exact=True
        self.module.forward=self.original if self.bias is None else self.patched

    def apply(self,weights,cache_position):
        if self.bias is None:return weights
        assert cache_position is not None and cache_position.numel()==weights.shape[-2]
        rows=torch.nonzero(cache_position>=self.text_start).flatten()
        if not rows.numel():return weights
        indices=torch.as_tensor(self.indices,device=weights.device)
        assert indices.max()<weights.shape[-1]
        old=weights[:,:,rows[:,None],indices[None,:]].float()
        mass=old.sum(-1,keepdim=True)
        logits=torch.where(old>0,old.log(),torch.full_like(old,-torch.inf))+self.bias
        peak=logits.amax(-1,keepdim=True)
        peak=torch.where(torch.isfinite(peak),peak,torch.zeros_like(peak))
        exp=(logits-peak).exp();total=exp.sum(-1,keepdim=True)
        new=torch.where(total>0,exp/total.clamp_min(1e-30)*mass,torch.zeros_like(exp)).to(weights.dtype)
        assert torch.isfinite(new).all() and torch.equal(new[old==0],torch.zeros_like(new[old==0]))
        self.max_mass_error=max(self.max_mass_error,float((new.float().sum(-1)-mass.squeeze(-1)).abs().max()))
        result=weights.clone();result[:,:,rows[:,None],indices[None,:]]=new
        self.modified_entries+=int(torch.count_nonzero(new!=old.to(new.dtype)))
        self.masked_zero_entries_checked+=int(torch.count_nonzero(old==0))
        nonvisual=torch.ones(weights.shape[-1],device=weights.device,dtype=torch.bool);nonvisual[indices]=False
        other_rows=torch.ones(weights.shape[-2],device=weights.device,dtype=torch.bool);other_rows[rows]=False
        self.nonvisual_exact=self.nonvisual_exact and torch.equal(result[...,nonvisual],weights[...,nonvisual])
        self.unmodified_rows_exact=self.unmodified_rows_exact and torch.equal(result[:,:,other_rows,:],weights[:,:,other_rows,:])
        assert self.nonvisual_exact and self.unmodified_rows_exact
        error=float((result.float().sum(-1)-weights.float().sum(-1)).abs().max())
        self.max_total_mass_error=max(self.max_total_mass_error,error)
        self.calls+=1;self.changed_rows+=int(rows.numel())
        return result

    def close(self):
        self.module.forward=self.original
        del self.module._universal_controller
