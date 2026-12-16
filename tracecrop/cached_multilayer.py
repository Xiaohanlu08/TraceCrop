"""Read multiple layers with exactly the V4 image-prefix reuse schedule."""
import torch
from .cached_inference import fork_prefix,rope


def cached_layer_maps(model,question_inputs,general_inputs,layers):
    ids=question_inputs.input_ids[0].tolist()
    start=ids.index(model.config.vision_start_token_id)+1
    end=ids.index(model.config.vision_end_token_id)
    length=end+1
    assert torch.equal(question_inputs.input_ids[:,:length],general_inputs.input_ids[:,:length])
    qpos,_=rope(model,question_inputs)
    gpos,_=rope(model,general_inputs)
    assert torch.equal(qpos[:,:,:length],gpos[:,:,:length])
    shape=tuple((question_inputs.image_grid_thw[0,1:]//model.config.vision_config.spatial_merge_size).tolist())
    question=model(**question_inputs,position_ids=qpos,output_attentions=True,use_cache=True)
    q={l:question.attentions[l][0,:,-1,start:end].mean(0).float().cpu().numpy().reshape(shape) for l in layers}
    prefix=fork_prefix(question.past_key_values,length)
    del question
    general=model(input_ids=general_inputs.input_ids[:,length:],attention_mask=general_inputs.attention_mask,
        position_ids=gpos[:,:,length:],past_key_values=fork_prefix(prefix,length),use_cache=True,output_attentions=True,
        cache_position=torch.arange(length,general_inputs.input_ids.shape[1],device=model.device))
    g={l:general.attentions[l][0,:,-1,start:end].mean(0).float().cpu().numpy().reshape(shape) for l in layers}
    del general
    return q,g,prefix,length,qpos[:,:,:length]
