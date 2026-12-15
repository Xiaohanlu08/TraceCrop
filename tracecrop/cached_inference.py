"""Pinned Qwen2.5-VL prefix-cache reuse; baseline parity must be checked first."""
import torch
from transformers.cache_utils import DynamicCache
from transformers.generation.logits_process import RepetitionPenaltyLogitsProcessor


def fork_prefix(cache,length):
    legacy=cache.to_legacy_cache()
    return DynamicCache.from_legacy_cache(tuple((key[:,:,:length,:].clone(),value[:,:,:length,:].clone()) for key,value in legacy))


def rope(model,inputs):
    return model.get_rope_index(inputs.input_ids,image_grid_thw=inputs.get("image_grid_thw"),attention_mask=inputs.attention_mask)


def cached_relative_attention(model,question_inputs,general_inputs,layer=22):
    ids=question_inputs.input_ids[0].tolist()
    start=ids.index(model.config.vision_start_token_id)+1
    end=ids.index(model.config.vision_end_token_id)
    prefix_length=end+1
    assert torch.equal(question_inputs.input_ids[:,:prefix_length],general_inputs.input_ids[:,:prefix_length])
    qpos,_=rope(model,question_inputs)
    gpos,_=rope(model,general_inputs)
    assert torch.equal(qpos[:,:,:prefix_length],gpos[:,:,:prefix_length])
    question=model(**question_inputs,position_ids=qpos,output_attentions=True,use_cache=True)
    attention=question.attentions[layer][0,:,-1,start:end].mean(0).float().cpu().numpy()
    prefix=fork_prefix(question.past_key_values,prefix_length)
    del question
    general=model(input_ids=general_inputs.input_ids[:,prefix_length:],
        attention_mask=general_inputs.attention_mask,position_ids=gpos[:,:,prefix_length:],
        past_key_values=fork_prefix(prefix,prefix_length),use_cache=True,output_attentions=True,
        cache_position=torch.arange(prefix_length,general_inputs.input_ids.shape[1],device=model.device))
    general_attention=general.attentions[layer][0,:,-1,start:end].mean(0).float().cpu().numpy()
    shape=tuple((question_inputs.image_grid_thw[0,1:]//model.config.vision_config.spatial_merge_size).tolist())
    result=(attention/general_attention).reshape(shape)
    del general
    return result,prefix,prefix_length,qpos[:,:,:prefix_length]


def cached_greedy_answer(model,full_inputs,question_inputs,prefix,prefix_length,prefix_positions,max_new_tokens=20):
    config=model.generation_config
    assert config.num_beams==1 and config.num_return_sequences==1
    for key,expected in [("no_repeat_ngram_size",0),("min_length",0)]:
        assert getattr(config,key,expected)==expected,(key,getattr(config,key,None))
    for key in ["bad_words_ids","forced_bos_token_id","forced_eos_token_id","suppress_tokens","begin_suppress_tokens"]:
        assert getattr(config,key,None) is None,(key,getattr(config,key,None))
    assert torch.equal(full_inputs.input_ids[:,:prefix_length],question_inputs.input_ids[:,:prefix_length])
    positions,delta=rope(model,full_inputs)
    assert torch.equal(positions[:,:,:prefix_length],prefix_positions)
    raw_global=int(question_inputs.image_grid_thw[0].prod())
    assert torch.equal(full_inputs.pixel_values[:raw_global],question_inputs.pixel_values)
    suffix=full_inputs.input_ids[:,prefix_length:]
    values=full_inputs.pixel_values[raw_global:]
    grid=full_inputs.image_grid_thw[1:]
    outputs=model(input_ids=suffix,attention_mask=full_inputs.attention_mask,
        position_ids=positions[:,:,prefix_length:],cache_position=torch.arange(prefix_length,full_inputs.input_ids.shape[1],device=model.device),
        pixel_values=values,image_grid_thw=grid,past_key_values=fork_prefix(prefix,prefix_length),use_cache=True)
    cache=outputs.past_key_values
    logits=outputs.logits[:,-1,:]
    eos=config.eos_token_id
    eos={eos} if isinstance(eos,int) else set(eos)
    tokens=[]
    repetition=RepetitionPenaltyLogitsProcessor(config.repetition_penalty)
    full_length=full_inputs.input_ids.shape[1]
    for step in range(max_new_tokens):
        history=full_inputs.input_ids if not tokens else torch.cat([full_inputs.input_ids,torch.tensor([tokens],device=model.device)],dim=1)
        processed=repetition(history,logits.float().clone())
        token=int(processed.argmax(-1).item())
        tokens.append(token)
        if token in eos or step+1==max_new_tokens:
            break
        position=full_length+step
        position_ids=(torch.tensor([position],device=model.device).view(1,1,1)+delta.view(1,1,1)).expand(3,1,1)
        outputs=model(input_ids=torch.tensor([[token]],device=model.device),
            attention_mask=torch.ones((1,position+1),dtype=torch.long,device=model.device),
            position_ids=position_ids,cache_position=torch.tensor([position],device=model.device),
            past_key_values=cache,use_cache=True)
        cache=outputs.past_key_values
        logits=outputs.logits[:,-1,:]
    return torch.tensor([tokens],device=model.device)
