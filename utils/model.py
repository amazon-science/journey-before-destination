import os
import torch
from tqdm import tqdm
from transformers import (AutoProcessor,
                          Qwen2_5_VLForConditionalGeneration,
                          LlavaForConditionalGeneration,
                          MllamaForConditionalGeneration,
                          )

# Model Alias: Model String; Processor String; Model Object; Attention type; Data type
MODEL_IDENITFIER = {
    # Reasoning trained models
    # https://huggingface.co/ydeng9/OpenVLThinker-7B
    'openvlthinker': ('ydeng9/OpenVLThinker-7B', 'Qwen/Qwen2.5-VL-7B-Instruct', Qwen2_5_VLForConditionalGeneration, 'sdpa', torch.bfloat16),
    # https://huggingface.co/FanqingM/MM-Eureka-Qwen-7B
    'mmeureka': ('FanqingM/MM-Eureka-Qwen-7B', 'FanqingM/MM-Eureka-Qwen-7B', Qwen2_5_VLForConditionalGeneration, 'sdpa', torch.bfloat16),
    # https://huggingface.co/minglingfeng/Ocean_R1_7B_Instruct
    'ocean-r1': ('minglingfeng/Ocean_R1_7B_Instruct', 'minglingfeng/Ocean_R1_7B_Instruct', Qwen2_5_VLForConditionalGeneration, 'sdpa', torch.bfloat16),
    # https://huggingface.co/russwang/ThinkLite-VL-7B
    'thinklite-vl': ('russwang/ThinkLite-VL-7B', 'russwang/ThinkLite-VL-7B', Qwen2_5_VLForConditionalGeneration, 'sdpa', torch.bfloat16),
}


def load_vlm(model_alias):

    model_id = MODEL_IDENITFIER[model_alias][0]
    processor_id = MODEL_IDENITFIER[model_alias][1]
    model_object = MODEL_IDENITFIER[model_alias][2]
    attn_implementation = MODEL_IDENITFIER[model_alias][3]
    dtype = MODEL_IDENITFIER[model_alias][4]

    if model_alias == "llava-cot":
        if attn_implementation is None:
            model = model_object.from_pretrained(
                model_id,
                torch_dtype=dtype,
                device_map=0,
                low_cpu_mem_usage=True,
                cache_dir=os.path.join(os.environ['HF_HOME'], 'hub')
            )
        else:
            model = model_object.from_pretrained(
                model_id,
                torch_dtype=dtype,
                device_map=0,
                low_cpu_mem_usage=True,
                attn_implementation=attn_implementation,
                cache_dir=os.path.join(os.environ['HF_HOME'], 'hub')
            )

    else:
        if attn_implementation is None:
            model = model_object.from_pretrained(
                model_id,
                torch_dtype=dtype,
                device_map="auto",
                low_cpu_mem_usage=True,
                cache_dir=os.path.join(os.environ['HF_HOME'], 'hub')
            )
        else:
            model = model_object.from_pretrained(
                model_id,
                torch_dtype=dtype,
                device_map="auto",
                low_cpu_mem_usage=True,
                attn_implementation=attn_implementation,
                cache_dir=os.path.join(os.environ['HF_HOME'], 'hub')
            )
    processor = AutoProcessor.from_pretrained(processor_id, use_fast=True)
    processor.tokenizer.padding_side = "left"
    return model, processor


def get_hidden_sentence_embeddings(model, processor, messages, batch_size=4):
    model.eval()
    batch_size = min(batch_size, len(messages))
    num_batches = (len(messages) + batch_size - 1) // batch_size
    sent_embs = []

    for i in tqdm(range(num_batches), desc='Getting preds over batches'):
        batch_messages = messages[i * batch_size: (i + 1) * batch_size]
        inputs = processor.apply_chat_template(batch_messages, tokenize=True, add_generation_prompt=True,
                                               return_tensors="pt", return_dict=True, padding=True, ).to(model.device)

        with torch.no_grad():
            outputs = model(**inputs, output_hidden_states=True, return_dict=True)
        hidden_states = outputs.hidden_states  # Tuple of len L tensors: (N, seq_len, D)
        hidden_states = torch.stack(hidden_states)  # (L, N, seq_len, D)

        last_token_embeddings = hidden_states[:, :, -1, :]  # (L, N, D)
        sent_embs.append(last_token_embeddings.detach().to('cpu'))
        del batch_messages, hidden_states, outputs, last_token_embeddings
        torch.cuda.empty_cache()

    sent_embs = torch.cat(sent_embs, dim=1)  # (L, N, D)
    return sent_embs


def get_model_generations(model, processor, inputs, max_new_tokens=512):
    with torch.no_grad():
        # top-k sampling TODO Or beam
        generated_ids = model.generate(**inputs, max_new_tokens=max_new_tokens)
    decoded = processor.tokenizer.batch_decode(generated_ids, skip_special_tokens=True)
    torch.cuda.empty_cache()

    # Remove input str from decoded one
    outputs = []
    for i in range(len(decoded)):
        input_str = processor.tokenizer.decode(inputs['input_ids'][i], skip_special_tokens=True)
        decoded_str = decoded[i]
        assert input_str in decoded_str, f"Formatting error:\nINPUT: {input_str}\nDECODED: {decoded_str}"
        output_str = decoded_str.split(input_str)[1]
        outputs.append(output_str)
    return outputs
