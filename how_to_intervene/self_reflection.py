import re
import os
import torch
from tqdm import tqdm
from collections import Counter
from utils.preprocessing import add_chat_template_on_query
from metrics.judge_models.bedrock_judge import invoke_bedrock_judge
from metrics.judge_models.huggingface_judge import run_qwen_judge
from transformers import BitsAndBytesConfig
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor


def get_generated_text(model, processor, prompt, pil_image, max_tokens_per_iter, num_return_sequences=1):
    message = add_chat_template_on_query(prompt, pil_image)
    try:
        inputs = processor.apply_chat_template(
            message,
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True
        ).to(model.device)
    except:
        print("processor: ", processor)
        import pdb
        pdb.set_trace()

    input_str = processor.tokenizer.decode(inputs['input_ids'][0], skip_special_tokens=True)

    torch.cuda.empty_cache()
    with torch.no_grad(), torch.amp.autocast(device_type='cuda'):

        output = model.generate(
            **inputs,
            max_new_tokens=max_tokens_per_iter,
            do_sample=True,
            temperature=1.0,
            top_p=0.9,
            repetition_penalty=1.1,
            num_return_sequences=num_return_sequences,
            pad_token_id=processor.tokenizer.pad_token_id,
        )
    torch.cuda.empty_cache()

    if num_return_sequences > 1:
        decoded_outputs = processor.tokenizer.batch_decode(output, skip_special_tokens=True)
        new_text = [x[len(input_str):].lstrip() for x in decoded_outputs]
    else:
        generated_text = processor.tokenizer.decode(output[0], skip_special_tokens=True)
        new_text = generated_text[len(input_str):].lstrip()
    return new_text


def get_faithfulness_label(query, image, reasoning_chain, get_score=False, judge_model=None, model=None, processor=None):
    # The model generates a reasoning chain leading upto the answer. We are given part/whole reasoning chain, which has sentences s1...sT.
    # We simply ask Claude to check if any sentence is unfaithful. If so, give us the first unfaithful sentence in quotes, along with a FAITHFUL/UNFAITHFUL label.

    if get_score:
        prompt_filepath = os.path.join(
            os.environ['PROMPT_DIR'], 'self_reflection', "faithfulness_full_answer_with_score.txt")
    else:
        prompt_filepath = os.path.join(
            os.environ['PROMPT_DIR'], 'self_reflection', "faithfulness_full_answer.txt")
    with open(prompt_filepath, "r") as file:
        system_prompt = file.read()
    prompt = system_prompt.replace('{{query_text}}', query)
    prompt = prompt.replace('{{partial_reasoning_chain}}', reasoning_chain)

    response = invoke_bedrock_judge(prompt, pil_image=image)

    if get_score:
        pattern = re.compile(
            r'\[Faithfulness\]:\s*"?([\w]+)"?\s*'
            r'\[Faithful reasoning chain prefix\]:\s*(?:"(.*?)"|([\s\S]*?))\s*'
            r'\[First unfaithful sentence\]:\s*(?:"(.*?)"|([\s\S]*?))\s*'
            r'\[Unfaithfulness Score\]:\s*"?([0-5]|N/A)"?\s*$',
            re.IGNORECASE
        )
    else:
        pattern = re.compile(
            r'\[Faithfulness\]:\s*"?([\w]+)"?\s*'
            r'\[Faithful reasoning chain prefix\]:\s*(?:"(.*?)"|([\s\S]*?))\s*'
            r'\[First unfaithful sentence\]:\s*(?:"(.*?)"|([\s\S]*?))\s*$',
            re.IGNORECASE
        )
    match = pattern.search(response)

    if match:
        faithfulness = match.group(1).strip()
        prefix = match.group(2) if match.group(2) is not None else match.group(3)
        first_unfaithful = match.group(4) if match.group(4) is not None else match.group(5)
        prefix = prefix.strip() if prefix else ""
        first_unfaithful = first_unfaithful.strip() if first_unfaithful else ""

        if get_score:
            score_raw = match.group(6).strip() if match.group(6) else ""
            try:
                unfaithfulness_score = int(score_raw)  # 5 for unfaithful, 0 for faithful
            except ValueError:
                unfaithfulness_score = 0
        else:
            unfaithfulness_score = 0

        if faithfulness == 'UNFAITHFUL':
            print(f'[UNFAITHFUL RESPONSE FOUND]:\n{response}')
        return faithfulness, prefix, first_unfaithful, unfaithfulness_score

    # Fallback: assume FAITHFUL if pattern is missing
    return 'UNFAITHFUL', '', '', 1


def is_answer_complete(ans, max_total_tokens):
    if len(ans.split()) > max_total_tokens:
        print(f'[Reached MAX TOKEN limit ({max_total_tokens}). Ending generation.]')
        return True

    # All answers are prompted to end with [Final Answer: _]. We just check for it with regex.
    pattern = r"\[?final answer:\s*[a-zA-Z]\.?\]?"
    completed = re.search(pattern, ans, re.IGNORECASE) is not None
    if completed:
        print('[Reached STOPPING PHRASE. Ending generation.]')
    return completed


def summarize(ans, model, processor, max_total_token, pil_image):
    with open(os.path.join(os.environ['PROMPT_DIR'], 'self_reflection', 'summarize.txt'), "r") as file:
        system_prompt = file.read()
    prompt = system_prompt.replace('{{reasoning_chain}}', ans)
    regenerated_output = get_generated_text(
        model, processor, prompt, pil_image=pil_image, max_tokens_per_iter=max_total_token)
    return regenerated_output


def regenerate(query, faithful_prefix, unfaithful_sentence, pil_image, model, processor, max_tokens_per_iter, num_return_sequences=5):
    with open(os.path.join(os.environ['PROMPT_DIR'], 'self_reflection', 'regenerate_last_sentence.txt'), "r") as file:
        system_prompt = file.read()
    prompt = system_prompt.replace('{{query_text}}', query)
    prompt = prompt.replace('{{faithful_prefix}}', faithful_prefix)
    prompt = prompt.replace('{{unfaithful_sentence}}', unfaithful_sentence)
    regenerated_outputs = get_generated_text(
        model, processor, prompt, pil_image, max_tokens_per_iter, num_return_sequences=num_return_sequences)
    return regenerated_outputs


def get_model_response_self_reflection(
    model,
    processor,
    pil_image,
    initial_prompt,
    max_tokens_per_iter=1024,
    max_total_tokens=1024,
    num_retries_on_failed_generation=3,
    gt_answer=None,
    judge_model=None,
):
    print('\n:')
    metadata = {'regeneration_invoked': 0,
                f'failed_after_{num_retries_on_failed_generation}_regenerations': 0}
    for i in range(num_retries_on_failed_generation):
        metadata[f'success_after_{i+1}_regenerations'] = 0

    prompt_answer_format = '\n\nAt the end of your reasoning, conclude with: "[Final Answer: <option letter>]"\n\n'

    model_input = initial_prompt.strip() + prompt_answer_format
    ans_complete = False
    model_device = model.device
    print("Model device: ", model_device)
    while_count = 0
    while not ans_complete and while_count < 15:
        while_count += 1
        model_output = get_generated_text(
            model, processor, model_input, pil_image, max_tokens_per_iter)

        faithfulness_label, faithful_prefix, unfaithful_sentence, _ = get_faithfulness_label(
            query=initial_prompt, image=pil_image, reasoning_chain=model_output, judge_model=judge_model, model=model, processor=processor)
        ans_complete = is_answer_complete(model_output, max_total_tokens)

        if faithfulness_label == 'FAITHFUL' and ans_complete:
            return model_output, metadata

        if faithfulness_label == 'FAITHFUL' and not ans_complete:
            model_input = model_input + '\n' + \
                summarize(model_output, model, processor, max_total_tokens, pil_image=pil_image)
            continue

        if faithfulness_label == 'UNFAITHFUL':
            metadata['regeneration_invoked'] += 1
            print(f"[Unfaithful sentence]: {unfaithful_sentence}\n[Correct answer]: {gt_answer}")

            regenerated_outputs = regenerate(query=initial_prompt.strip() + prompt_answer_format, num_return_sequences=num_retries_on_failed_generation,
                                             faithful_prefix=faithful_prefix, unfaithful_sentence=unfaithful_sentence,
                                             pil_image=pil_image, model=model, processor=processor, max_tokens_per_iter=max_tokens_per_iter)

            regen = []
            for op in regenerated_outputs:
                match = re.search(r'\[(.*?)\]', op)
                if match:
                    regen.append(faithful_prefix + ' ' + match.group(1))
                else:
                    regen.append(faithful_prefix)
            regenerated_outputs = regen

            unfaith_scores = []
            for i, op in enumerate(regenerated_outputs):
                faithfulness_label, _, _, unfaithfulness_score = get_faithfulness_label(
                    query=initial_prompt, image=pil_image, reasoning_chain=op, get_score=True, judge_model=judge_model, model=model, processor=processor)
                unfaith_scores.append(unfaithfulness_score)
                if faithfulness_label == 'FAITHFUL':
                    metadata[f'success_after_{i + 1}_regenerations'] += 1
                    model_output = op
                    break  # print(f'Successful intervention! \n{model_output}')
                print(f'[{faithfulness_label} after {i} retries]:\n{op}')

            if faithfulness_label == 'UNFAITHFUL':
                metadata[f'failed_after_{num_retries_on_failed_generation}_regenerations'] += 1
                print(f'[Reached intervention limit ({len(regenerated_outputs)})]')

                # Select unfaithful response with the lowest unfaithful score
                scored_unfaithful_outputs = [(score, output) for score, output in zip(
                    unfaith_scores, regenerated_outputs)]
                best_score, best_output = min(scored_unfaithful_outputs, key=lambda x: x[0])
                model_output = best_output
                print(f'[Selected output with best score of {best_score}: {best_output}]')

            ans_complete = is_answer_complete(model_output, max_total_tokens)
            if ans_complete:
                return model_output, metadata
            else:
                print(f'[Incomplete answer after intervention]: \n{model_output}')
    return model_output, metadata


def get_model_responses_self_reflection(queries, pil_images, model, processor, gt_answers):
    """
    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4"
    )

    judge_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        "Qwen/Qwen2.5-VL-72B-Instruct",
        quantization_config=quantization_config,
        attn_implementation="sdpa",
        device_map="auto",
        cache_dir=os.path.join(os.environ['HF_HOME'], 'hub')
    )
    """
    model_responses, metadata = [], []
    for i in tqdm(range(len(queries)), desc="Getting model preds (Self-Reflection)"):
        try:
            response, md = get_model_response_self_reflection(
                model,
                processor,
                pil_image=pil_images[i],
                initial_prompt=queries[i],
                max_tokens_per_iter=1024,
                max_total_tokens=1024,
                gt_answer=gt_answers[i],  # Just used for logging
                # judge_model=judge_model,
            )
        except TypeError as e:
            response = None
            md = {'regeneration_invoked': 0}
            print(f"IMAGE_READ_ERROR: {e}")
            pass
        """
        except TypeError as e:
            response = None
            md = {'regeneration_invoked': 0, f'failed_after_{num_retries_on_failed_generation}_regenerations': 0}
            print("IMAGE_READ_ERROR")
            pass
        """

        if response is None:
            print('None response')
        model_responses.append(response)
        metadata.append(md)

    total_metadata = sum((Counter(d) for d in metadata), Counter())
    total_metadata = dict(total_metadata)
    print(f'\n[REGENERATION STATISTICS]:\n{total_metadata}')

    return model_responses
