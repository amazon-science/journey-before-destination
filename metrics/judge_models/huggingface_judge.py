import os
import time
import torch
from tqdm import tqdm
from itertools import islice
from qwen_vl_utils import process_vision_info
from concurrent.futures import ThreadPoolExecutor
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from transformers import LlavaNextProcessor, LlavaNextForConditionalGeneration
from transformers import BitsAndBytesConfig

# Ref: https://huggingface.co/llava-hf/llava-v1.6-34b-hf


def run_llava_judge(instructions, pil_images, batch_size=8):
    assert len(instructions) == len(pil_images), "Instructions and images must match in length."

    processor = LlavaNextProcessor.from_pretrained("llava-hf/llava-v1.6-34b-hf", use_fast=True)
    model = LlavaNextForConditionalGeneration.from_pretrained("llava-hf/llava-v1.6-34b-hf",
                                                              torch_dtype=torch.bfloat16, attn_implementation="sdpa",
                                                              low_cpu_mem_usage=True, device_map='auto',
                                                              cache_dir=os.path.join(os.environ['HF_HOME'], 'hub'))
    model.eval()
    judge_responses = []
    skipped_datapoints = []
    start_time = time.time()

    for i in tqdm(range(0, len(instructions), batch_size)):
        try:
            batch_instructions = instructions[i:i + batch_size]
            batch_images = pil_images[i:i + batch_size]

            batch_conversations = [[{"role": "user", "content": [{"type": "text", "text": prompt}, {"type": "image"}]}]
                                   for prompt in batch_instructions]
            prompts = [processor.apply_chat_template(
                conv, add_generation_prompt=True) for conv in batch_conversations]

            inputs = processor(images=batch_images, text=prompts,
                               return_tensors="pt", padding=True).to(model.device)
            with torch.no_grad():
                output_tokens = model.generate(**inputs, max_new_tokens=100)

            generated_ids_trimmed = [out_ids[len(in_ids):]
                                     for in_ids, out_ids in zip(inputs.input_ids, output_tokens)]
            decoded_outputs = processor.batch_decode(
                generated_ids_trimmed, skip_special_tokens=True)
            # Trim prompt tokens
            judge_responses.extend(decoded_outputs)

        except Exception as e:
            print(f"[Error] Unexpected failure in batch starting at index {i}: {e}")
            skipped_datapoints.extend(range(i, i + batch_size))

    end_time = time.time()
    print(
        f'LLM Judging for {len(instructions)} samples completed in {end_time - start_time:.2f} seconds (batch size {batch_size}).')
    return judge_responses, skipped_datapoints


# https://huggingface.co/Qwen/Qwen2.5-VL-72B-Instruct
def run_qwen_judge(instructions, pil_images, batch_size=8, max_retries=2, model=None):
    assert len(instructions) == len(pil_images), "Instructions and images must have the same length"

    if model is None:
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4"
        )

        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            "Qwen/Qwen2.5-VL-72B-Instruct",
            quantization_config=quantization_config,
            attn_implementation="sdpa",
            device_map="auto",
            cache_dir=os.path.join(os.environ['HF_HOME'], 'hub')
        )

    processor = AutoProcessor.from_pretrained("Qwen/Qwen2.5-VL-72B-Instruct")
    processor.tokenizer.padding_side = "left"
    # Precompute messages and prompts in parallel

    def build_message_and_prompt(i):
        message = {
            "role": "user",
            "content": [
                {"type": "image", "image": pil_images[i]},
                {"type": "text", "text": instructions[i]},
            ],
        }
        prompt = processor.apply_chat_template(
            [message], tokenize=False, add_generation_prompt=True)
        return message, prompt

    with ThreadPoolExecutor() as executor:
        results = list(executor.map(build_message_and_prompt, range(len(instructions))))

    messages, text_prompts = zip(*results)

    try:
        model = torch.compile(model)
    except Exception as e:
        print(f"[Info] Skipping torch.compile(): {e}")

    judge_responses = []
    skipped_datapoints = []
    start_time = time.time()

    for batch_indices in tqdm(batch_iterable(range(len(messages)), batch_size), desc="Processing LLM Judge"):
        success = False
        current_retry = 0
        sub_batch_size = len(batch_indices)

        while not success and current_retry <= max_retries:
            try:
                # Slice batch
                batch_slice = batch_indices[:sub_batch_size]
                batch_messages = [messages[i] for i in batch_slice]
                batch_texts = [text_prompts[i] for i in batch_slice]

                # Process vision info in batch
                image_inputs, video_inputs = process_vision_info(batch_messages)

                # Build model inputs
                inputs = processor(
                    text=batch_texts,
                    images=image_inputs,
                    videos=video_inputs,
                    padding=True,
                    return_tensors="pt",
                ).to(model.device)

                # Use mixed precision for bfloat16 (fast + memory-efficient)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    generated_ids = model.generate(
                        **inputs,
                        max_new_tokens=1500,
                        do_sample=False,
                    )

                # Trim prompt tokens
                generated_ids_trimmed = [out_ids[len(in_ids):] for in_ids, out_ids in zip(
                    inputs.input_ids, generated_ids)]

                output_texts = processor.batch_decode(
                    generated_ids_trimmed,
                    skip_special_tokens=True,
                    clean_up_tokenization_spaces=False,
                )

                judge_responses.extend(output_texts)
                success = True  # exit retry loop

            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                current_retry += 1
                sub_batch_size = max(1, sub_batch_size // 2)
                print(f"[OOM] Reducing batch size to {sub_batch_size} and retrying...")

            except Exception as e:
                print(f"[Error] Unexpected failure in batch: {e}")
                skipped_datapoints.extend(batch_indices)
                break

    end_time = time.time()
    print(
        f'LLM Judging for {len(instructions)} samples completed in {end_time - start_time:.2f} seconds (batch size {batch_size}).')
    del model
    torch.cuda.empty_cache()
    return judge_responses, skipped_datapoints


def batch_iterable(iterable, batch_size):
    """Yield successive batches from an iterable."""
    it = iter(iterable)
    while True:
        batch = list(islice(it, batch_size))
        if not batch:
            break
        yield batch
