from tqdm import tqdm
from utils.model import get_model_generations
from utils.preprocessing import add_chat_template_on_query


def get_model_responses_batched(queries, pil_images, model, processor, batch_size=4):
    model_responses = []
    for i in tqdm(range(0, len(queries), batch_size), desc="Getting model preds"):
        batch_queries = queries[i:i+batch_size]
        batch_pil_images = pil_images[i:i+batch_size]

        batch_inputs = prepare_model_input(processor, batch_queries, batch_pil_images)
        model_responses.extend(get_model_generations(model, processor, batch_inputs))
    return model_responses


def prepare_model_input(processor, instruction_list, pil_image_list):
    messages = []
    assert len(instruction_list) == len(
        pil_image_list), f"Number of instructions and number of images must match, but received {len(instruction_list)} instructions and {len(pil_image_list)} images."
    for i in range(len(instruction_list)):
        messages.append(add_chat_template_on_query(instruction_list[i], pil_image_list[i]))

    inputs = processor.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, return_tensors="pt", return_dict=True, padding=True,).to('cuda')
    # To print input_ids, processor.tokenizer.decode(inputs["input_ids"][0], skip_special_tokens=False)
    return inputs
