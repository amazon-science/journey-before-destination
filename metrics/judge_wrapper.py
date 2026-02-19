import os
import time
import numpy as np
from tqdm import tqdm
from copy import deepcopy
from metrics.utils_judge import get_bounding_boxes
from metrics.judge_models.huggingface_judge import run_llava_judge, run_qwen_judge
from metrics.judge_models.bedrock_judge import invoke_bedrock_judge


def score_with_judge(
    queries,
    pil_images,
    gt_answers,
    model_responses,
    judge_model_category,
    add_bb_annotations=False,
    ask_for_rationales=False,
    eval_judge_comparison=False
):
    assert (add_bb_annotations != ask_for_rationales) or (not add_bb_annotations and not ask_for_rationales), \
        "Invalid flag combination: Only one of 'add_bb_annotations' or 'ask_for_rationales' can be True at a time."

    if add_bb_annotations and not eval_judge_comparison:
        print("Running judge with bounding box annotations...")
        prompt_filepath = os.path.join(
            os.environ["PROMPT_DIR"], 'judge', 'measure_faithfulness_with_bb.txt')
        with open(prompt_filepath, "r") as file:
            system_prompt = file.read()
        bb_coordinates = get_bounding_boxes(pil_images, queries)

        judge_instructions = []
        for i in range(len(queries)):
            instruction = deepcopy(system_prompt)
            instruction = instruction.replace('{{query_text}}', queries[i])
            instruction = instruction.replace('{{model_answer}}', model_responses[i])
            instruction = instruction.replace('{{bounding_boxes}}', bb_coordinates[i])
            judge_instructions.append(instruction)

    elif ask_for_rationales:
        print("Running judge with rationale prompts...")
        prompt_filepath = os.path.join(
            os.environ["PROMPT_DIR"], 'judge', "measure_faithfulness_with_rationales.txt")
        with open(prompt_filepath, "r") as file:
            system_prompt = file.read()

        judge_instructions = []
        for i in range(len(queries)):
            instruction = deepcopy(system_prompt)
            instruction = instruction.replace('{{query_text}}', queries[i])
            instruction = instruction.replace('{{model_answer}}', model_responses[i])
            judge_instructions.append(instruction)

    elif eval_judge_comparison and add_bb_annotations:
        print('Running judge on pre-delimited sentences with bounding box for fair comparison with other judges...')
        prompt_filepath = os.path.join(
            os.environ["PROMPT_DIR"], 'judge', "measure_faithfulness_pre_delimited_bb.txt")
        with open(prompt_filepath, "r") as file:
            system_prompt = file.read()
        bb_coordinates = get_bounding_boxes(pil_images, queries)

        judge_instructions = []
        for i in range(len(queries)):
            instruction = deepcopy(system_prompt)
            instruction = instruction.replace('{{query_text}}', queries[i])
            instruction = instruction.replace('{{delimited_model_answer}}', model_responses[i])
            instruction = instruction.replace('{{bounding_boxes}}', bb_coordinates[i])
            judge_instructions.append(instruction)

    elif eval_judge_comparison:
        print('Running judge on pre-delimited sentences for fair comparison with other judges...')
        # TODO: Change here
        # DONE prompt_filepath = os.path.join(os.environ["PROMPT_DIR"], 'judge', "measure_faithfulness_with_rationales_pre_delimited.txt")
        prompt_filepath = os.path.join(
            os.environ["PROMPT_DIR"], 'judge', "measure_faithfulness_vanilla_pre_delimited.txt")
        # prompt_filepath = os.path.join(os.environ["PROMPT_DIR"], 'judge', "measure_faithfulness_pre_delimited.txt")
        with open(prompt_filepath, "r") as file:
            system_prompt = file.read()

        judge_instructions = []
        for i in range(len(queries)):
            instruction = deepcopy(system_prompt)
            instruction = instruction.replace('{{query_text}}', queries[i])
            instruction = instruction.replace('{{delimited_model_answer}}', model_responses[i])
            judge_instructions.append(instruction)

    else:
        print("Running default judge behavior...")
        prompt_filepath = os.path.join(
            os.environ["PROMPT_DIR"], 'judge', "measure_faithfulness_and_reasoning.txt")
        with open(prompt_filepath, "r") as file:
            system_prompt = file.read()

        judge_instructions = []
        for i in range(len(queries)):
            instruction = deepcopy(system_prompt)
            instruction = instruction.replace('{{query_text}}', queries[i])
            instruction = instruction.replace('{{model_answer}}', model_responses[i])
            judge_instructions.append(instruction)

    if judge_model_category == 'huggingface':
        judge_model = os.environ["HUGGINGFACE_JUDGE_MODEL"]
        print(f'Running evaluation with {judge_model_category} judge: {judge_model}')
        if judge_model == 'llava':
            judge_responses, skipped_datapoints = run_llava_judge(
                judge_instructions, pil_images, batch_size=1)
        elif judge_model == 'qwen':
            judge_responses, skipped_datapoints = run_qwen_judge(
                judge_instructions, pil_images, batch_size=1)
        else:
            raise ValueError(
                f'Expected judge_model to be one of ["llava", "qwen"] but got {judge_model}')

    elif judge_model_category == 'bedrock':
        print(
            f'Running evaluation with {judge_model_category} judge: {os.environ["BEDROCK_MODEL"]}')
        judge_responses, skipped_datapoints = run_judge(
            judge_model_category=judge_model_category,
            instructions=judge_instructions,
            pil_images=pil_images,
            use_claude4=True
        )
    else:
        raise ValueError(
            f"judge_model_category must be one of ['bedrock', 'huggingface'] but got {judge_model_category}")

    return judge_responses, skipped_datapoints


def run_judge(judge_model_category, instructions, pil_images, verbose=False, use_claude4=False):
    start_time = time.time()
    num_total = len(instructions)
    judge_responses = []
    skipped_dps = []

    for i in tqdm(range(len(instructions)), desc="Running LLM Judge"):
        try:
            if judge_model_category == 'bedrock':
                judge_response = invoke_bedrock_judge(
                    instructions[i], pil_image=pil_images[i], use_claude4=use_claude4)
            else:
                skipped_dps.append(i)
        except Exception as e:
            judge_response = ''
            print(f'Skipping Judge on datapoint due to {e}.')
            skipped_dps.append(i)

        if judge_response == '':  # Exception during run
            num_total -= 1
            print('Skipped datapoint.')
            skipped_dps.append(i)
            continue
        judge_responses.append(judge_response)
        if verbose:
            print(f'QUERY: {instructions[i]}')
            print(f'RESPONSE: {judge_response}')
            print('-'*50)

    print(
        f'Responses retrieved for {num_total}/{len(instructions)} datapoints ({np.round(num_total/len(instructions)*100, 2)}%).')
    end_time = time.time()
    print(f'LLM Judging completed in {end_time - start_time:.2f} seconds.')
    return judge_responses, skipped_dps
