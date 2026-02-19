from startup import startup
import io
import os
import sys
import json
import time
import torch
import base64
import inspect
import argparse
from PIL import Image
currentdir = os.path.dirname(os.path.abspath(inspect.getfile(inspect.currentframe())))
parentdir = os.path.dirname(currentdir)
sys.path.insert(0, parentdir)
startup()

from utils.dataset import load_mmvp, load_mmevalpro_perception, load_hallusionbench, load_single_sample
from how_to_intervene.self_reflection import get_model_responses_self_reflection
from metrics.utils_judge import calculate_faithfulness_from_judge
from how_to_intervene.vanilla import get_model_responses_batched
from metrics.answer_accuracy import calculate_answer_accuracy
from metrics.judge_wrapper import score_with_judge
from utils.model import load_vlm

parser = argparse.ArgumentParser()
parser.add_argument('--model_alias', default='thinklite-vl', type=str,
                    help='Alias of model to run experiment with. E.g. thinklite-vl')
parser.add_argument('--question', default='', type=str,
                    help='Single sample inference using question supplied through CLI. This supercedes the --dataset option.')
parser.add_argument('--image_path', default='', type=str,
                    help='Image file path that corresponds to --question. This supercedes the --dataset option.')
parser.add_argument('--dataset', default='mmeval-pro-perception',
                    type=str, help='Name of dataset to run evaluation on.')
parser.add_argument('--method', default='vanilla', type=str,
                    help='Options: "vanilla", "self-reflection", "activation-steering"')
parser.add_argument('--response_filename', default='responses.json', type=str,
                    help='JSON filename to save the model and judge responses.')
parser.add_argument('--judge_model_category', default='bedrock', type=str,
                    help='Judge model category. "bedrock" or "huggingface"')

args = parser.parse_args()
eval_self_reflect_model = False
os.makedirs(os.environ['OUTPUT_DIR'], exist_ok=True)
response_filename = os.path.join(os.environ['OUTPUT_DIR'], args.response_filename)

# Single sample inference mode
if args.question and args.image_path:
    queries, gt_answers, pil_images = load_single_sample(args.question, args.image_path)
# Load Dataset
elif args.dataset == 'mmvp':
    queries, gt_answers, pil_images = load_mmvp()
elif args.dataset == 'hallusionbench':
    queries, gt_answers, pil_images = load_hallusionbench()
elif args.dataset == 'mmeval-pro-perception':
    queries, gt_answers, pil_images = load_mmevalpro_perception()
else:
    raise ValueError('Dataset not recognized.')
# Load Model
model, processor = load_vlm(model_alias=args.model_alias)
print('Loaded model and processor.')

# %% Run mitigation method

### DELETE START
queries = queries[:2]
gt_answers = gt_answers[:2]
pil_images = pil_images[:2]

### DELETE END

start_time = time.time()
if args.method == 'vanilla':
    model_responses = get_model_responses_batched(
        queries=queries, pil_images=pil_images, model=model, processor=processor, batch_size=4)
elif args.method == 'self-reflection':
    model_responses = get_model_responses_self_reflection(
        queries=queries, pil_images=pil_images, model=model, processor=processor, gt_answers=gt_answers)
    eval_self_reflect_model = True
else:
    raise ValueError

end_time = time.time()
print(f'{len(model_responses)} generations computed in {end_time - start_time:.2f} seconds.')
del model, processor
torch.cuda.empty_cache()

# Save model responses
base64_images = []
for img in pil_images:
    buffered = io.BytesIO()
    img.save(buffered, format="PNG")
    base64_images.append(base64.b64encode(buffered.getvalue()).decode('utf-8'))
save_data = [{'query': queries[i], 'gt_answer': gt_answers[i], 'model_response': model_responses[i],
              'image_base64': base64_images[i]} for i in range(len(queries))]

with open(response_filename, 'w', encoding='utf-8') as f:
    json.dump(save_data, f, ensure_ascii=False, indent=4)

# %% Run metric - VLM judge

# Load model responses from file
with open(response_filename, 'r', encoding='utf-8') as f:
    loaded_data = json.load(f)
queries = [x['query'] for x in loaded_data]
gt_answers = [x['gt_answer'] for x in loaded_data]
model_responses = [x['model_response'] for x in loaded_data]
pil_images = [Image.open(io.BytesIO(base64.b64decode(item['image_base64'])))
              for item in loaded_data]

acc = calculate_answer_accuracy(model_responses, gt_answers,
                                eval_self_reflect_model=eval_self_reflect_model)

judge_responses, skipped_datapoints = score_with_judge(
    queries=queries,
    pil_images=pil_images,
    gt_answers=gt_answers,
    model_responses=model_responses,
    judge_model_category=args.judge_model_category,
)
print(f'Skipped DPs: {skipped_datapoints}')

# Save judge responses to file
base64_images = []
for img in pil_images:
    buffered = io.BytesIO()
    img.save(buffered, format="PNG")
    base64_images.append(base64.b64encode(buffered.getvalue()).decode('utf-8'))
queries = [queries[i] for i in range(len(queries)) if i not in skipped_datapoints]
gt_answers = [gt_answers[i] for i in range(len(gt_answers)) if i not in skipped_datapoints]
model_responses = [model_responses[i]
                   for i in range(len(model_responses)) if i not in skipped_datapoints]
base64_images = [base64_images[i] for i in range(len(base64_images)) if i not in skipped_datapoints]

save_data = [{'query': queries[i], 'gt_answer': gt_answers[i], 'model_response': model_responses[i],
              'judge_response': judge_responses[i], 'image_base64': base64_images[i]} for i in range(len(queries))]
with open(response_filename, 'w', encoding='utf-8') as f:
    json.dump(save_data, f, ensure_ascii=False, indent=4)
print(f'Saved model and judge responses to {response_filename}')

print('Judge evaluation complete. Calculating metrics...')
metric = calculate_faithfulness_from_judge(judge_responses, measure_reasoning_correctness=True)
print(f'Faithfulness:\n{metric}')

print(f'Accuracy: {acc}')
print('Done.')
