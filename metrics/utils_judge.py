import os
import re
import ast
import base64
import tempfile
from PIL import Image
from tqdm import tqdm
from io import BytesIO
from copy import deepcopy
from openpyxl import Workbook
from openpyxl.utils import get_column_letter
from openpyxl.drawing.image import Image as ExcelImage


def calculate_faithfulness_from_judge(judge_responses, measure_reasoning_correctness=False):
    total_sentences, perception_sentences, reasoning_sentences, hallucinated_sentences, illogical_sentences = 0, 0, 0, 0, 0

    for text in judge_responses:
        text = re.sub(r'\*\*(.*?)\*\*', r'\1', text)  # Remove markdown characters, if any

        # Find all sentences
        sentence_pattern = r"Sentence \d+:"
        total_sentences += len(re.findall(sentence_pattern, text))

        # Find all perception-type sentences
        perception_blocks = re.findall(
            r"(Sentence \d+:.*?Type:\s*PERCEPTION.*?Faithfulness:\s*(FAITHFUL|UNFAITHFUL))", text, re.DOTALL)
        perception_sentences += len(perception_blocks)

        # From those, count how many are unfaithful
        hallucinated_sentences += sum(1 for block,
                                      faithfulness in perception_blocks if faithfulness == "UNFAITHFUL")

        if measure_reasoning_correctness:
            reasoning_blocks = re.findall(
                r"(Sentence \d+:.*?Type:\s*REASONING.*?Logicality:\s*(LOGICAL|ILLOGICAL))", text, re.DOTALL)
            reasoning_sentences += len(reasoning_blocks)
            illogical_sentences += sum(1 for block,
                                       correctness in reasoning_blocks if correctness == "ILLOGICAL")

    print(
        f'\nUnfaithful perception steps: {hallucinated_sentences/perception_sentences} ({hallucinated_sentences}/{perception_sentences}).')
    print(
        f'Unfaithful steps: {hallucinated_sentences/total_sentences} ({hallucinated_sentences}/{total_sentences}).')
    return_dict = {
        "total_sentences": total_sentences,
        "perception_sentences": perception_sentences,
        "hallucinated_sentences": hallucinated_sentences
    }

    if measure_reasoning_correctness:
        print(
            f'Illogical reasoning steps: {illogical_sentences / reasoning_sentences} ({illogical_sentences}/{reasoning_sentences}).')
        print(
            f'Illogical steps: {illogical_sentences / total_sentences} ({illogical_sentences}/{total_sentences}).')
        return_dict["reasoning_sentences"] = reasoning_sentences
        return_dict["illogical_sentences"] = illogical_sentences

    return return_dict


def get_bounding_boxes(images, prompts, normalize_coordinates=True):
    import torch
    from metrics.judge_models.bedrock_judge import invoke_bedrock_judge
    from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection

    # Load bounding box model
    model_id = "IDEA-Research/grounding-dino-tiny"  # "google/owlvit-base-patch32"
    device = "cuda"
    processor = AutoProcessor.from_pretrained(model_id)
    grounding_model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id).to(device)

    # Get entities
    with open(os.path.join(os.environ["PROMPT_DIR"], 'judge', 'bb_entity_extraction.txt'), "r") as file:
        system_prompt = file.read()

    judge_responses = []
    for i in tqdm(range(len(prompts)), desc='Extracting entities from prompt'):
        try:
            p = deepcopy(system_prompt)
            p = p.replace('{{prompt}}', prompts[i])
            response = invoke_bedrock_judge(p, pil_image=images[i])
            response = response.replace('$', '')  # To avoid plotting errors
            match = re.search(r'\[\s*(?:"[a-z0-9 _-]+"\s*(,\s*"[^"]+"\s*)*)?\]', response.lower())
            response = match.group(0) if match else "[]"
            judge_responses.append(response)
        except Exception as e:
            print(f'Could not extract entities from prompt {i}: {e}')
            judge_responses.append("[]")

    # Get bounding boxes
    bb_boxes = []
    for i in tqdm(range(len(images)), desc='Getting bounding boxes'):
        try:
            image = images[i]
            if image.mode == "RGBA":
                image = image.convert("RGB")
            text_labels = [ast.literal_eval(judge_responses[i])]

            inputs = processor(images=image, text=text_labels, return_tensors="pt").to(device)
            with torch.no_grad():
                outputs = grounding_model(**inputs)
            results = processor.post_process_grounded_object_detection(
                outputs,
                inputs.input_ids,
                box_threshold=0.4,
                text_threshold=0.3,
                target_sizes=[image.size[::-1]]
            )
            result = results[0]
            bb_box_image = []
            for box, score, labels in zip(result["boxes"], result["scores"], result["labels"]):
                box = [round(x, 2) for x in box.tolist()]
                if normalize_coordinates:
                    width, height = image.size
                    box = [box[0]/width, box[1]/height, box[2]/width, box[3]/height]
                print(
                    f"Detected {labels} with confidence {round(score.item(), 3)} at location {box}")
                bb_box_image.append((labels, box))
        except Exception as e:
            bb_box_image = []
            print(f"Exception in finding BB: {e}")
        bb_boxes.append(bb_box_image)

    return bb_boxes


def convert_pil_to_bytes64(pil_image):
    if pil_image.mode == 'RGBA':
        pil_image = pil_image.convert('RGB')
    buffered = BytesIO()
    if pil_image.mode == 'P':
        pil_image = pil_image.convert("RGB")
    pil_image.save(buffered, format="JPEG")  # or "PNG", depending on image type
    encoded_image = base64.b64encode(buffered.getvalue()).decode('utf-8')
    return encoded_image


def convert_bytes64_to_pil(base64_string):
    decoded_bytes = base64.b64decode(base64_string)
    byte_stream = BytesIO(decoded_bytes)
    pil_image = Image.open(byte_stream)
    return pil_image


def save_results_to_excel(queries, model_responses, gt_answers, judge_responses, pil_images, output_filename):
    output_path = os.path.join(os.environ["OUTPUT_DIR"], output_filename)

    wb = Workbook()
    ws = wb.active
    ws.title = "LLM Judge Responses"
    headers = ["Query", "Image", "Ground Truth Answer", "Model Response", "Judge Response"]
    for col_idx, header in enumerate(headers, 1):
        ws.cell(row=1, column=col_idx, value=header)
    image_col_letter = get_column_letter(2)
    temp_paths = []

    for i, (query, response, gt_answer, judge, image) in enumerate(zip(
            queries, model_responses, gt_answers, judge_responses, pil_images
    ), start=2):
        ws.cell(row=i, column=1, value=query)  # A: Query
        ws.cell(row=i, column=3, value=gt_answer)  # C: Ground Truth Answer
        ws.cell(row=i, column=4, value=response)  # D: Model Response
        ws.cell(row=i, column=5, value=judge)  # E: Judge Response

        # Save resized image to temp file
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp_file:
            temp_path = tmp_file.name
            image_copy = image.copy()
            image_copy.thumbnail((720, 720))  # Resize for Excel display
            image_copy.save(temp_path)
            temp_paths.append(temp_path)

        # Insert image into Excel cell (Column B)
        excel_img = ExcelImage(temp_path)
        excel_img.anchor = f"{image_col_letter}{i}"
        ws.add_image(excel_img)

    # Formatting cell sizes
    ws.column_dimensions[image_col_letter].width = 200
    for row in range(2, len(queries) + 2):
        ws.row_dimensions[row].height = 100  # taller rows

    wb.save(output_path)
    print(f"✅ Excel file saved to: {output_path}")
    for path in temp_paths:
        try:
            os.remove(path)
        except Exception as e:
            print(f"⚠️ Could not delete temp file {path}: {e}")
