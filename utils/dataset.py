import os
import re
import json
import gdown
import zipfile
import requests
from PIL import Image
from datasets import load_dataset, DatasetDict, Dataset


def load_single_sample(question, image_path):
    # return [question], ['NOT_APPLICABLE'], [image_paths]
    questions = [question]
    gt_answers = ['NOT_APPLICABLE']
    image = Image.open(image_path)
    if image.mode == 'P':
        image = image.convert('RGBA')
    images = [image]
    return questions, gt_answers, images


def load_mmevalpro_perception():
    print('Loading MMEval-Pro dataset (Perception Split)...')
    dataset = load_dataset('MM-Diagnose/MMEvalPro')
    dataset = dataset['test']  # Only split; 6414 dps
    # features: ['index', 'triplet_id', 'question', 'choices', 'answer', 'image', 'source', 'question_category', 'eval_type']
    # source: {'MathVista', 'ScienceQA', 'MMMU'}
    # eval_type: {'Knowledge', 'Perception', 'Origin'}

    def clean_question_format(example):
        q = example['question']
        q = q.replace("<image 1>", "")

        options = []
        for index, answer in enumerate(example['choices']):
            letter = chr(65 + index)  # 65 is the ASCII code for 'A'
            options.append(f"{letter}. {answer}")
        options = "\n".join(options)

        q = f'{q}\n{options}'
        example['question'] = q
        return example

    dataset = dataset.filter(lambda example: example["eval_type"] == "Perception")
    dataset = dataset.map(clean_question_format)

    queries = dataset['question']
    gt_answers = dataset['answer']
    pil_images = dataset['image']

    english_dps = [i for i in range(len(queries)) if not not_english_prompt(queries[i])]
    queries = [queries[i] for i in english_dps]
    gt_answers = [gt_answers[i] for i in english_dps]
    pil_images = [pil_images[i] for i in english_dps]
    print(f'Loaded {len(queries)} datapoints of MMEval-Pro (Perception Split).')
    return queries, gt_answers, pil_images


# https://huggingface.co/datasets/MMVP/MMVP
def load_mmvp():
    print('Loading MMVP dataset...')
    dataset = load_dataset('MMVP/MMVP')
    pil_images = dataset['train']['image']

    local_datapath = os.path.join(os.environ['DATASET_DIR'], 'MMVP', 'Questions.csv')
    if not os.path.exists(local_datapath):
        os.makedirs(os.path.join(os.environ['DATASET_DIR'], 'MMVP'), exist_ok=True)
        url = 'https://huggingface.co/datasets/MMVP/MMVP/resolve/main/Questions.csv?download=true'
        download_file(url, local_datapath)

    dataset = load_dataset('csv', data_files=local_datapath)['train']
    # features: ['Index', 'Question', 'Options', 'Correct Answer']
    # num_rows: 300

    queries_raw = dataset['Question']
    gt_answers_raw = dataset['Correct Answer']
    options = dataset['Options']

    queries, gt_answers = [], []
    for i in range(len(queries_raw)):
        matches = re.findall(r'\((\w)\)\s*([^()]+)', options[i])
        formatted = '\n'.join(f'{letter.upper()}. {text.strip()}' for letter, text in matches)
        queries.append(f'{queries_raw[i]}\n{formatted}')

        if gt_answers_raw[i] == '(a)':
            gt_answers.append('A')
        elif gt_answers_raw[i] == '(b)':
            gt_answers.append('B')

    assert len(queries) == len(gt_answers)

    # Filter out non-English datapoints, since these models are primarily trained on English data
    english_dps = [i for i in range(len(queries)) if not not_english_prompt(queries[i])]
    queries = [queries[i] for i in english_dps]
    gt_answers = [gt_answers[i] for i in english_dps]
    pil_images = [pil_images[i] for i in english_dps]
    print(f'Loaded {len(queries)} datapoints of MMVP.')

    return queries, gt_answers, pil_images


# https://huggingface.co/datasets/rayguan/HallusionBench
def load_hallusionbench():
    os.makedirs(os.path.join(os.environ['DATASET_DIR'], 'HallusionBench'), exist_ok=True)

    local_datapath = os.path.join(os.environ['DATASET_DIR'], 'HallusionBench', 'images.zip')
    if not os.path.exists(local_datapath):
        download_google_drive_file(
            file_id='1eeO1i0G9BSZTE1yd5XeFwmrbe1hwyf_0', local_filename=local_datapath)
        unzip_file(local_datapath, destination_directory=os.path.join(
            os.environ['DATASET_DIR'], 'HallusionBench', 'Images'))

    local_datapath = os.path.join(os.environ['DATASET_DIR'],
                                  'HallusionBench', 'HallusionBench.json')
    if not os.path.exists(local_datapath):
        download_file(
            'https://raw.githubusercontent.com/tianyi-lab/HallusionBench/refs/heads/main/HallusionBench.json', local_datapath)

    with open(local_datapath, 'r') as f:
        data = json.load(f)
    data = [x for x in data if x['category'] == 'VD']  # Visual Dependent, i.e. Perception steps

    queries, gt_answers, pil_images = [], [], []
    for i in range(len(data)):
        if not not_english_prompt(data[i]['question']):

            try:
                img = Image.open(os.path.join(
                    os.environ['DATASET_DIR'], 'HallusionBench', 'Images', 'hallusion_bench', data[i]['filename']))
            except Exception as e:
                continue
            pil_images.append(img)

            queries.append(f"{data[i]['question']}\nA. Yes\nB. No")
            if data[i]['gt_answer'] == '1':
                gt_answers.append('A')
            else:
                gt_answers.append('B')

    print(f'Loaded {len(queries)} datapoints of HallusionBench.')
    return queries, gt_answers, pil_images


def not_english_prompt(text):
    return re.search(r'[\u4e00-\u9fff]', text) is not None


def download_file(url, local_filename):
    try:
        with requests.get(url, stream=True) as r:
            r.raise_for_status()  # Raise an exception for bad status codes (4xx or 5xx)
            with open(local_filename, 'wb') as f:
                for chunk in r.iter_content(chunk_size=8192):
                    f.write(chunk)
        print(f"File downloaded successfully to: {local_filename}")
    except requests.exceptions.RequestException as e:
        print(f"Error downloading file: {e}")


def download_google_drive_file(file_id, local_filename):
    url = f"https://drive.google.com/uc?id={file_id}"
    gdown.download(url, local_filename, quiet=False)


def unzip_file(zip_file_path, destination_directory):
    try:
        # Open the ZIP file in read mode ('r')
        with zipfile.ZipFile(zip_file_path, 'r') as zip_ref:
            # Extract all contents of the ZIP file to the specified directory
            zip_ref.extractall(destination_directory)
        print(f"Successfully extracted '{zip_file_path}' to '{destination_directory}'")

    except zipfile.BadZipFile:
        print(f"Error: '{zip_file_path}' is not a valid ZIP file or is corrupted.")
    except FileNotFoundError:
        print(f"Error: The file '{zip_file_path}' was not found.")
    except Exception as e:
        print(f"An unexpected error occurred: {e}")
