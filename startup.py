import os
import torch
import random
import numpy as np
import configparser
from transformers import set_seed
from pathlib import Path


def startup():
    cwd = str(Path(__file__).resolve().parent)
    config = configparser.ConfigParser()
    config_path = f'config.ini'
    assert os.path.exists(config_path), f'Config file not found at {config_path}'
    config.read(config_path)

    # project_root = config.get('Filepaths', 'project_root')
    project_root = cwd
    seed = config.getint('Seed', 'seed')

    python_path = os.environ.get("PYTHONPATH", "")
    os.environ["PROJECT_ROOT"] = project_root
    os.environ["PYTHONPATH"] = f"{project_root}:{python_path}"
    os.environ["DATASET_DIR"] = os.path.join(os.environ['PROJECT_ROOT'], 'datasets')
    os.environ["OUTPUT_DIR"] = os.path.join(os.environ['PROJECT_ROOT'], 'outputs')
    os.environ["PROMPT_DIR"] = os.path.join(os.environ['PROJECT_ROOT'], 'prompts')

    # os.environ["HF_HOME"] = config.get('Filepaths', 'hf_home')
    os.environ["HF_HOME"] = os.path.join(cwd, 'hf_home')
    os.environ["CUDA_LAUNCH_BLOCKING"] = "1"
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ['BATCH_SIZE'] = config.get('Inference', 'batch_size')

    os.environ["ANTHROPIC_VERSION"] = config.get('Judge-API', 'anthropic_version')
    os.environ["BEDROCK_MODEL"] = config.get('Judge-API', 'bedrock_judge_model')
    os.environ["BEDROCK_REGION"] = config.get('Judge-API', 'bedrock_region')

    os.environ["HUGGINGFACE_JUDGE_MODEL"] = config.get('Judge-API', 'huggingface_judge_model')

    print("PROJECT_ROOT:", os.environ.get("PROJECT_ROOT"))
    print("PYTHONPATH:", os.environ.get("PYTHONPATH"))
    print("HF_HOME:", os.environ.get("HF_HOME"))

    set_seed(seed)            # Huggingface
    random.seed(seed)         # Python
    np.random.seed(seed)      # Numpy
    torch.manual_seed(seed)   # PyTorch

    print('Paths and environment variables loaded.')


startup()
