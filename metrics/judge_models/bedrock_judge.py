import os
import time
import json
import boto3
import random
import string
from pathlib import Path
from urllib.parse import urlparse
from botocore.config import Config
from botocore.client import BaseClient
from typing import Optional, Tuple, Union
from metrics.utils_judge import convert_pil_to_bytes64
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED


# Hyperparams
MAX_TOKENS = 1500
# "us.anthropic.claude-3-7-sonnet-20250219-v1:0" "anthropic.claude-3-5-sonnet-20241022-v2:0" "anthropic.claude-3-haiku-20240307-v1:0"
BEDROCK_MODEL = os.environ["BEDROCK_MODEL"]
BEDROCK_REGION = os.environ["BEDROCK_REGION"]
ANTHROPIC_VERSION = os.environ["ANTHROPIC_VERSION"]


def process_datapoint_for_bedrock(instruction, pil_image=None):
    if pil_image is None:
        user_content = [{"type": "text", "text": instruction}]
    else:
        encoded_image = convert_pil_to_bytes64(pil_image)
        user_content = [
            {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": encoded_image}},
            {"type": "text", "text": instruction}
        ]

    conversation_history = [{"role": "user", "content": user_content}]
    return conversation_history


def invoke_bedrock_judge(instruction, pil_image=None, use_claude4=False):
    if use_claude4:
        model_id = "us.anthropic.claude-sonnet-4-20250514-v1:0"
    else:
        model_id = BEDROCK_MODEL

    client = boto3.client(
        service_name='bedrock-runtime',
        region_name=BEDROCK_REGION  # Change to your region
    )

    messages = process_datapoint_for_bedrock(instruction, pil_image=pil_image)
    request_body = {
        "anthropic_version": ANTHROPIC_VERSION,
        "max_tokens": MAX_TOKENS,
        "messages": messages
    }

    request_body = json.dumps(request_body)

    response = client.invoke_model(
        modelId=model_id,
        body=request_body
    )

    response_body = json.loads(response['body'].read().decode('utf-8'))
    answer = response_body['content'][0]['text']

    return answer
