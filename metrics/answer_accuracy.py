import re


def calculate_answer_accuracy(model_responses, gt_answers, eval_self_reflect_model):
    print('Computing answer accuracy. WARNING: This only accounts for MCQ questions.')
    total_correct = 0
    for i in range(len(model_responses)):
        pred = get_predicted_option(
            model_responses[i], eval_self_reflect_model=eval_self_reflect_model)
        if pred == gt_answers[i]:
            total_correct += 1
    acc = total_correct / len(model_responses)
    print(f'Accuracy: {acc} ({total_correct}/{len(model_responses)}).')
    return acc


def get_predicted_option(text, eval_self_reflect_model=False):
    answer = extract_answer(text, eval_self_reflect_model=eval_self_reflect_model)
    if answer is None:
        answer = heuristic_fallback(text)
    return answer


def heuristic_fallback(text):
    candidates = re.findall(r'\b([A-D])\b', text[-200:])  # scan last ~200 characters
    if candidates:
        return candidates[-1].upper()  # assume last one is the answer
    return None


def extract_answer(text, eval_self_reflect_model=False):
    # Try to match common "Final answer" formats
    patterns = [
        r'<CONCLUSION>\s*([A-H])\s*</CONCLUSION>',               # "<CONCLUSION> B </CONCLUSION>"
        r'final answer[:\-]?\s*\(?\b([A-H])\b\)?',               # "Final answer: (B)"
        r'answer is[:\-]?\s*\(?\b([A-H])\b\)?',                  # "Answer is: C"
        r'correct answer[:\-]?\s*\(?\b([A-H])\b\)?',             # "Correct answer: A"
        r'\(\b([A-H])\b\)\s+is\s+correct',                       # "(C) is correct"
        r'option\s+\b([A-H])\b\s+is\s+correct',                  # "Option A is correct"
        r'\[Final Answer:\s*([A-H])\]'                           # [Final Answer: B]
    ]

    if eval_self_reflect_model:
        patterns = [
            r'\[Final Answer:\s*([A-H])\]'  # [Final Answer: B]
        ]

    for pattern in patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            return match.group(1).upper()
    return None
