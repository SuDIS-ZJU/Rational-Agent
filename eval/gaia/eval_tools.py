import json
import argparse
import os
import re
import base64
import mimetypes
from openai import OpenAI
from tqdm import tqdm

API_KEY = " " # API Key
BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"

MODEL_NAME = "qwen3-vl-plus" 

client = OpenAI(
    api_key=API_KEY,
    base_url=BASE_URL,
)

def encode_image_to_base64(image_path):
    image_path = image_path.strip().strip('"').strip("'")
    
    if not os.path.exists(image_path):
        return None
    
    mime_type, _ = mimetypes.guess_type(image_path)
    if not mime_type:
        mime_type = "image/jpeg"
        
    try:
        with open(image_path, "rb") as image_file:
            base64_str = base64.b64encode(image_file.read()).decode('utf-8')
            return f"data:{mime_type};base64,{base64_str}"
    except Exception as e:
        print(f"Error encoding image {image_path}: {e}")
        return None

def parse_text_and_images(raw_text):
    if not raw_text:
        return "", []

    image_paths = []
    clean_text = raw_text

    attachment_pattern = r"Attachment:\s*([^\n]+)"
    matches = re.findall(attachment_pattern, raw_text)
    
    if matches:
        image_paths = [m.strip() for m in matches]
        clean_text = re.sub(attachment_pattern, "", raw_text).strip()
    
    return clean_text, image_paths

def is_valid_ground_truth(gt_data):
    if not gt_data:
        return False  
    whitelist = gt_data.get("whitelist", [])
    if not whitelist:
        return False
    try:
        flat_list = [str(item).strip() for sublist in whitelist for item in sublist]
        if all(x == "?" for x in flat_list):
            return False
    except:
        return False
    return True

def extract_data_from_json(json_data):
    raw_question = ""
    answer = json_data.get("final_answer", "")
    ground_truth = json_data.get("ground_truth", None)
    
    conversations = json_data.get("conversations", [])
    for msg in conversations:
        role = msg.get("role", "")
        if "user" in role.lower():
            content = msg.get("content", [])
            if isinstance(content, list):
                text_parts = [item['text'] for item in content if item.get('type') == 'text']
                if text_parts:
                    raw_question = "\n".join(text_parts)
                    break
            elif isinstance(content, str):
                raw_question = content
                break
    
    question_text, image_paths = parse_text_and_images(raw_question)
    return question_text, image_paths, answer, ground_truth

def evaluate_hybrid(question_text, image_paths, model_answer, ground_truth):
    has_valid_gt = is_valid_ground_truth(ground_truth)

    if has_valid_gt:
        SYSTEM_PROMPT = """You are a strict and impartial examiner. Your task is to evaluate whether the [Model Answer] is semantically consistent with the [Ground Truth].

I will provide you with three inputs: [Ground Truth]: ... [Model Answer]: ...

Evaluation Criteria:

Whitelist/List: If the Ground Truth is a list or contains a 'whitelist', the Model Answer must contain the core essence or key information of the required items.

Blacklist: If a 'blacklist' is present, the Model Answer must not contain any content from the blacklist.

Normalization: Ignore differences in capitalization, punctuation, and unit formatting (e.g., treat "100m" and "100 meters" as identical).

Semantic Equivalence: Focus on the meaning. Exact word-for-word matching is not required; as long as the meaning is correct, it passes.

Output Format: Please output only one word as the result:

If it does not match, output "Incorrect".

If it matches, output "Correct".
"""
        
        text_prompt = f"""
 [Ground Truth]: {json.dumps(ground_truth, ensure_ascii=False)}
 [Model Answer]: {model_answer}
"""
    else:
        SYSTEM_PROMPT = """You are an expert, unbiased evaluator. Your task is to assess the factual accuracy and relevance of the [Model Answer] based on the [User Question] and any provided [Images].

Since no ground truth is provided, you must rely on your comprehensive domain knowledge and the visual evidence.

I will provide you with three inputs: [Question]:... [Model Answer]: ...

Evaluation Criteria:

Accuracy: Is the answer factually correct?

Output format: You must output ONLY one word: 'Correct' or 'Incorrect'. Do not provide any explanation or punctuation.
"""
        
        text_prompt = f"""
  [Question]: {question_text}
  [Model Answer]: {model_answer}
"""

    user_content = []
    
    valid_images_count = 0
    for path in image_paths:
        base64_img = encode_image_to_base64(path)
        if base64_img:
            user_content.append({
                "type": "image_url", 
                "image_url": {"url": base64_img}
            })
            valid_images_count += 1
        else:
            text_prompt += f"\n(Note: Failed to load image {path}. Please judge based on text only.)"

    user_content.append({"type": "text", "text": text_prompt})

    try:
        completion = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {'role': 'system', 'content': SYSTEM_PROMPT},
                {'role': 'user', 'content': user_content}
            ],
            temperature=0.0,
        )
        result = completion.choices[0].message.content.strip()
        is_pass = "Correct" in result and "Incorrect" not in result
        
        mode_str = "Reference-Based" if has_valid_gt else "Knowledge-Based"
        return is_pass, result, mode_str, valid_images_count
            
    except Exception as e:
        print(f"API Error: {e}")
        return False, f"Error: {str(e)}", "Error", 0

parser = argparse.ArgumentParser()
parser.add_argument("--folder", default="./eval/gaia_output/output_20260117_2059_checkpoint-712_adaptive_static")
parser.add_argument("--output_log", default="./eval/gaia/evaluation_details.json")

args = parser.parse_args()

if not os.path.exists(args.folder):
    print(f"Error: Folder {args.folder} does not exist.")
    exit()

print(f"Scanning directory: {args.folder} ...")
all_json_files = []

for root, dirs, files in os.walk(args.folder):
    dirs.sort()
    for file in files:
        if file.endswith(".json"):
            if file == os.path.basename(args.output_log):
                continue

            full_path = os.path.join(root, file)
            all_json_files.append(full_path)

print(f"Found {len(all_json_files)} JSON files in total.")
print(f"Using Model: {MODEL_NAME}")

total_valid = 0
correct_count = 0
valid_records = []

for file_path in tqdm(all_json_files, desc="Evaluating"):
    try:
        with open(file_path, "r", encoding='utf-8') as f:
            dataset = json.load(f)
    except:
        continue

    q_text, img_paths, raw_answer, gt_data = extract_data_from_json(dataset)

    if not q_text and not raw_answer:
        continue

    is_correct, reason, eval_mode, img_count = evaluate_hybrid(
        question_text=q_text, 
        image_paths=img_paths, 
        model_answer=raw_answer,
        ground_truth=gt_data
    )

    if is_correct:
        correct_count += 1
    
    total_valid += 1

    valid_records.append({
        "file_path": file_path,
        "folder_name": os.path.basename(os.path.dirname(file_path)),
        "question_snippet": q_text[:50],
        "image_count": img_count,
        "eval_mode": eval_mode,
        "is_correct": is_correct,
        "model_answer": raw_answer,
        "judge_reason": reason
    })

accuracy = round(correct_count / total_valid, 4) * 100 if total_valid > 0 else 0.0

print("-" * 30)
print(f"Root Folder: {args.folder}")
print(f"Total Files Evaluated: {total_valid}")
print(f"Correct: {correct_count}")
print(f"Accuracy: {accuracy}%")
print("-" * 30)

with open(args.output_log, "w", encoding='utf-8') as f:
    json.dump(valid_records, f, indent=4, ensure_ascii=False)
print(f"Saved detailed logs to {args.output_log}")