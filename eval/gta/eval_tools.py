import json
import argparse
import os
from openai import OpenAI
from tqdm import tqdm

API_KEY = " "  # API Key
BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
MODEL_NAME = "qwen3-vl-plus" # "qwen-max"

client = OpenAI(
    api_key=API_KEY,
    base_url=BASE_URL,
)

def extract_answer_content(raw_text):
    if raw_text is None:
        return ""
    
    text = str(raw_text)
    marker = "Final Answer:"
    
    if marker in text:
        return text.split(marker)[-1].strip()
    else:
        return text

def evaluate_with_qwen(ground_truth, model_answer):
    if model_answer is None or str(model_answer).strip() == "":
        return False
    SYSTEM_PROMPT = """You are a strict and impartial examiner. Your task is to evaluate whether the [Model Answer] is semantically consistent with the [Ground Truth].

I will provide you with two inputs: [Ground Truth]: ... [Model Answer]: ...

Evaluation Criteria:

Whitelist/List: If the Ground Truth is a list or contains a 'whitelist', the Model Answer must contain the core essence or key information of the required items.

Blacklist: If a 'blacklist' is present, the Model Answer must not contain any content from the blacklist.

Normalization: Ignore differences in capitalization, punctuation, and unit formatting (e.g., treat "100m" and "100 meters" as identical).

Semantic Equivalence: Focus on the meaning. Exact word-for-word matching is not required; as long as the meaning is correct, it passes.

Output Format: Please output only one word as the result:

If it does not match, output "Incorrect".

If it matches, output "Correct".
"""

    prompt = f"""
【Ground Truth】: 
{json.dumps(ground_truth, ensure_ascii=False)}
【Model Answer】: 
{model_answer}
"""

    try:
        completion = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {'role': 'system', 'content': SYSTEM_PROMPT},
                {'role': 'user', 'content': prompt}
            ],
            temperature=0.0,
        )
        result = completion.choices[0].message.content.strip()

        if "Correct" in result and "Incorrect" not in result:
            return True
        else:
            return False
            
    except Exception as e:
        print(f"API call failed: {e}")
        return False

parser = argparse.ArgumentParser()
parser.add_argument("--folder", default="./eval/gta_output/Qwen2.5-VL-3B-Instruct")
parser.add_argument("--output_log", default="./eval/gta/evaluation_details.json", help="Path to save detailed evaluation results.")

args = parser.parse_args()

if not os.path.exists(args.folder):
    print(f"Error: Folder {args.folder} does not exist.")
    exit()

all_items = os.listdir(args.folder)
subfolders = sorted([item for item in all_items if os.path.isdir(os.path.join(args.folder, item))])
print(f"Total subfolders found: {len(subfolders)}") 

total_valid = 0
correct_count = 0
all_samples_count = len(subfolders) 

valid_records = []

for subfolder in tqdm(subfolders, desc="Evaluating"):
    data_path = os.path.join(args.folder, subfolder, "agent_memory.json")

    if not os.path.exists(data_path):
        continue

    try:
        with open(data_path, "r") as f:
            dataset = json.load(f)
    except Exception as e:
        continue

    gt = dataset.get("ground_truth")
    raw_answer = dataset.get("final_answer")

    if gt is None:
        continue

    processed_answer = extract_answer_content(raw_answer)

    is_correct = evaluate_with_qwen(ground_truth=gt, model_answer=processed_answer)

    if is_correct:
        correct_count += 1
    
    total_valid += 1
    
    valid_records.append({
        "id": subfolder,
        "ground_truth": gt,
        "raw_answer": raw_answer,
        "processed_answer": processed_answer,
        "is_correct": is_correct,
        "file_path": data_path
    })

if total_valid > 0:
    accuracy_valid = round(correct_count / total_valid, 4) * 100
else:
    accuracy_valid = 0.0

if all_samples_count > 0:
    accuracy_all = round(correct_count / all_samples_count, 4) * 100
else:
    accuracy_all = 0.0
    
print("-" * 30)
print(f"Folder: {args.folder}")
print(f"Valid Samples: {total_valid}")
print(f"Correct Samples: {correct_count}")
print(f"Total Folders: {all_samples_count}")
print(f"Accuracy (valid): {accuracy_valid}%")
print(f"Accuracy (all): {accuracy_all}%")

try:
    with open(args.output_log, "w", encoding='utf-8') as f:
        json.dump(valid_records, f, indent=4, ensure_ascii=False)
    print(f"\nDetailed evaluation log saved to: {args.output_log}")
except Exception as e:
    print(f"\nFailed to save log: {e}")
