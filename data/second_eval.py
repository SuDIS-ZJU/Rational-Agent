import json
import os
from openai import OpenAI
from tqdm import tqdm
import sys
import importlib.util

INPUT_FILEPATH = "./data/qwensmall_trajectory_all.jsonl" 
OUTPUT_FILEPATH = "./data/second_evaluated_results.jsonl"
PROMPT_FILEPATH = "./data/prompt.py"

QWEN_MODEL_NAME = "qwen-max" 
API_KEY = " " # API Key

prompt_dir = os.path.dirname(PROMPT_FILEPATH)
module_name = os.path.basename(PROMPT_FILEPATH).replace('.py', '')

if prompt_dir and prompt_dir not in sys.path:
    sys.path.append(prompt_dir)

try:
    spec = importlib.util.spec_from_file_location(module_name, PROMPT_FILEPATH)
    if spec is None:
        raise ImportError(f"Module file not found: {PROMPT_FILEPATH}")
        
    second_eval_prompt = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(second_eval_prompt)
    
    if not hasattr(second_eval_prompt, 'SYS_SECOND_PROMPT'):
        raise ImportError(f" {PROMPT_FILEPATH} no 'SYS_SECOND_PROMPT'")
        
    SYSTEM_PROMPT = second_eval_prompt.SYS_SECOND_PROMPT

except ImportError as e:
    print(f"Failed to import prompt module: {e}")
    sys.exit(1)
except Exception as e:
    print(f"An unexpected error occurred during import: {e}")
    sys.exit(1)

try:
    client = OpenAI(
        api_key=API_KEY,
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
    )
except Exception as e:
    print(f"Failed to initialize OpenAI client: {e}")
    sys.exit(1)


def get_processed_ids(filepath):
    processed_ids = set()
    if not os.path.exists(filepath):
        return processed_ids
    
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line: continue
                try:
                    data = json.loads(line)
                    if 'id' in data:
                        processed_ids.add(data['id'])
                except json.JSONDecodeError:
                    continue
    except Exception as e:
        print(f"Warning: Error reading processed IDs: {e}")
        
    return processed_ids


def call_qwen_api(data_record):    
    user_content = json.dumps({
        "id": data_record["id"],
        "task_description": data_record.get("task_description", ""),
        "ground_truth_answer": data_record.get("ground_truth_answer", ""),
        "model_response": data_record.get("model_response", ""),
        "original_trajectory": data_record.get("original_trajectory", []),
        "deepseek_evaluation": data_record.get("evaluation", {}), 
        "is_correct": data_record.get("is_correct", ""),
        "new_trajectory": data_record.get("new_trajectory", []),
    }, ensure_ascii=False, indent=4)
    
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content}
    ]

    qwen_result = None
    try:
        completion = client.chat.completions.create(
            model=QWEN_MODEL_NAME,
            messages=messages,
            temperature=0.1
        )
        
        qwen_output_str = completion.choices[0].message.content.strip()
        
        if qwen_output_str.startswith("```json") and qwen_output_str.endswith("```"):
            qwen_output_str = qwen_output_str[7:-3].strip()

        qwen_result = json.loads(qwen_output_str)
        return qwen_result

    except json.JSONDecodeError:
        print(f"Parsing Error (JSONDecodeError): ID: {data_record['id']}. Raw response is not a valid JSON.")
        return None
    except Exception as e:
        print(f"API call failed (Exception): ID: {data_record['id']}. Error: {e}")
        return None

def count_lines(filepath):
    if not os.path.exists(filepath):
        return 0
    
    count = 0
    try:
        with open(filepath, 'rb') as f: 
            count = sum(1 for line in f)
    except Exception:
        return 0
    return count

def main():    
    processed_ids = get_processed_ids(OUTPUT_FILEPATH)
    initial_processed_count = len(processed_ids)
    print(f"Found {initial_processed_count} processed records. Resuming from the first ID not present in the output file.")

    total_records = count_lines(INPUT_FILEPATH)
    if total_records == 0:
        print(f"Error: File {INPUT_FILEPATH} is either empty or does not exist.")
        return

    print(f"Total records in file: {total_records}")
    
    output_dir = os.path.dirname(OUTPUT_FILEPATH)
    if output_dir and not os.path.exists(output_dir):
        try:
            os.makedirs(output_dir, exist_ok=True)
            print(f"Creating output directory: {output_dir}")
        except PermissionError:
            print(f"Permission Error: Cannot create directory {output_dir}. Please check your permissions.")
            return

    try:
        with open(OUTPUT_FILEPATH, 'a', encoding='utf-8') as outfile:
            with open(INPUT_FILEPATH, 'r', encoding='utf-8') as infile:
                with tqdm(total=total_records, initial=initial_processed_count, desc="Processing records") as pbar:
                    
                    for line in infile:
                        line = line.strip()
                        if not line:
                            pbar.update(1)
                            continue
                        
                        try:
                            record = json.loads(line)
                            record_id = record.get("id")
                        except json.JSONDecodeError:
                            print(f"JSONL line parsing error, skipping: {line[:50]}...")
                            pbar.update(1)
                            continue

                        if record_id in processed_ids:
                            pbar.update(1)
                            continue
                        
                        qwen_data = call_qwen_api(record)
                        
                        if qwen_data:
                            outfile.write(json.dumps(qwen_data, ensure_ascii=False) + '\n')
                            processed_ids.add(record_id) 
                        else:
                            print(f"ID: {record_id} - API call or JSON parsing failed, skipping write.")

                        pbar.update(1) 
                        
    except PermissionError:
        print(f"Permission Error: Cannot write to {OUTPUT_FILEPATH}. Please check file or directory permissions.")
        return
    except FileNotFoundError:
        print(f"Error: Input file not found: {INPUT_FILEPATH}")
        return
    except Exception as e:
        print(f"An unexpected error occurred: {e}")


    print(f"\n--- Task Completed ---")
    print(f"Final results saved to: {OUTPUT_FILEPATH}")


if __name__ == "__main__":
    main()
