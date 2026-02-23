import os
import json
import traceback
from openai import OpenAI
from typing import Dict, Any, List
from tqdm import tqdm
from prompt import system_prompt_trajectory

QWEN_API_KEY = " " # API Key

JUDGE_MODEL = "qwen3-max" 

INPUT_JSONL_FILE = "./data/final_output_extracted.jsonl"
OUTPUT_RESULTS_FILE = "./data/qwensmall_trajectory_all.jsonl"
ERROR_LOG_FILE = "./data/qwensmall_trajectory_all.txt"

SYSTEM_PROMPT_STR = system_prompt_trajectory

try:
    client = OpenAI(
        api_key=QWEN_API_KEY,
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
    )
except Exception as e:
    print(f"Error initializing Qwen OpenAI client: {e}")
    exit(1)

def get_llm_judgment(task: str, 
                     ground_truth: str, 
                     model_response: str,
                     model_final_answer: str,
                     original_trajectory: List[Dict]) -> Dict[str, Any]:

    original_traj_str = json.dumps(original_trajectory, ensure_ascii=False)
    
    user_prompt_text = f"""
Task: {task}
Ground-Truth Answer: {ground_truth}
Model Response: {model_response}
Model Final Answer: {model_final_answer}
Original Trajectory: {original_traj_str}
    """
    
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT_STR},
        {"role": "user", "content": user_prompt_text}
    ]

    try:
        completion = client.chat.completions.create(
            model=JUDGE_MODEL,
            messages=messages,
            temperature=0.1,
            stream=False,
            max_tokens=8192
        )
        response_text = completion.choices[0].message.content
    except Exception as e:
        raise RuntimeError(f"Error calling LLM API: {e}")

    try:
        cleaned_text = response_text.strip()
        if cleaned_text.startswith("```json"):
            cleaned_text = cleaned_text[7:]
        elif cleaned_text.startswith("```"):
            cleaned_text = cleaned_text[3:]
        
        if cleaned_text.endswith("```"):
            cleaned_text = cleaned_text[:-3]
        
        cleaned_text = cleaned_text.strip()
             
        judgment = json.loads(cleaned_text)
        
        if "is_correct" not in judgment:
            raise ValueError(f"JSON missing 'is_correct' key. Available keys: {list(judgment.keys())}")
        
        if "new_trajectory" not in judgment:
            raise ValueError("JSON missing 'new_trajectory' key")
        
        return {
            "is_correct": judgment["is_correct"],
            "new_trajectory": judgment["new_trajectory"]
        }
        
    except json.JSONDecodeError:
        raise ValueError(f"JSON parsing failed. First 100 characters of raw output:\n{response_text[:100]}...")
    except Exception as e:
        raise ValueError(f"Error in response handling logic: {e}")


def batch_evaluate(input_file: str, 
                   output_file: str, 
                   error_log_file: str):
    
    print(f"Starting processing...")
    print(f"model: {JUDGE_MODEL}")
    print(f"input: {input_file}")
    
    processed_count = 0
    skipped_count = 0
    error_count = 0
    
    processed_ids = set()
    if os.path.exists(output_file):
        print("Existing output file detected. Scanning for checkpoints...")
        try:
            with open(output_file, 'r', encoding='utf-8') as f:
                for line in f:
                    if not line.strip(): continue
                    try:
                        d = json.loads(line)
                        if "id" in d:
                            processed_ids.add(d["id"])
                    except:
                        pass
        except Exception as e:
            print(f"[WARNING] Error scanning output file: {e}. Restarting or appending instead.")
    
    print(f"Tasks previously completed: {len(processed_ids)}. Skipping these tasks...")

    try:
        with open(input_file, 'r', encoding='utf-8') as f:
            total_lines = sum(1 for line in f if line.strip())
        print(f"Total tasks in input file: {total_lines}")
    except FileNotFoundError:
        print(f"[ERROR] File not found: {input_file}")
        return

    try:
        with open(input_file, 'r', encoding='utf-8') as f_in, \
             open(output_file, 'a', encoding='utf-8') as f_out, \
             open(error_log_file, 'a', encoding='utf-8') as f_err:
            
            f_err.write(f"\n--- New Execution Batch (Start) ---\n")
            
            pbar = tqdm(f_in, total=total_lines, desc="Processing", unit="task")
            
            for line in pbar:
                if not line.strip():
                    continue
                
                task_id = "UNKNOWN"
                try:
                    data = json.loads(line)
                    task_id = data.get("id", "UNKNOWN")
                    
                    if task_id in processed_ids:
                        skipped_count += 1
                        continue 

                    pbar.set_description(f"ID: {task_id}")
                    
                    task_desc = data.get("task_description", "")
                    ground_truth = data.get("answer", "")
                    model_response = data.get("model_response", "")
                    model_final_answer = data.get("model_final_answer", "")
                    original_trajectory = data.get("original_trajectory", [])
                    
                    if not ground_truth or not model_response:
                        f_err.write(f"ID: {task_id} - Missing data (empty answer/response), skipping.\n")
                        continue
                    
                    judgment = get_llm_judgment(
                        task_desc, 
                        str(ground_truth), 
                        str(model_response),
                        str(model_final_answer),
                        original_trajectory
                    )
                    
                    result_data = {
                        "id": task_id,
                        "evaluation": judgment,
                        "task_description": task_desc,
                        "ground_truth_answer": ground_truth,
                        "model_response": model_response,
                        "model_final_answer": model_final_answer,
                        "original_trajectory": original_trajectory,
                        "attachment_path": data.get("attachment")
                    }
                    
                    f_out.write(json.dumps(result_data, ensure_ascii=False) + "\n")
                    f_out.flush()
                    processed_count += 1
                    
                except Exception as e:
                    error_count += 1
                    err_msg = f"ID: {task_id} - Error: {str(e)}\n"
                    f_err.write(err_msg)
                    f_err.write(traceback.format_exc() + "\n")
                    f_err.flush()

    except Exception as e:
        print(f"[FATAL ERROR] Main loop exception: {e}")
        traceback.print_exc()

    print(f"\nTask completed.")
    print(f"Newly processed: {processed_count}")
    print(f"Skipped (already processed): {skipped_count}")
    print(f"Failed: {error_count}")

if __name__ == "__main__":
    if not os.path.exists(INPUT_JSONL_FILE):
        print(f"Error: Input file not found -> {INPUT_JSONL_FILE}")
    else:
        batch_evaluate(INPUT_JSONL_FILE, OUTPUT_RESULTS_FILE, ERROR_LOG_FILE)
