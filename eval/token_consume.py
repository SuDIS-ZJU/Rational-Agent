import os
import json

def sum_task_tokens(base_directory):
    total_tokens_sum = 0
    processed_files_count = 0

    if not os.path.exists(base_directory):
        print(f"Error: Directory not found: {base_directory}")
        return

    print(f"Scanning directory: {base_directory} ...")

    for root, dirs, files in os.walk(base_directory):
        for file in files:
            if file == 'agent_memory.json':
                file_path = os.path.join(root, file)
                
                try:
                    with open(file_path, 'r', encoding='utf-8') as f:
                        data = json.load(f)

                        tokens = data.get('task_total_tokens')
                        if tokens is None:
                            tokens = 0

                        if isinstance(tokens, (int, float)):
                            total_tokens_sum += tokens
                            processed_files_count += 1
                        else:
                            print(f"Warning: Non-numeric 'task_total_tokens' found in {file_path}: {tokens}")

                except json.JSONDecodeError:
                    print(f"Error: Failed to parse JSON file: {file_path}")
                except Exception as e:
                    print(f"Error: Failed to read file {file_path}: {e}")

    print("-" * 30)
    print(f"Scan complete.")
    print(f"Total files processed: {processed_files_count}")
    print(f"Total 'task_total_tokens': {total_tokens_sum}")

if __name__ == "__main__":
    target_path = './eval/gta_output/Qwen2.5-VL-3B-Instruct/'
    
    sum_task_tokens(target_path)
