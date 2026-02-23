import json
import os
import re
import random

FILE_SFT = "./data/router/qwensmall_sft_4_dataset_reordered.json"
FILE_TRAJECTORY = "./data/router/qwensmall_trajectory_all.jsonl"
BASE_IMAGE_PATH = "./data/MAT/"
OUTPUT_JSON = "./data/router/router_qwensmall.json"
OUTPUT_MISSING_IDS = "./data/router/missing_ids.txt"
OUTPUT_DUPLICATES = "./data/router/duplicate_details.txt"

def load_jsonl_map(file_path):
    id_map = {}
    print(f"Loading trajectory file: {os.path.basename(file_path)} ...")
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                item = json.loads(line)
                if 'id' in item and 'evaluation' in item:
                    if item['evaluation'] and 'is_correct' in item['evaluation']:
                        id_map[item['id']] = item['evaluation']['is_correct']
    except FileNotFoundError:
        print(f"Error: File not found: {file_path}")
    print(f"Trajectory file loaded. Total records: {len(id_map)}.")
    return id_map

def extract_image_paths(text):
    pattern = r"Attachment:\s*(.+?)(?:\n|$)"
    match = re.search(pattern, text)
    paths = []
    if match:
        content = match.group(1)
        raw_paths = content.split(';')
        for p in raw_paths:
            p = p.strip()
            if p:
                paths.append(p)
    return paths

def process_data():
    traj_map = load_jsonl_map(FILE_TRAJECTORY)
    
    files_to_process = [FILE_SFT]
    processed_results = []
    missing_ids = []

    duplicate_logs = []

    id_source_map = {} 

    for file_path in files_to_process:
        file_name = os.path.basename(file_path)
        print(f"Processing file: {file_name} ...")
        
        if not os.path.exists(file_path):
            print(f"Warning: File not found: {file_path}")
            continue
            
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
            
            for index, item in enumerate(data):
                current_id = item.get('id')

                if current_id in id_source_map:
                    first_source = id_source_map[current_id]
                    current_source = file_name
                    
                    if first_source == current_source:
                        dup_type = "Intra-file duplicate"
                    else:
                        dup_type = "Inter-file duplicate"
                    
                    log_msg = f"ID: {current_id:<15} | Type: {dup_type} | First seen: {first_source} -> Re-appeared: {current_source} (Item #{index+1})"
                    duplicate_logs.append(log_msg)

                    continue
                else:
                    id_source_map[current_id] = file_name

                user_value = ""
                conversations = item.get('conversations', [])
                for conv in conversations:
                    if conv.get('from') == 'user':
                        user_value = conv.get('value', "")
                        break 
                
                relative_paths = extract_image_paths(user_value)
                final_image_paths = []
                for rel_path in relative_paths:
                    clean_rel_path = rel_path.strip().lstrip('/')
                    abs_path = os.path.join(BASE_IMAGE_PATH, clean_rel_path)
                    final_image_paths.append(abs_path)

                if current_id in traj_map:
                    is_correct = traj_map[current_id]
                    label = 1 if is_correct is False else 0
                        
                    entry = {
                        "id": current_id,
                        "text": user_value,
                        "image_paths": final_image_paths,
                        "label": label
                    }
                    processed_results.append(entry)
                else:
                    missing_ids.append(current_id)

    print(f"Shuffling data ({len(processed_results)} items) ...")
    random.shuffle(processed_results)

    print(f"Saving results -> {OUTPUT_JSON}")
    with open(OUTPUT_JSON, 'w', encoding='utf-8') as f:
        json.dump(processed_results, f, ensure_ascii=False, indent=4)

    if missing_ids:
        print(f"Saving missing IDs -> {OUTPUT_MISSING_IDS} (Count: {len(missing_ids)})")
        with open(OUTPUT_MISSING_IDS, 'w', encoding='utf-8') as f:
            for mid in missing_ids:
                f.write(f"{mid}\n")

    if duplicate_logs:
        print(f"Saving duplicate details -> {OUTPUT_DUPLICATES} (Count: {len(duplicate_logs)})")
        with open(OUTPUT_DUPLICATES, 'w', encoding='utf-8') as f:
            f.write("=== Duplicate ID Statistics Report ===\n")
            f.write(f"Total Duplicates: {len(duplicate_logs)}\n\n")
            for log in duplicate_logs:
                f.write(f"{log}\n")
    else:
        print("No duplicate IDs found.")

    print("-" * 30)
    print("Processing complete.")

if __name__ == "__main__":
    process_data()
