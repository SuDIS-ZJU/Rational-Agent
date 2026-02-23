import json
import os
import re

input_file = './data/db_dataset.json'
output_file = './data/db_qwensmall.jsonl'

def process_dataset(input_path, output_path):
    print(f"Reading file: {input_path} ...")
    
    try:
        with open(input_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
    except Exception as e:
        print(f"Error reading file: {e}")
        return

    count = 0
    print("Processing data (filtering label:0 and cleaning <image> tags)...")

    image_tag_pattern = re.compile(r'<image(?:_\d+)?>')

    with open(output_path, 'w', encoding='utf-8') as f_out:
        for item in data:
            if item.get('label') != 0:
                continue

            raw_text = item.get('text', '')
            
            split_keyword = "Attachment:"
            
            if split_keyword in raw_text:
                parts = raw_text.split(split_keyword)
                description_part = parts[0]
                
                raw_paths = parts[1].strip()
                if raw_paths.endswith(';'):
                    raw_paths = raw_paths[:-1]
                attachment_path = raw_paths.strip()
            else:
                description_part = raw_text
                attachment_path = None

            clean_description = image_tag_pattern.sub('', description_part)
            
            clean_description = clean_description.strip()

            new_item = {
                "id": item.get("id"),
                "task_description": clean_description,
                "attachment_path": attachment_path
            }

            f_out.write(json.dumps(new_item, ensure_ascii=False) + '\n')
            count += 1

    print(f"Processing complete! Generated {count} records in total.")
    print(f"Results saved to: {output_path}")

if __name__ == "__main__":
    process_dataset(input_file, output_file)