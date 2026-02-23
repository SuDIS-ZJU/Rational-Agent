import json
import os
import re
from tqdm import tqdm
from transformers import AutoProcessor
from qwen_vl_utils import process_vision_info

MODEL_ID = "./Qwen2.5-VL-3B-Instruct" 
JSON_PATH = "./data/router/qwensmall_router_dataset.json"

IMAGE_ROOT = "./data/MAT"

def load_processor():
    print(f"Loading processor from {MODEL_ID}...")
    return AutoProcessor.from_pretrained(MODEL_ID)

def parse_and_format_content(role, raw_text):
    if role != "user":
        return [{"type": "text", "text": raw_text}]
    
    content_list = []

    image_paths = []
    if "Attachment:" in raw_text:
        try:
            parts = raw_text.rsplit("Attachment:", 1)
            attachment_str = parts[1].strip()

            paths = [p.strip() for p in attachment_str.split(';') if p.strip()]
            
            for p in paths:
                full_path = p
                if IMAGE_ROOT and not p.startswith('/'):
                     full_path = os.path.join(IMAGE_ROOT, p)
                elif IMAGE_ROOT and p.startswith('data/'): 
                     full_path = os.path.join(IMAGE_ROOT, p)
                
                image_paths.append(full_path)
                
        except Exception as e:
            print(f"Warning: Failed to extract paths from text: {e}")

    for img_path in image_paths:
        content_list.append({"type": "image", "image": img_path})

    content_list.append({"type": "text", "text": raw_text})
    
    return content_list

def main():
    processor = load_processor()
    
    with open(JSON_PATH, 'r', encoding='utf-8') as f:
        data = json.load(f)
        
    results = []
    print(f"Start processing {len(data)} items...")

    for entry in tqdm(data):
        entry_id = entry.get("id", "unknown")
        conversations = entry.get("conversations", [])
        
        history_messages = []
        
        total_input_tokens = 0
        total_output_tokens = 0
        
        has_encountered_first_user = False
        
        for idx, turn in enumerate(conversations):
            role = turn['from']
            content = turn['value']
            
            if role == "human": role = "user"
            if role == "gpt": role = "assistant"
            
            if role == "assistant":

                text_input = processor.apply_chat_template(
                    history_messages, tokenize=False, add_generation_prompt=True
                )
                
                try:
                    image_inputs, video_inputs = process_vision_info(history_messages)
                    
                    inputs = processor(
                        text=[text_input],
                        images=image_inputs,
                        videos=video_inputs,
                        padding=True,
                        return_tensors="pt"
                    )
                    current_input_tokens = inputs.input_ids.shape[1]
                    
                except Exception as e:
                    print(f"Image load error id={entry_id}: {e}") 

                output_ids = processor.tokenizer(content, return_tensors="pt").input_ids
                current_output_tokens = output_ids.shape[1]
                
                total_input_tokens += current_input_tokens
                total_output_tokens += current_output_tokens
                
                # Update History
                history_messages.append({
                    "role": "assistant",
                    "content": [{"type": "text", "text": content}]
                })

            else:
                formatted_content = []

                if role == "user" and not has_encountered_first_user:
                    formatted_content = parse_and_format_content(role, content)
                    has_encountered_first_user = True
                else:
                    formatted_content = [{"type": "text", "text": content}]
                
                history_messages.append({
                    "role": role,
                    "content": formatted_content
                })

        results.append({
            "id": entry_id,
            "input_tokens": total_input_tokens,
            "output_tokens": total_output_tokens,
            "total_tokens": total_input_tokens + total_output_tokens
        })

    output_file = ".router/data/qwensmall_rl_token_stats_raw.json"
    with open(output_file, "w", encoding='utf-8') as f:
        json.dump(results, f, indent=4)
    
    print(f"\nDone! Results saved to {output_file}")
    if len(results) > 0:
        print("Example result:", json.dumps(results[0], indent=2))

if __name__ == "__main__":
    main()