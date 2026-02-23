import json
import os
import torch
from tqdm import tqdm
from PIL import Image, UnidentifiedImageError
import time
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info

BASE_PATH = ".data/MAT/"
MODEL_PATH = "./Qwen2.5-VL-3B-Instruct"
INPUT_FILE = "./data/filtered_vl_tasks.json"
OUTPUT_FILE = "./data/qwensmall_results.jsonl"
ERROR_LOG_FILE = "./data/qwensamall_results.txt"


def log_error(msg: str):
    with open(ERROR_LOG_FILE, "a", encoding="utf-8") as f_err:
        timestamp = time.strftime("[%Y-%m-%d %H:%M:%S]", time.localtime())
        f_err.write(f"{timestamp} {msg}\n")

def is_image_file(filepath):
    if not filepath or not isinstance(filepath, str):
        return False
    ext = os.path.splitext(filepath)[1].lower()
    return ext in ['.jpg', '.jpeg', '.png', '.bmp', '.webp']

def load_processed_ids():
    processed_ids = set()
    if os.path.exists(OUTPUT_FILE):
        try:
            with open(OUTPUT_FILE, 'r', encoding='utf-8') as f:
                for line in f:
                    record = json.loads(line)
                    processed_ids.add(record.get('id'))
            if processed_ids:
                print(f"Detected {len(processed_ids)} existing records. Resuming from checkpoint...")
        except json.JSONDecodeError:
            print(f"Warning: '{OUTPUT_FILE}' is corrupted. Restarting from scratch...")
            log_error(f"JSONDecodeError: {len(processed_ids)} records found, but output file '{OUTPUT_FILE}' is corrupted.")
            return set()
    return processed_ids

print(f"Loading model and processor from {MODEL_PATH}...")
model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    MODEL_PATH,
    torch_dtype=torch.bfloat16,
    attn_implementation="flash_attention_2",
    device_map="auto",
    trust_remote_code=True
)
model.eval()

processor = AutoProcessor.from_pretrained(
    MODEL_PATH, 
    trust_remote_code=True
)
print("Model loaded successfully. Starting tasks...")

try:
    with open(INPUT_FILE, 'r', encoding='utf-8') as f:
        all_tasks = json.load(f)
except FileNotFoundError:
    msg = f"Error: Input file '{INPUT_FILE}' not found."
    print(msg)
    log_error(msg)
    exit()

processed_ids = load_processed_ids()

with open(OUTPUT_FILE, 'a', encoding='utf-8') as f_out:
    
    for item in tqdm(all_tasks, desc="Batch processing"):
        
        item_id = item.get('id')
        if item_id in processed_ids:
            continue
            
        task_desc = item.get('task_description', '')
        attachment_path_relative = item.get('attachment')
        
        pil_images_loaded = [] 
        
        # --- System Prompt ---
        system_prompt_text = """
                            You are an expert-level, high-precision analytical AI.
                            Your primary directive is:

                            Answer based on the context provided by the user (text and/or images).

                            **CRITICAL FORMATTING INSTRUCTIONS:**
                            You must structure your response into exactly two sections:
                            1. **Thought**: First, think step-by-step. Analyze the visual details in the image(s) and the text requirements. Explain your reasoning process clearly.
                            2. **Final Answer**: After your analysis, provide the direct and concise final conclusion.

                            **Response Template:**
                            Thought: <Put your step-by-step reasoning here>
                            Final Answer: <Put ONLY your final answer here>

                            For any user request, you must produce an answer that is "precise and factual."
                            Only when the provided context is insufficient, draw on your general knowledge but prioritize context.
                    """
        messages = [
            { 
                "role": "system", 
                "content": [{"type": "text", "text": system_prompt_text}]
            }
        ]

        relative_paths_to_load = []
        if isinstance(attachment_path_relative, str):
            relative_paths_to_load = attachment_path_relative.split(';')
        elif isinstance(attachment_path_relative, list):
            relative_paths_to_load = attachment_path_relative

        for rel_path in relative_paths_to_load:
            cleaned_path = rel_path.strip()
            if not cleaned_path:
                continue
            
            if is_image_file(cleaned_path): 
                full_image_path = os.path.join(BASE_PATH, cleaned_path)
                if os.path.isfile(full_image_path):
                    try:
                        image = Image.open(full_image_path)
                        pil_images_loaded.append(image.convert("RGB"))
                    except (UnidentifiedImageError, Exception) as e:
                        msg = f"[WARNING] ID {item_id}: Failed to open image at {full_image_path}. Error: {e}"
                        print(f"\n{msg}")
                        log_error(msg)
                else:
                    msg = f"[WARNING] ID {item_id}: Image file not found: {full_image_path}"
                    print(f"\n{msg}")
                    log_error(msg)
            elif cleaned_path:
                msg = f"[WARNING] ID {item_id}: Non-image attachment detected at {cleaned_path}. Skipping..."
                print(f"\n{msg}")
                log_error(msg)

        # --- User Message ---
        if pil_images_loaded:
            user_content_list = []
            user_content_list.append({"type": "text", "text": task_desc})
            for img in pil_images_loaded:
                user_content_list.append({"type": "image", "image": img})
            
            messages.append({ "role": "user", "content": user_content_list })
        else:
            user_content_string = task_desc
            if attachment_path_relative:
                 user_content_string += f"\n\n[Attachment: {attachment_path_relative} (Not loaded)]"
            
            messages.append({ 
                "role": "user", 
                "content": [{"type": "text", "text": user_content_string}] 
            })

        try:
            text_prompt = processor.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True
            )

            image_inputs, video_inputs = process_vision_info(messages)

            inputs = processor(
                text=[text_prompt],
                images=image_inputs,
                videos=video_inputs,
                padding=True,
                return_tensors="pt"
            )

            inputs = inputs.to(model.device)
            
            with torch.no_grad():
                generated_ids = model.generate(
                    **inputs, 
                    max_new_tokens=4096, 
                    do_sample=True, 
                    temperature=0.3,
                    top_p=0.9, 
                    repetition_penalty=1.1
                )

            generated_ids_trimmed = [
                out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
            ]
            
            output_text = processor.batch_decode(
                generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )[0]

        except Exception as e:
            err_msg = f"[CRITICAL] ID {item_id} Inference failed: {e}"
            print(f"\n{err_msg}")
            log_error(err_msg)
            output_text = f"ERROR: {e}"

        result_record = item.copy()
        result_record['qwen_vl_response'] = output_text
        f_out.write(json.dumps(result_record, ensure_ascii=False) + '\n')
        f_out.flush()

        if pil_images_loaded:
            for img in pil_images_loaded:
                img.close()

print(f"\nProcessing complete! Results saved to '{OUTPUT_FILE}'.")
