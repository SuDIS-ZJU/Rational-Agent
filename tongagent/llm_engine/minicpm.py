import math
import os
import re
import torch
from PIL import Image
from transformers import AutoModel, AutoTokenizer
from typing import Optional, List, Dict, Any
from smolagents import MessageRole, get_clean_message_list, TransformersModel, ChatMessage
from smolagents.models import TokenUsage
from tongagent.token_compute.token_monitor import GlobalTokenManager

IMAGE_TOKEN_COST = 67 

def load_pretrained_model(model_id=None):
    if model_id is None:
        model_id = "./MiniCPM-VL-4_5"
    torch.manual_seed(0)
    print(f"Loading model: {model_id}")
    model = AutoModel.from_pretrained(
        model_id, 
        trust_remote_code=True,
        attn_implementation='sdpa', 
        torch_dtype=torch.bfloat16
    ) 
    model = model.eval().cuda()
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    return model, tokenizer

def load_pretrained_model_lora(peft_model_id):
    model, tokenizer = load_pretrained_model()
    print("Load LoRA")
    from peft import PeftModel
    model = PeftModel.from_pretrained(model, peft_model_id)
    model.merge_and_unload()
    return model, tokenizer

class ModelSingleton():
    def __new__(cls, model):
        if hasattr(cls, "model"): return cls.model, cls.tokenizer
        if not hasattr(cls, "model_dict"): cls.model_dict = dict()   
        if model is not None:
            if os.path.exists(os.path.join(model, "adapter_config.json")):
                print("Load Lora!")
                cls.model, cls.tokenizer = load_pretrained_model_lora(model)
            else:
                print("Load full parameters!")
                model_id = model if os.path.exists(model) else None
                cls.model, cls.tokenizer = load_pretrained_model(model_id)
        else:
            cls.model, cls.tokenizer = load_pretrained_model(None)
        return cls

openai_role_conversions = {
    MessageRole.TOOL_RESPONSE: MessageRole.USER,
}


class MiniCPMEngine(TransformersModel):
    def __init__(self, model=None, disable_vision=False):
        module = ModelSingleton(model)
        self.model, self.tokenizer = module.model, module.tokenizer
        self.disable_vision = disable_vision
        
        self.scale_resolution = 448
        self.max_slice_nums = 9
        self.TOKENS_PER_UNIT = IMAGE_TOKEN_COST

    def _ensure_string_content(self, content):
        if content is None: return ""
        if isinstance(content, str): return content
        if isinstance(content, list):
            text_parts = []
            for part in content:
                if isinstance(part, dict) and part.get("type") == "text":
                    text_parts.append(str(part.get("text", "")))
                elif isinstance(part, str):
                    text_parts.append(part)
            return "".join(text_parts)
        return str(content)

    def _get_num_units(self, width, height):
        original_width, original_height = width, height
        log_ratio = math.log(original_width / original_height)
        ratio = original_width * original_height / (self.scale_resolution * self.scale_resolution)
        multiple = min(math.ceil(ratio), self.max_slice_nums)
        if multiple <= 1: return 1
        
        candidate_split_grids_nums = []
        for i in [multiple - 1, multiple, multiple + 1]:
            if i == 1 or i > self.max_slice_nums: continue
            candidate_split_grids_nums.append(i)
        candidate_grids = []
        for split_grids_nums in candidate_split_grids_nums:
            m = 1
            while m <= split_grids_nums:
                if split_grids_nums % m == 0:
                    candidate_grids.append([m, split_grids_nums // m])
                m += 1
        best_grid = [1, 1]
        min_error = float("inf")
        for grid in candidate_grids:
            error = abs(log_ratio - math.log(grid[0] / grid[1]))
            if error < min_error:
                best_grid = grid
                min_error = error
        return 1 + (best_grid[0] * best_grid[1])

    def _prepare_data_for_chat(self, messages: List[Dict[str, Any] | ChatMessage], **kwargs):
        
        messages = get_clean_message_list(messages, role_conversions=openai_role_conversions)
        
        msgs_for_model = []        
        msgs_for_token_count = []  
        total_img_units = 0 
        system_prompt_str = "" 

        for msg in messages:
            role_raw = msg["role"]
            if hasattr(role_raw, 'value'): 
                role_val = role_raw.value.lower()
            else: 
                role_val = str(role_raw).lower()

            if role_val in ['user', 'tool_response']: role_str = 'user'
            elif role_val in ['assistant', 'tool_call']: role_str = 'assistant'
            elif role_val == 'system': role_str = 'system'
            else: role_str = 'user'

            pure_text_content = self._ensure_string_content(msg["content"])

            if role_str == "system":
                system_prompt_str += pure_text_content + "\n"
                msgs_for_token_count.append({"role": "system", "content": pure_text_content})
                continue 

            current_content_for_model = None
            
            if role_str == "user":
                image_parts = []
                final_text_part = ""
                
                if 'Attachment:' in pure_text_content:
                    try:
                        parts = pure_text_content.split('Attachment:', 1)
                        final_text_part += parts[0].strip()
                        potential_paths = parts[1].split('\n')
                        
                        valid_paths = []

                        for line in potential_paths:
                            line = line.strip()
                            if not line: continue
                            
                            is_valid_image = False
                            if os.path.exists(line): is_valid_image = True
                            elif line.lower().endswith(('.jpg','.png','.jpeg','.webp','.bmp')): is_valid_image = True
                            
                            if is_valid_image and not self.disable_vision:
                                try:
                                    image = Image.open(line).convert('RGB')
                                    image_parts.append(image) 
                                    w, h = image.size
                                    total_img_units += self._get_num_units(w, h)
                                    valid_paths.append(line)
                                except:
                                    final_text_part += f"\n{line}"
                            else:
                                final_text_part += f"\n{line}"
                        
                        if valid_paths:
                            final_text_part += "\nAttachment:"
                            for p in valid_paths:
                                final_text_part += f"\n- {p}"

                    except:
                        final_text_part = pure_text_content
                else:
                    final_text_part = pure_text_content

                if image_parts:
                    current_content_for_model = image_parts + [final_text_part]
                else:
                    current_content_for_model = final_text_part
                
                msgs_for_token_count.append({"role": role_str, "content": final_text_part})

            else:
                current_content_for_model = pure_text_content
                msgs_for_token_count.append({"role": role_str, "content": pure_text_content})
                
            msgs_for_model.append({"role": role_str, "content": current_content_for_model})

        return msgs_for_model, msgs_for_token_count, total_img_units, system_prompt_str.strip()
    
    def generate(self, messages, stop_sequences=None, **kwargs) -> ChatMessage:
        if stop_sequences is None:
            stop_sequences = []

        if "<end_action>" not in stop_sequences:
            stop_sequences.append("<end_action>")
        
        filtered_messages = [msg for msg in messages if msg.role != MessageRole.TOOL_CALL]

        tool_response_count = 0
        
        for msg in filtered_messages:
            if msg.role == MessageRole.TOOL_RESPONSE:
                
                if isinstance(msg.content, list) and len(msg.content) > 0 and 'text' in msg.content[0]:
                    raw_text = msg.content[0]['text']
                else:
                    raw_text = msg.content

                final_content = raw_text 

                # --- [Observation cleaning] ---
                if raw_text.startswith("Observation:"):
                
                    split_keyword = "Last output from code snippet:"
                    logs_part = ""
                    output_part = None

                    if split_keyword in raw_text:
                        parts = raw_text.split(split_keyword)
                        logs_part = parts[0] 
                        output_part = parts[1].strip()
                    else:
                        logs_part = raw_text
                        
                    logs_part = logs_part.replace("Execution logs:", "")
                    clean_logs_content = logs_part.replace("Observation:", "").strip()
                    
                    final_output = None
                    if output_part and output_part != "None":
                        final_output = output_part
                    
                    content_parts = []
                    
                    if clean_logs_content:
                        content_parts.append(clean_logs_content)
                    
                    if not clean_logs_content:
                        content_parts.append("No necessary information was saved with print(). You must use print() to record results or information needed for the next step.")

                    final_content = "Observation:\n" + "\n".join(content_parts)
                    
                msg.content = [{"type": "text", "text": f"[OUTPUT OF STEP {tool_response_count}] -> {final_content}"}]
                tool_response_count += 1
    
        msgs_for_model, msgs_for_token_count, total_img_units, system_prompt = self._prepare_data_for_chat(filtered_messages, **kwargs)
        
        text_tokens = 0
        try:
            enc = self.tokenizer.apply_chat_template(msgs_for_token_count, tokenize=True, return_tensors="pt")
            text_tokens = enc.shape[1] if hasattr(enc, 'shape') else len(enc)
        except: text_tokens = 0
            
        input_tokens = text_tokens + (total_img_units * self.TOKENS_PER_UNIT)
        GlobalTokenManager.add(input_tokens=input_tokens)

        try:
            res = self.model.chat(
                msgs=msgs_for_model,
                tokenizer=self.tokenizer,
                sampling=True, 
                stream=True,
                system_prompt=system_prompt 
            )
        except TypeError:
             res = self.model.chat(msgs=msgs_for_model, tokenizer=self.tokenizer, stream=True)
            
        answer = "".join(list(res))

        if stop_sequences:
            for stop in stop_sequences:
                stop_idx = answer.find(stop)
                if stop_idx != -1: answer = answer[:stop_idx]; break
        
        output_tokens = len(self.tokenizer.encode(answer, add_special_tokens=False))
        GlobalTokenManager.add(output_tokens=output_tokens)
        
        return ChatMessage(
            role=MessageRole.ASSISTANT,
            content=answer,
            token_usage=TokenUsage(input_tokens=input_tokens, output_tokens=output_tokens)
        )

    def __call__(self, messages, stop_sequences=[], *args, **kwargs) -> str:
        return self.generate(messages, stop_sequences=stop_sequences, **kwargs).content
