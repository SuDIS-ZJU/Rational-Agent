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

IMAGE_TOKEN_COST = 98 
SCALE_RESOLUTION = 448
MAX_SLICE_NUMS = 9

def load_pretrained_model(model_id=None):
    if model_id is None:
        model_id = "openbmb/MiniCPM-Llama3-V-2_5" 
    
    torch.manual_seed(0)
    print(f"Loading model: {model_id}")
    
    model = AutoModel.from_pretrained(
        model_id, 
        trust_remote_code=True,
        torch_dtype=torch.float16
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
                # 判断是路径还是HuggingFace ID
                model_id = model if (os.path.exists(model) or "/" in model) else None
                cls.model, cls.tokenizer = load_pretrained_model(model_id)
        else:
            cls.model, cls.tokenizer = load_pretrained_model(None)
        return cls

openai_role_conversions = {
    MessageRole.TOOL_RESPONSE: MessageRole.USER,
}

class CPMLalEngine(TransformersModel):
    def __init__(self, model=None, disable_vision=False):
        module = ModelSingleton(model)
        self.model, self.tokenizer = module.model, module.tokenizer
        self.disable_vision = disable_vision
        
        self.scale_resolution = SCALE_RESOLUTION
        self.max_slice_nums = MAX_SLICE_NUMS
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
                            final_text_part += "\n\n(Context: The images provided correspond to the following local file paths. Use these EXACT paths in your code):"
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
        msgs_for_model, msgs_for_token_count, total_img_units, system_prompt = self._prepare_data_for_chat(messages, **kwargs)
        
        text_tokens = 0
        try:
            enc = self.tokenizer.apply_chat_template(msgs_for_token_count, tokenize=True, return_tensors="pt")
            text_tokens = enc.shape[1] if hasattr(enc, 'shape') else len(enc)
        except: text_tokens = 0
            
        input_tokens = text_tokens + (total_img_units * self.TOKENS_PER_UNIT)
        GlobalTokenManager.add(input_tokens=input_tokens)
        
        chat_kwargs = {
            "msgs": msgs_for_model,
            "tokenizer": self.tokenizer,
            "sampling": True,
            "temperature": 0.7,
            "stream": True
        }

        chat_kwargs["image"] = None 

        if system_prompt:
            chat_kwargs["system_prompt"] = system_prompt 

        res = self.model.chat(**chat_kwargs)
            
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