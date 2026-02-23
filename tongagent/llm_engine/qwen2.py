import torch
from typing import Optional, List, Dict, Any
from PIL import Image
import os

from transformers import (
    AutoProcessor, 
    Qwen2VLForConditionalGeneration
)
from qwen_vl_utils import process_vision_info

from smolagents import MessageRole, get_clean_message_list, TransformersModel, ChatMessage
from smolagents.models import TokenUsage

from tongagent.token_compute.token_monitor import GlobalTokenManager
from peft import PeftModel, PeftConfig
from safetensors.torch import load_file as load_safetensors


def load_pretrained_model(model_name):
    print(f"Loading pretrained model: {model_name}")
    
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        attn_implementation="flash_attention_2",
    )
    processor = AutoProcessor.from_pretrained(model_name)
    return model, processor


class ModelSingleton():
    _instance = None
    model_dict = {}

    def __new__(cls, model_name, lora_path=None):
        if model_name in cls.model_dict:
            return cls._instance
            
        print(f"Initializing ModelSingleton for {model_name}...")
        
        model, tokenizer_or_processor = load_pretrained_model(model_name)
        
        if lora_path is not None:
            print(f"Loading LoRA from {lora_path}")
            
            tokenizer = tokenizer_or_processor.tokenizer
            
            embedding_layer = model.get_input_embeddings()
            current_vocab = embedding_layer.weight.shape[0]
            target_vocab = len(tokenizer)
            
            if target_vocab > current_vocab:
                print(f"⚠️ Resizing token embeddings: {current_vocab} -> {target_vocab}")
                model.resize_token_embeddings(target_vocab)

            config = PeftConfig.from_pretrained(lora_path)
            
            original_modules = list(config.modules_to_save) if config.modules_to_save else []
            safe_modules = [m for m in original_modules if m not in ["lm_head", "wte", "embed_tokens"]]
            config.modules_to_save = safe_modules
            
            model = PeftModel(model, config)
            model.load_adapter(lora_path, adapter_name="default") 

            if "lm_head" in original_modules or "wte" in original_modules:
                print("Manually injecting special weights (lm_head/wte)...")
                
                safe_path = os.path.join(lora_path, "adapter_model.safetensors")
                bin_path = os.path.join(lora_path, "adapter_model.bin")
                
                loaded_weights = {}
                if os.path.exists(safe_path):
                    loaded_weights = load_safetensors(safe_path)
                elif os.path.exists(bin_path):
                    loaded_weights = torch.load(bin_path, map_location="cpu")
                else:
                    print("Warning: Could not find adapter weights file.")

                device = model.device
                
                for key, weight in loaded_weights.items():
                    # --- 处理 lm_head ---
                    if "lm_head" in key:
                        print(f"   -> Injecting lm_head: {key}")
                        target_layer = model.get_base_model().get_output_embeddings()
                        try:
                            target_layer.weight.data = weight.to(target_layer.weight.device).to(target_layer.weight.dtype)
                        except Exception as e:
                            print(f"Failed to inject lm_head: {e}")

                    elif "wte" in key or "embed_tokens" in key:
                        if "lora" not in key: 
                            print(f"   -> Injecting embeddings: {key}")
                            target_layer = model.get_base_model().get_input_embeddings()
                            try:
                                target_layer.weight.data = weight.to(target_layer.weight.device).to(target_layer.weight.dtype)
                            except Exception as e:
                                print(f"Failed to inject embeddings: {e}")

            model.merge_and_unload()
            
        cls.model_dict[model_name] = (model, tokenizer_or_processor)
        cls._instance = super(ModelSingleton, cls).__new__(cls)
        return cls._instance


openai_role_conversions = {
    MessageRole.TOOL_RESPONSE: MessageRole.USER,
}

class Qwen2VLEngine(TransformersModel): 
    def __init__(self, model_id: str, 
                 lora_path: Optional[str] = None, 
                 custom_role_conversions: dict[MessageRole, str] | None = None,
                 flatten_messages_as_text: bool = False,
                 **kwargs):
        self.model_id = model_id
        self.kwargs = kwargs
        
        module = ModelSingleton(model_id, lora_path)
        self.model, self.processor_or_tokenizer = module.model_dict[model_id]
        self.custom_role_conversions = custom_role_conversions
        self.flatten_messages_as_text = flatten_messages_as_text
        
        self.has_vision = "vl" in model_id.lower()
        if self.has_vision:
            self.processor = self.processor_or_tokenizer
        else:
            self.tokenizer = self.processor_or_tokenizer


    def generate(
        self,
        messages: List[Dict[str, Any] | ChatMessage],
        stop_sequences: Optional[List[str]] = None,
        response_format: Optional[Dict[str, str]] = None,
        tools_to_call_from: Optional[List[Any]] = None,
        **kwargs,
    ) -> ChatMessage:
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
                    
                    if final_output:
                        if len(content_parts) > 0:
                            content_parts.append("---\nLast output from code snippet:") 
                        content_parts.append(final_output)
 
                    final_content = "Observation:\n" + "\n".join(content_parts)
                    
                msg.content = [{"type": "text", "text": f"[OUTPUT OF STEP {tool_response_count}] -> {final_content}"}]
                tool_response_count += 1
                
        clean_messages = get_clean_message_list(filtered_messages, role_conversions=openai_role_conversions)
        
        final_messages = []
        for msg in clean_messages:
            role_str = msg["role"]
            if hasattr(role_str, 'value'):
                role_str = role_str.value.lower()
            
            content = msg["content"]
            if isinstance(content, str):
                 content = [{"type": "text", "text": content}]
                 
            final_messages.append({"role": role_str, "content": content})

        formatted_messages = []
        
        for msg in final_messages:
            if msg["role"] == "user":
                current_text = ""
                for content_part in msg["content"]:
                     if content_part.get("type") == "text":
                        current_text += content_part.get("text", "")
                
                if "Attachment:" in current_text:
                    parts = current_text.split("Attachment:")
                    text_part = parts[0].strip()
                    attachment_part = parts[1].strip() 
                    
                    image_paths = [p.strip() for p in attachment_part.split('\n') if p.strip()]
                    
                    new_content = []
                    for img_path in image_paths:
                        new_content.append({"type": "image", "image": img_path})
                    
                    final_text = text_part
                    if image_paths:
                        # final_text += "\n\n(Context: The images above correspond to the following local file paths. Use these EXACT paths in your code):"
                        for p in image_paths:
                            final_text += f"\n- {p}"
                    
                    new_content.append({"type": "text", "text": final_text})
                    
                    formatted_messages.append({"role": "user", "content": new_content})
                
                else:
                    formatted_messages.append(msg)
            else:
                formatted_messages.append(msg)

        if self.has_vision:
            text = self.processor.apply_chat_template(
                formatted_messages, tokenize=False, add_generation_prompt=True
            )
            
            image_inputs, video_inputs = process_vision_info(formatted_messages)

            inputs = self.processor(
                text=[text],
                images=image_inputs,
                videos=video_inputs,
                padding=True,
                return_tensors="pt",
            )
            inputs = inputs.to(self.model.device)  
            
            tokenizer_to_use = self.processor.tokenizer
        else:
            text = self.tokenizer.apply_chat_template(
                formatted_messages, tokenize=False, add_generation_prompt=True
            )
            inputs = self.tokenizer([text], return_tensors="pt").to(self.model.device)
            tokenizer_to_use = self.tokenizer

        input_token_count = inputs.input_ids.shape[1]
        GlobalTokenManager.add(input_tokens=input_token_count)
        
        generated_ids = self.model.generate(
            **inputs,
            max_new_tokens=kwargs.get("max_new_tokens", 512),
            temperature=kwargs.get("temperature", 0.7),
            top_p=kwargs.get("top_p", 0.9),
            do_sample=kwargs.get("do_sample", True),
            stop_strings=stop_sequences, 
            tokenizer=tokenizer_to_use,
        )

        generated_ids_trimmed = [
            out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]

        output_token_count = len(generated_ids_trimmed[0])
        GlobalTokenManager.add(output_tokens=output_token_count)

        if self.has_vision:
            output_text = self.processor.batch_decode(
                generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )[0]
        else:
            output_text = self.tokenizer.batch_decode(
                generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )[0]

        return ChatMessage(
            role=MessageRole.ASSISTANT,
            content=output_text,
            token_usage=TokenUsage(
                input_tokens=input_token_count,
                output_tokens=output_token_count
            )
        )

    def __call__(self, messages, stop_sequences=[], **kwargs) -> str:
        torch.cuda.empty_cache()
        response_chat_message = self.generate(
            messages=messages, 
            stop_sequences=stop_sequences, 
            **kwargs
        )
        
        answer = response_chat_message.content
        
        if stop_sequences:
            for stop in stop_sequences:
                stop_idx = answer.find(stop)
                if stop_idx != -1:
                    answer = answer[:stop_idx]
                
        return answer
