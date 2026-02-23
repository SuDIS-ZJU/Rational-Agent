from smolagents import MessageRole, get_clean_message_list, TransformersModel, ChatMessage
from smolagents.models import TokenUsage
from tongagent.utils import load_config
from tongagent.token_compute.token_monitor import GlobalTokenManager
from typing import Optional, List, Dict, Any
import torch
from openai import OpenAI

from transformers import (
    AutoTokenizer, 
    AutoProcessor, 
    Qwen3VLForConditionalGeneration
)

def load_pretrained_model(model_name):
    torch.manual_seed(0)
    print(f"Loading Qwen3-VL model: {model_name}")

    dtype = torch.bfloat16 
    
    model = Qwen3VLForConditionalGeneration.from_pretrained(
            model_name,
            torch_dtype=dtype,
            device_map="auto",
            attn_implementation="flash_attention_2",
            trust_remote_code=True,
        )

    processor = AutoProcessor.from_pretrained(model_name, trust_remote_code=True)
    return model, processor

def load_client_model(endpoint):
    return OpenAI(api_key="EMPTY", base_url=f"http://{endpoint}:8000/v1")


class ModelSingleton():
    _instance = None
    model_dict = {}

    def __new__(cls, model_name, lora_path=None):
        if hasattr(cls, "model_dict") and model_name in cls.model_dict:
            return cls._instance

        print(f"Initializing ModelSingleton for {model_name}...")
        
        if "vl" in model_name.lower():
            model, processor = load_pretrained_model(model_name)
            if lora_path:
                print(f"Loading LoRA: {lora_path}")
                import time
                from peft import PeftModel
                time.sleep(2)
                model = PeftModel.from_pretrained(model, lora_path)
                model.merge_and_unload()
            cls.model_dict[model_name] = (model, processor)
        else:
            config = load_config()
            client = load_client_model(config.qwen.endpoint)
            cls.model_dict[model_name] = (client, None)
            
        cls._instance = super(ModelSingleton, cls).__new__(cls)
        return cls._instance


openai_role_conversions = {
    MessageRole.TOOL_RESPONSE: MessageRole.USER,
}

class QwenEngine(TransformersModel):
    def __init__(self, model_id: str = "", 
                 lora_path: Optional[str] = None, 
                 custom_role_conversions: dict[MessageRole, str] | None = None,
                 flatten_messages_as_text: bool = False,
                 **kwargs):
        self.kwargs = kwargs
        self.model_id = model_id
        
        module = ModelSingleton(model_id, lora_path)
        
        self.has_vision = False
        model_obj, tokenizer_obj = module.model_dict[model_id]
        
        if "vl" in model_id.lower():
            self.has_vision = True
            self.model = model_obj
            self.processor = tokenizer_obj 
            self.tokenizer = self.processor.tokenizer
        else:
            self.model = model_obj
            self.tokenizer = tokenizer_obj
            
        self.custom_role_conversions = custom_role_conversions
        self.flatten_messages_as_text = flatten_messages_as_text

    def _parse_messages_for_qwen3(self, messages: List[Dict]) -> List[Dict]:
        formatted_messages = []
        for msg in messages:
            role_str = msg["role"]
            if hasattr(role_str, 'value'): role_str = role_str.value.lower()
            
            content_str = ""
            if isinstance(msg["content"], list):
                for part in msg["content"]:
                    if part.get("type") == "text": content_str += str(part.get("text", ""))
            else:
                content_str = str(msg["content"])
            
            if role_str == "user" and "Attachment:" in content_str:
                try:
                    parts = content_str.split("Attachment:")
                    text_part = parts[0].strip()
                    path_part = parts[1].strip()
                    image_paths = [p.strip() for p in path_part.split('\n') if p.strip()]
                    
                    new_content = []
                    
                    for img_path in image_paths:
                        new_content.append({"type": "image", "image": img_path})
                    
                    final_text = text_part
                    if image_paths:
                        for p in image_paths:
                            final_text += f"\n- {p}"
                    
                    if final_text:
                        new_content.append({"type": "text", "text": final_text})
                    
                    formatted_messages.append({"role": "user", "content": new_content})
                except Exception as e:
                    print(f"[Warn] Attachment parse failed: {e}")
                    formatted_messages.append({"role": role_str, "content": [{"type": "text", "text": content_str}]})
            else:
                formatted_messages.append({"role": role_str, "content": [{"type": "text", "text": content_str}]})
        return formatted_messages

    def generate(
        self,
        messages: List[Dict[str, Any] | ChatMessage],
        stop_sequences: Optional[List[str]] = None,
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
        
        formatted_messages = self._parse_messages_for_qwen3(clean_messages)

        if self.has_vision:
            inputs = self.processor.apply_chat_template(
                formatted_messages,
                tokenize=True,
                add_generation_prompt=True,
                return_dict=True,
                return_tensors="pt"
            )
            inputs = inputs.to(self.model.device)
            tokenizer_to_use = self.processor.tokenizer
        else:
            if hasattr(self.model, "chat"):
                raise NotImplementedError("OpenAI Client path not implemented in generate()")
                
            text = self.tokenizer.apply_chat_template(
                formatted_messages, tokenize=False, add_generation_prompt=True
            )
            inputs = self.tokenizer([text], return_tensors="pt").to(self.model.device)
            tokenizer_to_use = self.tokenizer

        input_token_count = inputs.input_ids.shape[1]
        GlobalTokenManager.add(input_tokens=input_token_count)
        
        gen_kwargs = {
            "max_new_tokens": kwargs.get("max_new_tokens", 512),
            "temperature": kwargs.get("temperature", 0.7),
            "top_p": kwargs.get("top_p", 0.9),
            "do_sample": kwargs.get("do_sample", True),
        }
        
        if stop_sequences:
            gen_kwargs["stop_strings"] = stop_sequences
            gen_kwargs["tokenizer"] = tokenizer_to_use

        generated_ids = self.model.generate(**inputs, **gen_kwargs)

        generated_ids_trimmed = [
            out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        
        output_token_count = len(generated_ids_trimmed[0])
        GlobalTokenManager.add(output_tokens=output_token_count)

        output_text = tokenizer_to_use.batch_decode(
            generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0]

        return ChatMessage(
            role=MessageRole.ASSISTANT,
            content=output_text,
            token_usage=TokenUsage(input_tokens=input_token_count, output_tokens=output_token_count)
        )
