import torch
import base64
import mimetypes
from openai import OpenAI
from typing import Optional, List, Dict, Any
from transformers import (
    AutoProcessor, 
    Qwen2_5_VLForConditionalGeneration
)
from smolagents import MessageRole, get_clean_message_list, ChatMessage, Model
from smolagents.models import TokenUsage
from tongagent.token_compute.token_monitor import GlobalTokenManager


def encode_image_to_base64(image_path):
    mime_type, _ = mimetypes.guess_type(image_path)
    if mime_type is None:
        mime_type = "image/jpeg"
        
    with open(image_path, "rb") as image_file:
        encoded_string = base64.b64encode(image_file.read()).decode('utf-8')
        return f"data:{mime_type};base64,{encoded_string}"

openai_role_conversions = {
    MessageRole.TOOL_RESPONSE: MessageRole.USER,
}

class Qwenmax(Model):
    def __init__(self, 
                 model_id: str = "qwen-max", 
                 api_key: str = " ", # API Key
                 base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1",
                 **kwargs):
        
        super().__init__(**kwargs)
        self.model_id = model_id
        
        self.client = OpenAI(
            api_key=api_key,
            base_url=base_url,
        )
        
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
                        # new_content.append({"type": "image", "image": img_path})
                        base64_img = encode_image_to_base64(img_path)
                        new_content.append({
                            "type": "image_url",
                            "image_url": {
                                "url": base64_img
                            }
                        })
                    formatted_messages.append({"role": "user", "content": new_content})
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

        response = self.client.chat.completions.create(
                model=self.model_id,
                messages=formatted_messages,
                stop=stop_sequences,
                temperature=kwargs.get("temperature", 0.7),
                top_p=kwargs.get("top_p", 0.9),
                max_tokens=kwargs.get("max_new_tokens", 512),
                stream=False
            )
        output_text = response.choices[0].message.content
        usage = response.usage
        input_token_count = usage.prompt_tokens
        output_token_count = usage.completion_tokens
        GlobalTokenManager.add(output_tokens=output_token_count)

        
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
