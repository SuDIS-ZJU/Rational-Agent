# The model engine is Qwen

from openai import AzureOpenAI, RateLimitError, OpenAI
# from transformers.agents.llm_engine import MessageRole, get_clean_message_list, HfApiEngine
from smolagents import MessageRole, get_clean_message_list
from tongagent.utils import load_config
from smolagents.models import ApiModel
import base64
import re
import types
from tongagent.token_compute.token_monitor import GlobalTokenManager

def extract_and_delete(str1, str2, str3):
    # Find the starting index of str1 in str3
    start_index = str3.find(str1)
    if start_index == -1:
        return None, str3  # str1 not found in str3
    start_index += len(str1)  # Move to the end of str1
    # Find the ending index of str2 in str3 starting from the end of str1
    end_index = str3.find(str2, start_index)
    if end_index == -1:
        return None, str3  # str2 not found in str3 after str1
    # Extract the substring between str1 and str2
    extracted = str3[start_index:end_index]
    # Remove the extracted substring (including str1 and str2) from str3
    new_str3 = str3[:start_index - len(str1)] + str3[end_index + len(str2):]
    return extracted, new_str3

def encode_image(image_path):
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode('utf-8')

def get_tonggpt_open_ai_client(model="tonggpt"):
    config = load_config()
    gpt_config = getattr(config, model)
    print("Init gpt client by config:", gpt_config)
    if gpt_config.open_ai_client_type == "azure":
        endpoint = f"https://api.tonggpt.mybigai.ac.cn/proxy/{gpt_config.region}"
        return AzureOpenAI(
                api_key=gpt_config.api_key,
                api_version="2024-02-01",
                azure_endpoint=endpoint,
        ), gpt_config.model_name
    else:
        if hasattr(gpt_config, 'endpoint') and gpt_config.endpoint:
            print(f"Using custom endpoint: {gpt_config.endpoint}")
            return OpenAI(
                api_key=gpt_config.api_key,
                base_url=gpt_config.endpoint
            ), gpt_config.model_name
        else:
            return OpenAI(api_key=gpt_config.api_key), gpt_config.model_name

    
openai_role_conversions = {
    MessageRole.TOOL_RESPONSE: MessageRole.USER,
    "tool-call": "assistant"
}

class TongGPTEngine(ApiModel):
    def __init__(self, model="tonggpt"):
        client, model_name = get_tonggpt_open_ai_client(model)
        super().__init__(
            model_id=model_name,
            custom_role_conversions=openai_role_conversions,
            client=client
        )
        
    def generate(self, messages, stop_sequences=[], *args, **kwargs) -> str:
        if stop_sequences is None:
            stop_sequences = []
        if "<end_action>" not in stop_sequences:
            stop_sequences.append("<end_action>")
        image_paths = kwargs.get("image_paths", None)
        messages = get_clean_message_list(messages, role_conversions=self.custom_role_conversions)
        print('----------------processed message', messages)
        
        if len(messages) > 1:
            task = messages[1]
            content = task['content']
        elif len(messages) >= 1:
            for msg in messages:
                if msg['role'] == "user":
                    task = msg["content"]
                    content = msg['content']
                    break
        else:
            raise Exception("No messages found")

        if 'Attached image' in content:
            match = re.search(r'Attached image (\d+) paths: ', content)
            if match:
                number = int(match.group(1))
                origin_content = content[:match.start()]
                paths = content[match.end():].split('; ')
                path_list_new = paths[:number]
            else:
                origin_content = content
                path_list_new = []

            messages[1]['content'] = []
            messages[1]['content'].append(dict(type="text", text=origin_content))

            for path_item in path_list_new:
                if 'png' in path_item or 'jpg' in path_item or 'jpeg' in path_item:
                    messages[1]['content'].append(dict(type="image_url", image_url={"url": f"data:image/jpeg;base64,{encode_image(path_item)}"}))
                
        if image_paths is not None and len(image_paths) > 0:
            origin_content = messages[1]['content']
            messages[1]['content'] = []
            messages[1]['content'].append(dict(type="text", text=origin_content))
            
            for path_item in image_paths:
                messages[1]['content'].append(dict(type="image_url", image_url={"url": f"data:image/jpeg;base64,{encode_image(path_item)}"}))
                
        retry = 3
        last_exception = None
        
        for i in range(retry):
            try:
                response = self.client.chat.completions.create(
                    model=self.model_id,
                    messages=messages,
                    stop=stop_sequences,
                )
                token_usage_obj = types.SimpleNamespace() 

                if hasattr(response, 'usage'):
                    usage = response.usage
                    token_usage_obj.input_tokens = getattr(usage, 'prompt_tokens', 0)
                    token_usage_obj.output_tokens = getattr(usage, 'completion_tokens', 0)
                    token_usage_obj.total_tokens = getattr(usage, 'total_tokens', 0)
                
                elif hasattr(response, 'token_usage'):
                    usage_dict = response.token_usage
                    token_usage_obj.input_tokens = usage_dict.get('prompt_tokens', usage_dict.get('input_tokens', 0))
                    token_usage_obj.output_tokens = usage_dict.get('completion_tokens', usage_dict.get('output_tokens', 0))
                    token_usage_obj.total_tokens = usage_dict.get('total_tokens', 0)
                else:
                    token_usage_obj.input_tokens = 0
                    token_usage_obj.output_tokens = 0
                    token_usage_obj.total_tokens = 0
                
                if token_usage_obj.total_tokens > 0:
                    GlobalTokenManager.add(
                        input_tokens=token_usage_obj.input_tokens,
                        output_tokens=token_usage_obj.output_tokens
                    )

                chat_message = response.choices[0].message
                chat_message.token_usage = token_usage_obj
                return chat_message
                
            except RateLimitError as e:
                print(f"Rate limit error on attempt {i+1}, retrying in 10 seconds...")
                last_exception = e
                import time
                time.sleep(10)
            except Exception as e:
                print(f"Unexpected error on attempt {i+1}: {e}")
                last_exception = e
                import time
                time.sleep(2)
        
        error_msg = f"All {retry} attempts failed. Last error: {last_exception}"
        print(f"Final error: {error_msg}")
        raise Exception(error_msg)

    def __call__(self, messages, stop_sequences=[], *args, **kwargs) -> str:
        return self.generate(messages, stop_sequences, *args, **kwargs)