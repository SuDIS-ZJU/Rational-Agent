from PIL import Image
import base64
from io import BytesIO
import json
import os
import requests
from typing import Optional
from huggingface_hub import InferenceClient
# from transformers import AutoProcessor, Tool
from transformers import AutoProcessor
from smolagents import Tool
import uuid
import mimetypes
from openai import AzureOpenAI, OpenAI
import time

from tongagent.utils import load_config
from tongagent.token_compute.token_monitor import GlobalTokenManager
# from dotenv import load_dotenv

# load_dotenv(override=True)

# Function to encode the image
def encode_image(image_path):
    if image_path.startswith("http"):
        user_agent = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/119.0.0.0 Safari/537.36 Edg/119.0.0.0"
        request_kwargs = {
            "headers": {"User-Agent": user_agent},
            "stream": True,
        }

        # Send a HTTP request to the URL
        response = requests.get(image_path, **request_kwargs)
        response.raise_for_status()
        content_type = response.headers.get("content-type", "")

        extension = mimetypes.guess_extension(content_type)
        if extension is None:
            extension = ".download"
    
        fname = str(uuid.uuid4()) + extension
        download_path = os.path.abspath(os.path.join("downloads", fname))

        with open(download_path, "wb") as fh:
            for chunk in response.iter_content(chunk_size=512):
                fh.write(chunk)

        image_path = download_path

    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode('utf-8')

headers = {
    "Content-Type": "application/json",
    "Authorization": f"Bearer {os.getenv('OPENAI_API_KEY')}"
}


import base64
import requests
from PIL import Image
from io import BytesIO

def pil_image_to_base64(image):
    buffered = BytesIO()
    image.save(buffered, format='PNG')
    img_str = base64.b64encode(buffered.getvalue()).decode("utf-8")
    return img_str



def resize_image(image_path):
    img = Image.open(image_path)
    width, height = img.size
    img = img.resize((int(width / 2), int(height / 2)))
    new_image_path = f"resized_{image_path}"
    img.save(new_image_path)
    return new_image_path



class VisualQAGPT4Tool(Tool):
    name = "visualizer"
    description = """[Function]:A tool that can answer questions about attached images.

    [When to use]: 
    - Use this tool **any time** the user's prompt includes an image attachment. You will see the file path (e.g., 'data/table1.jpg', 'data/gta_dataset/img_1.jpg') as part of the user's message.
    - Use this for any task involving visual understanding: "What is this?", "Read the text in this image", "How many cars are in the picture?", "Extract the table data".

    [Important Rules]:
    1.  **`image_path` (Required)**: You MUST provide the exact path to the image you want to analyze (e.g., "data/table1.jpg").
    2.  **`question` (Optional)**: 
        - **To ask a specific question**: Provide a clear question (e.g., "What text is on the sign?").
        - **To get a general description**: If you OMIT the `question` parameter, the tool will return a detailed caption of the image.

    [Usage Examples]:
    
    (Example 1: Extracting Table Data from a single image)
    Thought: The user attached 'data/table1.jpg' and wants me to extract the data from the table.
    Code:
    ```py
    table_data = visualizer(question="Please extract the data from the table in the image.", image_path="data/table1.jpg")
    print(table_data)
    ```<end_action>

    (Example 2: Looping through a folder to identify objects)
    Thought: The user wants to identify fruits in all images in the '.cache/output' folder. I must loop through them and call visualizer for each one.
    Code:
    ```py
    import os # Make sure 'os' is in authorized_imports
    image_folder_path = '.cache/output'
    image_files = [file for file in os.listdir(image_folder_path) if file.endswith(('.jpg', '.png', '.jpeg'))]
    all_fruits = {}
    for image_file in image_files:
        image_path = os.path.join(image_folder_path, image_file)
        fruit_type = visualizer(question="What types of fruits are visible in this image?", image_path=image_path)
        all_fruits[image_file] = fruit_type
        print(f"Fruits in {image_file}: {fruit_type}")
    print("Completed fruit analysis:", all_fruits)
    ```<end_action>
    
    (Example 3: Getting a detailed caption - 'question' is omitted)
    Thought: The user attached 'data/gta_dataset/img_1.jpg' and just asked "What is this?". I will get a detailed caption.
    Code:
    ```py
    caption = visualizer(image_path="data/gta_dataset/img_1.jpg")
    print(caption)
    ```<end_action>
    """

    inputs = {
        "question": {"description": "the question to answer", "type": "string", "nullable": True},
        "image_path": {
            "description": "The path to the image on which to answer the question",
            "type": "string",
        },
    }
    output_type = "string"


    config = load_config()
    # API_BASE = "https://api.tonggpt.mybigai.ac.cn/proxy"
    if config.search_agent.model_name.lower().startswith("qwen"):
        print("Initializing Qwen API client (DashScope)...")
        client = OpenAI(
            api_key=config.visualizer.api_key,
            base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        )
        # from tongagent.llm_engine.qwen import QwenEngine
        # client = QwenEngine(config.visualizer.model_name)
    else:
        REGION = config.visualizer.region
        client = AzureOpenAI(
            api_key=config.visualizer.api_key,
            api_version="2024-02-01",
            azure_endpoint=f"{API_BASE}/{REGION}",
        )

    def get_chat_response(self, messages, model="qwen3-vl-plus", temperature=1, max_tokens=2048, n=1, patience=10, sleep_time=2):
        while patience > 0:
            patience -= 1
            try:
                # print(messages[0])
                # print(" CONNECTING TO GPT4-V")
                response = self.client.chat.completions.create(
                    model=model,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    n=n
                )
                GlobalTokenManager.add(
                    input_tokens=response.usage.prompt_tokens,
                    output_tokens=response.usage.completion_tokens
                )
                if n == 1:
                    prediction = response.choices[0].message.content.strip()
                    if prediction:
                        return prediction
                else:
                    prediction = [choice.message.content.strip() for choice in response.choices]
                    if prediction[0]:
                        return prediction
            except Exception as e:
                print(e)
                if sleep_time > 0:
                    time.sleep(sleep_time)
                pass
        return ""



    def forward_qwen(self, question: Optional[str], image_path: str) -> str:
        add_note = False
        if type(question) is not str:
            raise Exception("parameter question should be a string.")
        if not question:
            add_note = True
            question = "Please write a detailed caption for this image."
        
        image_paths = []
        if isinstance(image_path, str):
            image_paths = [image_path]
        else:
            print ('The type of input image is ', type(image_path))
            raise Exception("The type of input image should be string (image path)")

        messages = [
            {"role": "user", "content": question}
        ]
        output = self.client.call_vlm(
            messages,
            image_paths = image_paths
        )

        if add_note:
            output = f"You did not provide a particular question, so here is a detailed caption for the image: {output}"

        return output
    
    def forward_gpt(self, question: Optional[str], image_path: str) -> str:
        add_note = False
        if type(question) is not str:
            raise Exception("parameter question should be a string.")
        if not question:
            add_note = True
            question = "Please write a detailed caption for this image."
            
        if isinstance(image_path, str):
            base64_image = encode_image(image_path)
            
            mime_type, _ = mimetypes.guess_type(image_path)
            if mime_type is None:
                mime_type = "image/jpeg"

        elif image_path is None:
            raise Exception("Image_path is None, please provide a valid image path")
        else:
            print('The type of input image is ', type(image_path))
            raise Exception("The type of input image should be string (image path)")

            
        messages=[
            {
                'role': 'user',
                'content': [
                    {
                        "type": "text",
                        "text": question
                    },
                    {   
                        "type": "image_url",
                        "image_url": {"url": f"data:{mime_type};base64,{base64_image}"}
                    }
                ]
            }
        ]

        response = self.get_chat_response(messages=messages, model=self.config.visualizer.model_name, temperature=1, max_tokens=500)
        output=response

        if add_note:
            output = f"You did not provide a particular question, so here is a detailed caption for the image: {output}"

        return output

    
    def forward(self, question: Optional[str], image_path: str) -> str:

            return self.forward_gpt(question, image_path)