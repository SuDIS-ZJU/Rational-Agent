# from transformers import Tool
from smolagents import Tool
from PIL import Image
from diffusers import StableDiffusionInstructPix2PixPipeline, EulerAncestralDiscreteScheduler
from tongagent.utils import CACHE_FOLDER, gen_random_id
import torch
import os

class ModelSingleton():
    def __new__(cls):
        if hasattr(cls, "pipe"):
            return cls
        model_id = "timbrooks/instruct-pix2pix"
        pipe = StableDiffusionInstructPix2PixPipeline.from_pretrained(model_id, torch_dtype=torch.float16, safety_checker=None)
        pipe.to("cuda")
        pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(pipe.scheduler.config)
        cls.pipe = pipe
        return cls
        
class ImageEditTool(Tool):
    name = "image_edit"
    description = """
    [Function]: A tool that can edit image based on the user prompt. Return a file path for printing.

    [Output]:
    - Returns the file path to the **newly created, edited** image (e.g., ".cache/edited_image_456.png").
    - It does **not** modify the original file.

    [When to use]: 
    - Use this when the user's prompt asks to "edit," "modify," "change," "add [something] to," "remove [something] from," or "change the style of" an **existing, attached image**.

    [!!! CRITICAL WARNINGS !!!]:
    1.  **For Modifying ONLY**: This tool *modifies* an existing image. To *create a new* image from only text, you MUST use `image_generator`.
    2.  **For Editing, NOT Analyzing**: To *ask questions* about an image (e..g, "What color is the car?"), you MUST use `visualizer`.

    [Important Rules]:
    1.  **`image_path` (Required)**: You MUST provide the exact path to the source image you want to edit (e.g., ".cache/my_photo.jpg").
    2.  **`prompt` (Required)**: You MUST provide a clear, descriptive instruction of the edit you want to make (e.g., "Make the car red," "Add sunglasses to the person," "Turn this into a cartoon").

    [Usage Examples]:
    
    (Example 1: Changing the artistic style)
    Thought: The user wants to apply a "watercolor painting" style to ".cache/my_photo.jpg". I will use image_edit with that prompt.
    Code:
    ```py
    file_path = ".cache/my_photo.jpg"
    edit_request = "Make this photo look like a watercolor painting."
    new_image_path = image_edit(prompt=edit_request, image_path=file_path)
    print(f"New image saved to: {new_image_path}")
    ```<end_action>

    (Example 2: Changing an object's color)
    Thought: The user wants to change the car's color to "bright blue" in the file ".cache/car_image.png".
    Code:
    ```py
    image_file = ".cache/car_image.png"
    color_change_prompt = "Change the color of the car to bright blue."
    edited_path = image_edit(prompt=color_change_prompt, image_path=image_file)
    print(f"Edited car image: {edited_path}")
    ```<end_action>
    """
    inputs = {
        "prompt": {
            "description": "The user prompt that instruct how to edit the image.",
            "type": "string",
        },
        "image_path": {
            "description": "The image path that this tool will try to edit.",
            "type": "string",
        },
    }
    output_type = "string"
    
    
    def forward(self, prompt: str, image_path: str) -> str:
        print("ImageEditTool input", prompt, image_path)
        image = Image.open(image_path).convert("RGB")        
        images = ModelSingleton().pipe(prompt, image=image, num_inference_steps=10, image_guidance_scale=1).images
        output_image = images[0]
        output_image_path = os.path.join(CACHE_FOLDER, f"{gen_random_id()}.png")
        output_image.save(output_image_path)
        print("save to", output_image_path)
        return output_image_path