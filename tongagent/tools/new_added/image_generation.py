import os

# from transformers.agents import load_tool, Tool
from smolagents import load_tool, Tool
from tongagent.utils import CACHE_FOLDER, gen_random_id
from diffusers import FluxPipeline
from diffusers import DiffusionPipeline

import torch

class ImageGenerationTool(Tool):
    name = "image_generator"
    description = """[Function]: This is a tool that creates an image according to a prompt, which is a text description.

    [Output]:
    - This tool returns the **path to the generated image file** (e.g., ".cache/generated_image_123.png").
    - You can then use this image path in other tools (if applicable) or as part of your final answer.

    [When to use]: 
    - Use this tool when the user's prompt explicitly asks you to "create an image," "generate a picture," "draw," or "visualize" something based on a text description.
    - This is for creation, not analysis. To analyze an existing image, use `visualizer`.

    [Important Rules]:
    1.  **`prompt` (Required)**: You MUST provide a descriptive text prompt for the image you want to generate.
    2.  **Be Detailed**: The more details you include in the `prompt`, the better the generated image will be. Think about:
        - **Subject**: What is the main thing?
        - **Style**: (e.g., "photorealistic," "cartoon," "watercolor," "oil painting")
        - **Attributes**: Colors, sizes, emotions, actions.
        - **Environment**: Background, lighting, time of day, location.
        - **Quality Enhancers**: (e.g., "high-res," "8k," "cinematic lighting," "award-winning").
    3.  **Return the Image Path**: Once generated, return the path to the image in your final answer or print it for observation.

    [Usage Examples]:
    
    (Example 1: Generating a portrait from a detailed description)
    Thought: The user wants a portrait of John Doe. I should provide a detailed prompt to get a good image.
    Code:
    ```py
    john_doe_portrait = image_generator(prompt="A photorealistic portrait of John Doe, a 55-year-old Canadian man with short brown hair and a friendly smile, wearing a blue shirt. High-resolution, natural light.")
    print(f"Generated image of John Doe: {john_doe_portrait}")
    # If this is the final task, you would then use:
    # final_answer(john_doe_portrait)
    ```<end_action>

    (Example 2: Generating a landscape with specific styles)
    Thought: The user asked for a "red sports car on a coastal road at sunset." I'll add style details.
    Code:
    ```py
    coastal_photo = image_generator(prompt="A high-res, photorealistic image of a sleek red sports car driving on a winding coastal road during a vibrant sunset. Cinematic lighting, deep ocean, clear sky.")
    print(f"Generated coastal car image: {coastal_photo}")
    ```<end_action>
    """
    inputs = {"prompt": {"type": "string", "description": "The image generator prompt. Don't hesitate to add details in the prompt to make the image look better, like 'high-res, photorealistic', etc."}}
    output_type = "any"
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        model_id = "./stable-diffusion-xl-base-1.0"
        if model_id == "black-forest-labs/FLUX.1-dev":
            # model_path = '/scratch/zhangbofei/.cache/huggingface/hub/models--black-forest-labs--FLUX.1-dev/'
            pipeline = FluxPipeline.from_pretrained(model_id, torch_dtype=torch.bfloat16)
        elif model_id == "./stable-diffusion-xl-base-1.0":
            pipeline = DiffusionPipeline.from_pretrained("./stable-diffusion-xl-base-1.0", torch_dtype=torch.float16, use_safetensors=True, variant="fp16")
        else:
            raise ValueError(f"unk model {model_id}")
        self.pipeline = pipeline
        self.pipeline.to("cuda")
        self.model_id = model_id
        # pipeline.enable_model_cpu_offload()
        
    def forward(self, prompt):
        if self.model_id == "./stable-diffusion-xl-base-1.0":
            image = self.pipeline(
                    prompt=prompt
                ).images[0]
        else:
            image = self.pipeline(
                prompt,
                height=512,
                width=512,
                guidance_scale=3.5,
                num_inference_steps=50,
                max_sequence_length=512,
                generator=torch.Generator("cpu").manual_seed(0)
            ).images[0]
            
        output_image_path = os.path.join(CACHE_FOLDER, f"{gen_random_id()}.jpeg")
        image.save(output_image_path)
        # output_image.save(output_image_path)
        print("save to", output_image_path)
        return output_image_path

if __name__ == "__main__":
    tool = ImageGenerationTool()

    image_path = tool.forward("high-res, photorealistic street view")
