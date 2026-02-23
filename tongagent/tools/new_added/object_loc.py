# from transformers import Tool
from smolagents import Tool
import torch
from PIL import Image
from transformers import OwlViTProcessor, OwlViTForObjectDetection


class ObjectLOCTool(Tool):
    name = "objectlocation"
    description = """[Function]: A tool that can localize objects in given images, outputing the bounding boxes of the objects.
    [Output]:
    - It returns a **list** of bounding boxes.
    - Each bounding box represents one found instance of the object (e.g., [y_min, x_min, y_max, x_max]).
    - If no instances of the object are found, it returns an **empty list** [].

    [When to use]: 
    - Use this when the user's prompt asks to "find," "locate," "where is," or "get the bounding box of" a *specific* item (e.g., "Find the **dog**," "Where are the **cars**?").
    - **Crucial**: This tool finds *locations*. If you need to *answer questions about* an image (e.g., "What color is the car?"), use the `visualizer` tool instead.

    [Important Rules]:
    1.  **`object` (Required)**: You MUST specify the object you are looking for as a string (e.g., "fruit", "dog", "car").
    2.  **`image_path` (Required)**: You MUST provide the exact local path to the image (e.g., ".cache/000000202178.jpg").
    3.  **Check the output**: The result is a list. Use `len()` to count how many were found.

    [Usage Examples]:
    
    (Example 1: Finding all 'fruit' in an image)
    Thought: The user wants to find the bounding boxes for all 'fruit' in the image ".cache/000000202178.jpg".
    Code:
    ```py
    fruit_locations = objectlocation(object="fruit", image_path=".cache/000000202178.jpg")
    print(f"Found {len(fruit_locations)} pieces of fruit.")
    if len(fruit_locations) > 0:
        print(f"The location of the first fruit is: {fruit_locations[0]}")
    ```<end_action>

    (Example 2: Finding 'cats' in a different image)
    Thought: I need to find all the 'cats' in the image "data/pet_photo.png".
    Code:
    ```py
    cat_boxes = objectlocation(object="cat", image_path="data/pet_photo.png")
    if len(cat_boxes) == 0:
        print("No cats were found in this image.")
    else:
        print(f"Detected {len(cat_boxes)} cat(s) at locations: {cat_boxes}")
    ```<end_action>
    """
    inputs = {
        "object": {"description": "the object that need to be localized", "type": "string"},
        "image_path": {
            "description": "The path to the image on which to localize objects. This should be a local path to downloaded image.",
            "type": "string",
        },
    }
    output_type = "any"


    model_path = "./owlvit-base-patch32"

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    processor = OwlViTProcessor.from_pretrained(model_path)
    model = OwlViTForObjectDetection.from_pretrained(model_path)
    model = model.to(device)

    def forward(self, object: str, image_path: str) -> list:
        image = Image.open(image_path)
        image = image.convert('RGB')

        texts=[]
        texts.append(f'a photo of {object}')
        texts=[texts]    

        inputs = self.processor(text=texts, images=image, return_tensors="pt")
        inputs=inputs.to(self.device)
        outputs = self.model(**inputs)

        target_sizes = torch.Tensor([image.size[::-1]])
        results = self.processor.post_process_object_detection(outputs=outputs, threshold=0.1, target_sizes=target_sizes)

        i = 0  
        text = texts[i]   
        output=[]

        for box, score, pred in zip(results[i]["boxes"], results[i]["scores"], results[i]["labels"]):
            # output.append(dict(score=score.item(), label=text[pred], box=[round(i, 2) for i in box.tolist()]))
            output.append([round(i, 2) for i in box.tolist()])

        return output
