# from transformers import AutoProcessor, Tool
from transformers import AutoProcessor
from smolagents import Tool
import torch
from PIL import Image
import numpy as np
import requests
import face_detection

class FaceDetTool(Tool):
    name = "facedetection"
    description = """[Function]: A tool that can detect human faces in given images, outputing the bounding boxes of the human faces."

    [Output]:
    - It returns a **list** of bounding boxes.
    - Each bounding box represents one detected face (e.g., [y_min, x_min, y_max, x_max]).
    - If no faces are found, it returns an **empty list** [].

    [When to use]: 
    - Use this tool when the user's prompt asks to "find faces," "count people," "locate human faces," or "get the bounding box of a face" in an attached image.
    - This is specialized for faces only. For other objects, use 'visualizer'.

    [Important Rules]:
    1.  **`image_path` (Required)**: You MUST provide the exact local path to the image (e.g., "data/a_team_photo.jpg").
    2.  **Check the output**: The result is a list. To count faces, use `len()` on the result. To get coordinates, access the list elements (e.g., `result[0]`).

    [Usage Examples]:
    
    (Example 1: Counting all faces in an image)
    Thought: The user wants to count all the faces in "data/a_team_photo.jpg". I will use facedetection and then get the length of the resulting list.
    Code:
    ```py
    bounding_boxes = facedetection(image_path="data/a_team_photo.jpg")
    face_count = len(bounding_boxes)
    print(f"Found {face_count} faces in the team photo.")
    ```<end_action>

    (Example 2: Finding coordinates for a single face)
    Thought: I need to find the face coordinates in the user's profile picture ".cache/my_profile_pic.png".
    Code:
    ```py
    single_face_box = facedetection(image_path=".cache/my_profile_pic.png")
    if len(single_face_box) > 0:
        print(f"Detected face at coordinates: {single_face_box[0]}")
    else:
        print("No face was detected in the profile picture.")
    ```<end_action>
    """
    
    inputs = {
        "image_path": {
            "description": "The path to the image on which to localize objects. This should be a local path to downloaded image.",
            "type": "string",
        },
    }
    output_type = "any"
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    model = face_detection.build_detector("DSFDDetector", confidence_threshold=.5, nms_iou_threshold=.3)

    def forward(self,image_path:str)-> list:
        img = Image.open(image_path)
        img = img.convert('RGB')
        with torch.no_grad():
            faces = self.model.detect(np.array(img))
        
        W,H = img.size
        objs = []
        for i,box in enumerate(faces):
            x1,y1,x2,y2,c = [int(v) for v in box.tolist()]
            x1,y1,x2,y2 = self.enlarge_face([x1,y1,x2,y2],W,H)
            mask = np.zeros([H,W]).astype(float)
            mask[y1:y2,x1:x2] = 1.0
            objs.append([x1,y1,x2,y2])
        return objs


    def enlarge_face(self,box,W,H,f=1.5):
        x1,y1,x2,y2 = box
        w = int((f-1)*(x2-x1)/2)
        h = int((f-1)*(y2-y1)/2)
        x1 = max(0,x1-w)
        y1 = max(0,y1-h)
        x2 = min(W,x2+w)
        y2 = min(H,y2+h)
        return [x1,y1,x2,y2]
