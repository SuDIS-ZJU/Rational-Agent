from typing import Optional

from sympy import true

from tongagent.tools.web_surfer import (
    SearchInformationTool,
    NavigationalSearchTool,
    VisitTool,
    PageUpTool,
    PageDownTool,
    FinderTool,
    FindNextTool,
    ArchiveSearchTool,
)
from tongagent.tools.visual_qa import VisualQAGPT4Tool
from tongagent.tools.new_added.face_det import FaceDetTool
from tongagent.tools.new_added.object_loc import ObjectLOCTool
from tongagent.tools.new_added.ocr import OCRTool
from tongagent.tools.new_added.seg import SegTool
from tongagent.tools.new_added.image_edit import ImageEditTool
from tongagent.tools.mdconvert import MarkdownConverter
from tongagent.tools.web_surfer import WebQATool, DownloadTool
from tongagent.llm_engine.gpt import TongGPTEngine
# from transformers.agents.agents import Tool
from smolagents import Tool, load_tool
# from transformers.agents import load_tool

class TextInspectorTool(Tool):
    name = "inspect_file_as_text"
    description = """[Function]: You cannot load files yourself: instead call this tool to read a file as markdown text and ask questions about it. This tool handles the following file extensions: [".html", ".htm", ".xlsx", ".pptx", ".wav", ".mp3", ".flac", ".pdf", ".docx"], and all other types of text files. IT DOES NOT HANDLE IMAGES.

    [When to use]: 
    - Use this when the user's prompt provides a file path for a document, presentation, spreadsheet, audio file, or any text file.
    - Supported extensions include: ".html", ".htm", ".xlsx", ".pptx", ".wav", ".mp3", ".flac", ".pdf", ".docx", ".txt", ".py", ".md", etc.

    [!!! CRITICAL WARNINGS !!!]:
    1.  **DO NOT USE FOR IMAGES**: If the file is an image (e.g., ".jpg", ".png", ".jpeg"), you MUST use the `visualizer` tool.
    2.  **DO NOT USE FOR LIVE WEBSITES**: If you have a URL (e.g., "https://www.example.com"), you MUST use the `ask_search_agent` tool. This tool only handles local files.

    [Important Rules - Two Modes]:
    
    1.  **Mode 1: Get Full Content (No `question` parameter)**
        - Use this when you want to read the *entire* file.
        - Just provide the `file_path`.
    
    2.  **Mode 2: Ask a Question (Provide `file_path` AND `question`)**
        - Use this to find *specific* information (e.g., "What is the total revenue?", "Summarize this document").
        - Provide both the `file_path` and a clear `question`.

    [Usage Examples]:
    
    (Example 1: Getting full content of a DOCX file - Mode 1)
    Thought: The user wants to read the entire ".cache/annual_report.docx" file. I will call the tool with only the file_path.
    Code:
    ```py
    doc_content = inspect_file_as_text(file_path=".cache/annual_report.docx")
    print(doc_content)
    ```<end_action>

    (Example 2: Asking a question about an XLSX file - Mode 2)
    Thought: The user wants to know "What was the total revenue for Q3?" from ".cache/sales_data.xlsx". I will provide both file_path and question.
    Code:
    ```py
    q3_revenue = inspect_file_as_text(file_path=".cache/sales_data.xlsx", question="What was the total revenue for Q3?")
    print(q3_revenue)
    ```<end_action>
    
    (Example 3: Asking a question about a PDF file - Mode 2)
    Thought: The user provided "data/research.pdf" and wants the summary.
    Code:
    ```py
    summary = inspect_file_as_text(file_path="data/research.pdf", question="Please provide a brief summary of this paper.")
    print(summary)
    ```<end_action>
    """
    inputs = {
        "question": {
            "description": "[Optional]: Your question, as a natural language sentence. Provide as much context as possible. Do not pass this parameter if you just want to directly return the content of the file.",
            "type": "string",
            "nullable": True,
        },
        "file_path": {
            "description": "The path to the file you want to read as text. Must be a '.something' file, like '.pdf'. If it is an image, use the visualizer tool instead! DO NOT USE THIS TOOL FOR A WEBPAGE: use the search tool instead!",
            "type": "string",
        },
    }
    output_type = "string"
    md_converter = MarkdownConverter()

    llm_engine = TongGPTEngine()
    
    def forward(self, file_path: str, question: Optional[str] = None) -> str:
        initial_exam_mode = False
        if not os.path.exists(file_path):
            return "File not found: " + file_path
        result = self.md_converter.convert(file_path)

        if file_path[-4:] in ['.png', '.jpg']:
            raise Exception("Cannot use inspect_file_as_text tool with images: use visualizer instead!")

        if result is None:
            return "Get empty content from file: " + file_path
        
        if ".zip" in file_path:
            return result.text_content
        
        if not question:
            return result.text_content
        
        if initial_exam_mode:
            messages = [
                {
                    "role": "user",
                    "content": "Here is a file:\n### "
                    + str(result.title)
                    + "\n\n"
                    + result.text_content[:70000],
                },
                {
                    "role": "user",
                    "content": question,
                },
            ]
            return self.llm_engine(messages)
        else:
            messages = [
                {
                    "role": "user",
                    "content": "You will have to write a short caption for this file, then answer this question:"
                    + question,
                },
                {
                    "role": "user",
                    "content": "Here is the complete file:\n### "
                    + str(result.title)
                    + "\n\n"
                    + result.text_content[:70000],
                },
                {
                    "role": "user",
                    "content": "Now answer the question below. Use these three headings: '1. Short answer', '2. Extremely detailed answer', '3. Additional Context on the document and question asked'."
                    + question,
                },
            ]
            return self.llm_engine(messages)

def get_general_tool_box():
    WEB_TOOLBOX = [
        SearchInformationTool(),
        VisitTool(),
        WebQATool()
        # PageUpTool(),
        # PageDownTool(),
        # FinderTool(),
        # FindNextTool(),
        # ArchiveSearchTool(),
    ]

    ti_tool = TextInspectorTool()
    image_generation_tool = load_tool("m-ric/text-to-image")

    MODEL_TOOLBOX = [
        # SearchTool(),
        VisualQAGPT4Tool(),  # VisualQATool(),
        FaceDetTool(),
        ObjectLOCTool(),
        ti_tool,
        image_generation_tool,
        OCRTool(),
        SegTool(),
        ImageEditTool()
    ]

    TOOL_BOX = WEB_TOOLBOX + MODEL_TOOLBOX
    return TOOL_BOX

def get_tool_box_gaia():
    TOOL_BOX_GAIA = [
        VisualQAGPT4Tool(),
        TextInspectorTool()
    ]
    return TOOL_BOX_GAIA


from tongagent.tools.new_added.image_generation import ImageGenerationTool

def get_visual_model_tool_box():
    MODEL_TOOLBOX = [
        VisualQAGPT4Tool(),
        FaceDetTool(),
        ObjectLOCTool(),
        TextInspectorTool(),
        ImageGenerationTool(),
        # OCRTool(),
        SegTool(),
        ImageEditTool()
    ]
    return MODEL_TOOLBOX
# def get_visual_model_tool_box():
#     MODEL_TOOLBOX = [
#         VisualQAGPT4Tool(),
#         FaceDetTool(),
#         ObjectLOCTool(),
#         TextInspectorTool(),
#         ImageGenerationTool(),
#         # OCRTool(),
#         SegTool(),
#         ImageEditTool()
#     ]
#     return MODEL_TOOLBOX

def get_visual_model_tool_box_for_gaia():
    MODEL_TOOLBOX = [
        VisualQAGPT4Tool(),
        #FaceDetTool(),
        #ObjectLOCTool(),
        TextInspectorTool(),
        #ImageGenerationTool(),
        # OCRTool(),
        #SegTool(),
        #ImageEditTool()
    ]
    return MODEL_TOOLBOX
