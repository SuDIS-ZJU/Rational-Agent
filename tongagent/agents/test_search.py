from tongagent.llm_engine.gpt import TongGPTEngine 
from tongagent.tools.web_surfer import SearchInformationTool, VisitTool, WebQATool 
from tongagent.prompt import SearchTool_PROMPT
from smolagents.agents import EMPTY_PROMPT_TEMPLATES
from smolagents import CodeAgent
custom_prompts = EMPTY_PROMPT_TEMPLATES.copy()
custom_prompts['system_prompt'] = SearchTool_PROMPT
def create_agent_searchtool() -> CodeAgent:
    llm_engine = TongGPTEngine()
    toolbox = [SearchInformationTool(),
                VisitTool(),
                WebQATool(),
                ]
    react_agent = CodeAgent(
        model=llm_engine,
        tools=toolbox,
        max_steps=3,
        prompt_templates = custom_prompts,
        add_base_tools=False,
        planning_interval=None
    )
    return react_agent
