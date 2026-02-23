from tongagent.llm_engine.gpt import TongGPTEngine
from tongagent.llm_engine.minicpm import MiniCPMEngine
from tongagent.llm_engine.qwen import QwenEngine
from tongagent.llm_engine.qwen2 import Qwen2VLEngine
from tongagent.llm_engine.qwen25 import Qwen25Engine
from tongagent.llm_engine.internvl2 import InternVL2Engine
from tongagent.llm_engine.cpmsmall import CPMSmallEngine
from tongagent.llm_engine.cpmlla import CPMLalEngine
from tongagent.llm_engine.closed_model_qwen import Qwenmax
from tongagent.llm_engine.closed_model_gpt import gptcom
from tongagent.utils import load_config
from tongagent.llm_engine.llava import LLaVAEngine
def get_llm_engine(
    engine_type=None,
    lora_path=None,
    disable_vision=False,
):
    if not isinstance(engine_type, str) and engine_type is not None:
        print(f"Detected pre-initialized engine: {engine_type}")
        return engine_type
    
    config = load_config()
    if engine_type is None:
        engine_type = config.agent_controller.engine_type
        
    if engine_type == "qwen":
        return QwenEngine(
            model_id=config.qwen.model_name,
            lora_path=lora_path
        )
    elif engine_type == "qwen25":
        return Qwen25Engine(
            model_id=config.qwen25.model_name,
            lora_path=lora_path
        )
    elif engine_type == "qwensmall":
        return Qwen25Engine(
            model_id=config.qwensmall.model_name,
            lora_path=lora_path
        )
    elif engine_type == "qwen2":
        return Qwen2VLEngine(
            model_id=config.qwen2.model_name,
            lora_path=lora_path
        )
    elif engine_type == "tonggpt":
        return TongGPTEngine(engine_type)
    elif engine_type == "minicpm":
        return MiniCPMEngine(
            model = lora_path,
            disable_vision=disable_vision
        ),
    elif engine_type == "qwenmax":
        return Qwenmax(
            model_id=config.qwenmax.model_name
        )
    elif engine_type == "gptcom":
        return gptcom(
            model_id=config.gptcom.model_name
        )
    elif engine_type == "cpmlla":
        return CPMLalEngine(
            model=config.cpmlla.model_name,
            disable_vision=disable_vision
            # lora_path=lora_path,
        )
    elif engine_type == "cpmsmall":
        return CPMSmallEngine(
            model = lora_path,
            disable_vision=disable_vision
        )
    elif engine_type == "internvl2":
        return InternVL2Engine(
            model_name=config.internvl2.model_name,
            lora_path=lora_path
        )
    elif engine_type == "llava":
        return LLaVAEngine(
            model_name=config.llava.model_name,
        )
    else:
        raise ValueError(f"Unknown LLM engine {engine_type}")
    