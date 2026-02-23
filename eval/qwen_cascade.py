import sys
import json
import os
import argparse
import torch
import chromadb
from PIL import Image
from tqdm import tqdm
from safetensors.torch import load_file
import torch.nn as nn
import gc
from transformers import AutoProcessor, AutoModel
from qwen_vl_utils import process_vision_info
try:
    import transformers.modeling_utils
    import transformers.utils.import_utils
    def bypass_safety_check(*args, **kwargs): return True
    transformers.modeling_utils.check_torch_load_is_safe = bypass_safety_check
    transformers.utils.import_utils.check_torch_load_is_safe = bypass_safety_check
except: pass

from transformers import Qwen2_5_VLForConditionalGeneration

from tongagent.agents.data_sampling_agent import create_agent
from tongagent.token_compute.token_monitor import GlobalTokenManager

CACHE_DB_PATH = "./db/chroma_siglip2_giant_db"
ROUTER_CKPT_PATH = "./router/checkpoint/last_model.safetensors"
LOCAL_CLIP_PATH = "./siglip2-giant-opt-patch16-384"
QWEN_MODEL_PATH = "./Qwen2.5-VL-3B-Instruct" 
BASE_IMAGE_DIR = "./data/gta_dataset" 

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
ROUTER_THRESHOLD = 0.586

# Layer 2: Router Model
class MultimodalRouter(nn.Module):
    def __init__(self, model_name):
        super().__init__()
        print(f"Loading Backbone: {model_name}")
        self.backbone = AutoModel.from_pretrained(model_name)
        for param in self.backbone.parameters():
            param.requires_grad = False
            
        print("Auto-detecting feature dimensions...")
        original_mode = self.backbone.training
        self.backbone.eval() 
        with torch.no_grad():
            dummy_ids = torch.zeros((1, 1), dtype=torch.long)
            dummy_mask = torch.ones((1, 1), dtype=torch.long)
            text_out = self.backbone.get_text_features(input_ids=dummy_ids, attention_mask=dummy_mask)
            self.text_dim = text_out.shape[-1]

            dummy_img = torch.zeros((1, 3, 384, 384)) 
            image_out = self.backbone.get_image_features(pixel_values=dummy_img)
            
            self.image_dim = image_out.shape[-1]
            
        self.backbone.train(original_mode)
        print(f"Detected Dimensions -> Text: {self.text_dim}, Image: {self.image_dim}")
        
        self.classifier = nn.Sequential(
            nn.Linear(self.text_dim + self.image_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Linear(64, 2)
        )
        
    def forward(self, input_ids, pixel_values_list, attention_mask=None):
        text_outputs = self.backbone.get_text_features(input_ids=input_ids, attention_mask=attention_mask)
        
        image_embeds_list = []
        for i, px in enumerate(pixel_values_list):
            if px is None:
                zero_vec = torch.zeros((1, self.image_dim), device=input_ids.device, dtype=text_outputs.dtype)
                image_embeds_list.append(zero_vec)
            else:
                px = px.to(input_ids.device)
                if self.backbone.dtype != px.dtype:
                    px = px.to(self.backbone.dtype)
                
                img_feats = self.backbone.get_image_features(pixel_values=px)
                
                if len(img_feats.shape) == 3:
                    img_feats = torch.mean(img_feats, dim=1)
                avg_feat = torch.mean(img_feats, dim=0, keepdim=True)
                
                image_embeds_list.append(avg_feat)

        image_outputs = torch.cat(image_embeds_list, dim=0)
        
        combined_features = torch.cat((text_outputs, image_outputs), dim=1)
        return self.classifier(combined_features)

# Layer 3 Branch A: Base LLM (Native Qwen-VL + Strict System Prompt)
class BaseLLMWrapper:
    def __init__(self, model_path):
        self.model_path = model_path
        print(f"Base LLM Wrapper initialized (Lazy Loading mode).")
        self.latest_memory = []

    def save(self, saved_path, ground_truth, final_answer):
        if saved_path is None: return
        os.makedirs(saved_path, exist_ok=True)
        
        data = {
            "conversations": self.latest_memory,
            "final_answer": str(final_answer),
            "ground_truth": ground_truth,
            "model_type": "BaseLLM_Direct"
        }
        
        json_path = os.path.join(saved_path, "agent_memory.json")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=4, ensure_ascii=False)
            
        print(f"[BaseLLM] Saved result to {json_path}")
        
    def chat(self, task_desc, image_paths):
        try:
            self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                self.model_path,
                dtype=torch.bfloat16,
                attn_implementation="flash_attention_2",
                device_map="auto",
                trust_remote_code=True
            )
            self.model.eval()
            self.processor = AutoProcessor.from_pretrained(self.model_path, trust_remote_code=True)
            print("Base LLM loaded successfully.")
            self.latest_memory = []
        except Exception as e:
            print(f"Base LLM load failed: {e}")
            raise e
        
        pil_images_loaded = []
        if image_paths:
            for p in image_paths:
                if os.path.exists(p):
                    try:
                        pil_images_loaded.append(Image.open(p).convert("RGB"))
                    except: pass

        system_prompt_text = """
                    You are an expert-level, high-precision analytical AI.
                    Your primary directive is:

                    1. Answer based on the context provided by the user (text and/or images).
                    2. Only when the provided context is insufficient or does not contain a full answer, are you allowed to draw on your general knowledge to provide a complete and detailed response.
                    3. Whenever you use your general knowledge, you must prioritize integrating and referencing the information present in the context to ensure maximum alignment with it.
                    4. For any user request, you must produce an answer that is “precise and factual.”

                    Your Response Format:
                    You must follow a strict two-stage process for your output:

                    Part 1: Analysis
                    - Conduct a step-by-step reasoning process based on the evidence.
                    - IMPORTANT: Do NOT state the final answer or conclusion in this section. Keep this section strictly for reasoning and evidence gathering.

                    Part 2: Final Answer
                    - After the analysis is complete, provide the concise result.
                    - Start this section strictly with the tag: `Final Answer:`
                    - The Final Answer should be concise.
                    - The content after this tag must be the direct answer to the user's request.

                    Example of Valid Output:
                    Analysis: [Reasoning process...]
                    Final Answer: [The specific answer]
            """
            
        messages = [{ "role": "system", "content": [{"type": "text", "text": system_prompt_text}] }]

        if pil_images_loaded:
            user_content = []
            for img in image_paths:
                user_content.append({"type": "image", "image": img})
            user_content.append({"type": "text", "text": task_desc})
            messages.append({ "role": "user", "content": user_content })
        else:
            messages.append({ "role": "user", "content": [{"type": "text", "text": task_desc}] })

        token_stats = {"prompt_tokens": 0, "completion_tokens": 0, "task_total_tokens": 0}
        
        try:
            text = self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )

            image_inputs, video_inputs = process_vision_info(messages)

            inputs = self.processor(
                text=[text],
                images=image_inputs,
                videos=video_inputs,
                padding=True,
                return_tensors="pt",
            ).to(self.model.device)
            
            input_token_count = inputs.input_ids.shape[1]
            
            with torch.no_grad():
                generated_ids = self.model.generate(
                    **inputs, 
                    max_new_tokens=1024, 
                    do_sample=True, temperature=0.3, top_p=0.9, repetition_penalty=1.1
                )
            
            total_len = generated_ids.shape[1]
            output_token_count = total_len - input_token_count
            
            token_stats = {
                "prompt_tokens": input_token_count,
                "completion_tokens": output_token_count,
                "task_total_tokens": input_token_count + output_token_count
            }

            generated_ids_trimmed = [out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)]
            output_text = self.processor.batch_decode(generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
            
            self.latest_memory = messages + [
            {"role": "assistant", "content": [{"type": "text", "text": output_text}]}
            ]
            for img in pil_images_loaded: img.close()
            if hasattr(self, 'model'): del self.model
            if hasattr(self, 'processor'): del self.processor
            
            self.model = None
            self.processor = None
            gc.collect()
            torch.cuda.empty_cache()
            
            return output_text, True, token_stats

        except Exception as e:
            print(f"[Base LLM Error] {e}")
            return str(e), False, token_stats

# Layer 3 Branch B: Expert Agent (TongAgent)
class ExpertAgentWrapper:
    def __init__(self, args, engine, lora_path):
        print("Initializing Expert Agent Wrapper (Lazy Load)...")
        self.args = args
        self.engine = engine
        self.lora_path = lora_path
        self.agent = None
    
    def run(self, question, image_paths):
        print("Re-instantiating a fresh Agent for new task...")
        self.agent = create_agent(
            llm_engine=self.engine,
            task="gta", 
            error_tolerance_count=5,
            lora_path=self.lora_path,
            disable_vision=self.args.disable_vision
        )
        if image_paths: self.agent.set_image_paths(image_paths)
        else: self.agent.set_image_paths([])
        
        try:
            result = self.agent.run(question)
            return result, True
        except Exception as e:
            print(f"[Expert Agent Error] {e}")
            return str(e), False

    def save(self, saved_path, gt, result):
        return self.agent.save_trajectory(path=saved_path, ground_truth=gt, final_answer=result)

# AdaTool Pipeline
class AdaToolPipeline:
    def __init__(self, args):
        self.args = args
        
        print(f"Loading Cache: {CACHE_DB_PATH}")
        self.chroma_client = chromadb.PersistentClient(path=CACHE_DB_PATH)
        self.cache_col = self.chroma_client.get_or_create_collection(name="multimodal_cache", metadata={"hnsw:space": "cosine"})
        
        print(f"Loading Router (SigLIP) from {LOCAL_CLIP_PATH}...")
        
        try:
            self.clip_processor = AutoProcessor.from_pretrained(LOCAL_CLIP_PATH)
        except Exception as e:
            print(f"Error loading processor: {e}")
            raise e

        self.router = MultimodalRouter(LOCAL_CLIP_PATH).to(DEVICE)
        self.router.load_state_dict(load_file(ROUTER_CKPT_PATH))
        self.router.eval()
        
        self.base = BaseLLMWrapper(QWEN_MODEL_PATH)
        self.expert = ExpertAgentWrapper(args, args.engine, args.lora_path)

    def get_multimodal_vector(self, text, image_path):
        # image = None
        valid_images = []
        path_list = image_paths if isinstance(image_paths, list) else []
        if isinstance(image_paths, str): path_list = [image_paths]

        for p in path_list:
            if os.path.exists(p):
                try:
                    img = Image.open(p).convert("RGB")
                    valid_images.append(img)
                except: pass
                
        inputs = self.clip_processor(
            text=[text], 
            images=valid_images if valid_images else None, 
            return_tensors="pt", 
            padding='max_length', 
            max_length=64,
            truncation=True
        )
        inputs = {k: v.to(DEVICE) for k, v in inputs.items()}
        
        with torch.no_grad():
            text_raw = self.router.backbone.get_text_features(inputs['input_ids'], inputs.get('attention_mask'))
            text_norm = text_raw / text_raw.norm(p=2, dim=-1, keepdim=True)
            
            if valid_images: 
                img_feats = self.router.backbone.get_image_features(pixel_values=inputs['pixel_values'])
                img_feats_norm = img_feats / img_feats.norm(p=2, dim=-1, keepdim=True)
                img_avg_norm_temp = torch.mean(img_feats_norm, dim=0, keepdim=True)
                img_avg_norm = img_avg_norm_temp / img_avg_norm_temp.norm(p=2, dim=-1, keepdim=True)

            else:
                zero_vec = torch.zeros((1, self.router.image_dim), device=DEVICE, dtype=text_raw.dtype)
                img_avg_norm = zero_vec
                
            db_joint_vector = torch.cat((text_norm, img_avg_norm), dim=1)
        return inputs, db_joint_vector.cpu().numpy()[0].tolist(), valid_images

    def check_cache(self, vector):
        if self.cache_col.count() == 0: return None
        results = self.cache_col.query(query_embeddings=[vector], n_results=1)
        if not results['ids'][0]: return None
        
        similarity = 1 - results['distances'][0][0]
        if similarity > 0.80: # 0.95 # 0.70
            return {"status": "HIT", "score": similarity}
        return None

    def predict_router(self, inputs, has_image):
        with torch.no_grad():
            pixel_values_list = [inputs.get('pixel_values')] if has_image else [None]
            
            logits = self.router(
                input_ids=inputs['input_ids'], 
                pixel_values_list=pixel_values_list, 
                attention_mask=inputs.get('attention_mask')
            )
            probs = torch.softmax(logits, dim=1)
            score_tool = probs[0][1].item()
        return score_tool

    def update_memory(self, item_id, query, image_path, answer, vector):
        self.cache_col.add(
            ids=[str(item_id)],
            embeddings=[vector],
            documents=[query],
            metadatas=[{"attachment_path": image_path if image_path else "", "answer": str(answer)}]
        )

    def process_item(self, item_id, question, image_paths, gt, saved_path, update_memory=False):
        main_image_path = image_paths[0] if len(image_paths) > 0 else None
        
        inputs, vector, image_obj = self.get_multimodal_vector(question, main_image_path)
        
        current_task_tokens = {"prompt_tokens": 0, "completion_tokens": 0, "task_total_tokens": 0}
        
        final_answer = ""
        success = False
        force_base_llm = False
        cache_res = self.check_cache(vector)
        if cache_res:
            print(f"Cache HIT ({cache_res['score']:.4f}) -> Forcing Base LLM (Direct Answer)")
            force_base_llm = True
        
        if not force_base_llm:
            tool_prob = self.predict_router(inputs, image_obj is not None)
            print(f"Router Tool Prob: {tool_prob:.4f} -> ", end="")
        else:
            tool_prob = 0.0
            print(f"Cache Hit -> Skip Router -> ", end="")
            
        # final_answer = ""
        # success = False
        
        active_worker = None
        
        if tool_prob > ROUTER_THRESHOLD:
            print("Expert Agent (Tools)")
            GlobalTokenManager.reset() 
            final_answer, success = self.expert.run(question, image_paths)
            active_worker = self.expert
            agent_report = GlobalTokenManager.get_report()
            current_task_tokens['prompt_tokens'] += agent_report['prompt_tokens']
            current_task_tokens['completion_tokens'] += agent_report['completion_tokens']
            current_task_tokens['task_total_tokens'] += agent_report['task_total_tokens']
        
        else:
            # === Branch A: Base LLM ===
            print("Base LLM (No Tools)")
            final_answer, success, base_tokens = self.base.chat(question, image_paths)
            active_worker = self.base
            current_task_tokens['prompt_tokens'] += base_tokens['prompt_tokens']
            current_task_tokens['completion_tokens'] += base_tokens['completion_tokens']
            current_task_tokens['task_total_tokens'] += base_tokens['task_total_tokens']

        if active_worker:
            active_worker.save(saved_path, gt, final_answer)
        return current_task_tokens, force_base_llm

# Main Execution
if __name__ == "__main__":
    current_dir = os.path.dirname(os.path.abspath(__file__))
    os.chdir(current_dir)

    parser = argparse.ArgumentParser()
    parser.add_argument('--engine', '-e', default="tonggpt")
    parser.add_argument('--lora-path', '-lp', default=None)
    parser.add_argument("--disable-vision", action="store_true")
    parser.add_argument("--online-evolution", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    output_base_dir = "./Qwen_lora/gta_output/"
    with open("./gta_data/gta_dialog.json", "r") as f:
        dataset = json.load(f)
    
    if args.lora_path is None: root_name = "base_model"
    else:
        if "checkpoint-" in args.lora_path:
            path = args.lora_path.strip('/').split("/")
            root_name = "_".join(path[len(path)-2:])
        else:
            root_name = args.lora_path.strip("/").split("/")[-1]
            
    root = os.path.join(output_base_dir, root_name)
    if args.disable_vision: root += "_without_vision"
    if args.online_evolution: root += "_adaptive_online"
    else: root += "_adaptive_static"
    
    print(f"Save root: {root}")
    os.makedirs(root, exist_ok=True)

    pipeline = AdaToolPipeline(args)
    grand_total_tokens = 0
    skipped_count = 0
    
    for item in tqdm(dataset):
        k = item["id"]
        saved_path = os.path.join(root, str(k))
        
        if os.path.exists(saved_path) and not args.overwrite:
            skipped_count += 1
            continue
            
        question = ""
        for dialog in item.get("dialogs", []):
            if dialog.get("role") == "user": question = dialog.get("content", "")
        
        image_paths = []
        for file_info in item.get("files", []):
            if file_info.get("type") == "image" and file_info.get("path"):
                full_img_path = os.path.join(BASE_IMAGE_DIR, file_info["path"])
                image_paths.append(full_img_path)
        
        if len(image_paths) > 0: question += "\nAttachment:\n" + '\n'.join(image_paths)
        gt = item.get("gt_answer", {})
        
        try:
            token_stats, is_cache_hit = pipeline.process_item(k, question, image_paths, gt, saved_path, update_memory=args.online_evolution)
            
            grand_total_tokens += token_stats['task_total_tokens']
            
            json_file_path = os.path.join(saved_path, "agent_memory.json")
            if os.path.exists(json_file_path):
                with open(json_file_path, 'r', encoding='utf-8') as f:
                    saved_data = json.load(f)
                saved_data['prompt_tokens'] = token_stats['prompt_tokens']
                saved_data['completion_tokens'] = token_stats['completion_tokens']
                saved_data['task_total_tokens'] = token_stats['task_total_tokens']
                saved_data['is_cache_hit'] = is_cache_hit 
                with open(json_file_path, 'w', encoding='utf-8') as f:
                    json.dump(saved_data, f, ensure_ascii=False, indent=4)
        except Exception as e:
            print(f"Error processing item {k}: {e}")

    print(f"\nRun Finished. Skipped: {skipped_count}. Total Tokens: {grand_total_tokens}")
