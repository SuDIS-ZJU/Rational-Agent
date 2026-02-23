import json
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from transformers import AutoProcessor, AutoModel, get_cosine_schedule_with_warmup
from PIL import Image
import os
from tqdm import tqdm
import random
from sklearn.model_selection import train_test_split
from safetensors.torch import save_file, load_file

json_path = "./data/router_qwensmall.json"

save_dir = "./router/checkpoint/"
IMAGE_ROOT = "./data/MAT/"
local_model_path = "./siglip2-giant-opt-patch16-384"

device = "cuda" if torch.cuda.is_available() else "cpu"
batch_size = 4
learning_rate = 2e-5
epochs = 5
logging_steps = 1 
accumulation_steps = 8 

if not os.path.exists(save_dir):
    os.makedirs(save_dir)
print(f"DEBUG: I am saving to {os.path.abspath(save_dir)}")
log_file_path = os.path.join(save_dir, "trainer_state.json")

last_model_path = os.path.join(save_dir, "last_model.safetensors")

training_config = {
    "model_name": local_model_path,
    "batch_size": batch_size,
    "effective_batch_size": batch_size * accumulation_steps,
    "accumulation_steps": accumulation_steps,
    "learning_rate": learning_rate,
    "epochs": epochs,
    "device": device,
    "split_ratio": "8:1:1 (Train:Val:Test)",
    "weight_class_0": 6.0,
    "weight_class_1": 1.0,
}

class RouterDataset(Dataset):
    def __init__(self, data_list, processor):
        self.data = data_list
        self.processor = processor

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]

        path_list = item.get('image_paths', [])
        
        if not isinstance(path_list, list):
            path_list = []

        valid_images = []
        for p in path_list:
            p_clean = p.strip()
            if not p_clean: 
                continue

            if os.path.isabs(p_clean):
                full_path = p_clean
            else:
                full_path = os.path.join(IMAGE_ROOT, p_clean)
            
            if os.path.exists(full_path):
                try:
                    img = Image.open(full_path).convert("RGB")
                    valid_images.append(img)
                except:
                    pass
        
        process_args = {
            "text": [item['text']],
            "return_tensors": "pt",
            "padding": "max_length",
            "max_length": 64,
            "truncation": True,
            "return_attention_mask": True
        }
        if valid_images:
            process_args["images"] = valid_images
        else:
            process_args["images"] = None
            
        inputs = self.processor(**process_args)
        if 'attention_mask' in inputs:
            attn_mask = inputs['attention_mask'].squeeze(0)
        else:
            input_ids_tensor = inputs['input_ids'].squeeze(0)
            if hasattr(self.processor, 'tokenizer') and self.processor.tokenizer.pad_token_id is not None:
                pad_id = self.processor.tokenizer.pad_token_id
                attn_mask = (input_ids_tensor != pad_id).long()
            else:
                attn_mask = torch.ones_like(input_ids_tensor)

        result = {
            'input_ids': inputs['input_ids'].squeeze(0),
            'attention_mask': attn_mask,
            'pixel_values': inputs.get('pixel_values')
        }
        return result, torch.tensor(item['label'], dtype=torch.long)

def router_collate_fn(batch):
    input_ids = torch.stack([item[0]['input_ids'] for item in batch])
    attention_mask = torch.stack([item[0]['attention_mask'] for item in batch])
    labels = torch.stack([item[1] for item in batch])
    pixel_values_list = [item[0]['pixel_values'] for item in batch]
    return input_ids, attention_mask, pixel_values_list, labels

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
                avg_feat = torch.mean(img_feats, dim=0, keepdim=True)
                image_embeds_list.append(avg_feat)
        image_outputs = torch.cat(image_embeds_list, dim=0)
        combined_features = torch.cat((text_outputs, image_outputs), dim=1)
        return self.classifier(combined_features)

try:
    processor = AutoProcessor.from_pretrained(local_model_path)
except Exception as e:
    print(f"Processor load failed: {e}")
    exit(1)

all_data = []
print(f"Loading all data from: {json_path} ...")

try:
    with open(json_path, 'r', encoding='utf-8') as f:
        all_data = json.load(f)
    print(f"Total items loaded: {len(all_data)}")
except FileNotFoundError:
    print(f"File not found: {json_path}")
    exit(1)
except json.JSONDecodeError:
    print(f"Error decoding JSON. Please check file format.")
    exit(1)

train_data_list, temp_data_list = train_test_split(all_data, test_size=0.2, random_state=42, shuffle=True)
val_data_list, test_data_list = train_test_split(temp_data_list, test_size=0.5, random_state=42, shuffle=True)

print("-" * 40)
print(f"Data Split Summary (8:1:1):")
print(f"  Train Set: {len(train_data_list)} items")
print(f"  Val Set  : {len(val_data_list)} items")
print(f"  Test Set : {len(test_data_list)} items")
print("-" * 40)

train_dataset = RouterDataset(train_data_list, processor)
val_dataset = RouterDataset(val_data_list, processor)
test_dataset = RouterDataset(test_data_list, processor)

train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, collate_fn=router_collate_fn, num_workers=4)
val_dataloader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, collate_fn=router_collate_fn, num_workers=4)
test_dataloader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, collate_fn=router_collate_fn, num_workers=4)

model = MultimodalRouter(model_name=local_model_path).to(device)
optimizer = optim.Adam(model.classifier.parameters(), lr=learning_rate)

steps_per_epoch = len(train_dataloader) // accumulation_steps
total_training_steps = steps_per_epoch * epochs

scheduler = get_cosine_schedule_with_warmup(
    optimizer, 
    num_warmup_steps=int(total_training_steps * 0.1),
    num_training_steps=total_training_steps
)

class_weights = torch.tensor([training_config["weight_class_0"], training_config["weight_class_1"]]).to(device)
criterion = nn.CrossEntropyLoss(weight=class_weights)

def run_validation(model, dataloader, criterion, device, desc="Validating"):
    model.eval()
    val_loss = 0
    val_total = 0
    
    all_preds = []
    all_labels = []
    
    with torch.no_grad(): 
        progress_bar = tqdm(dataloader, desc=desc, leave=False)
        for input_ids, attention_mask, pixel_values_list, labels in progress_bar:
            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)
            labels = labels.to(device)
            
            logits = model(input_ids, pixel_values_list, attention_mask)
            loss = criterion(logits, labels)
            
            val_loss += loss.item() * labels.size(0)
            val_total += labels.size(0)
            
            _, predicted = torch.max(logits.data, 1)
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            
    model.train() 
    
    avg_val_loss = val_loss / val_total

    precision, recall, f1, _ = precision_recall_fscore_support(
        all_labels, all_preds, average='macro', zero_division=0
    )
    acc = accuracy_score(all_labels, all_preds) * 100

    report = classification_report(all_labels, all_preds, digits=4, zero_division=0)
    
    return {
        "loss": avg_val_loss,
        "acc": acc,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "report_str": report
    }
    
print(f"Start Training on {device}...")

trainer_state = {
    "config": training_config,
    "log_history": []
}

global_step = 0 

for epoch in range(epochs):
    model.train()
    total_train_loss = 0
    correct_all = 0
    total_all = 0
    
    optimizer.zero_grad()
    
    progress_bar = tqdm(enumerate(train_dataloader), total=len(train_dataloader), desc=f"Epoch {epoch+1}/{epochs} (Train)")
    
    for step, (input_ids, attention_mask, pixel_values_list, labels) in progress_bar:
        input_ids = input_ids.to(device)
        attention_mask = attention_mask.to(device)
        labels = labels.to(device)
        
        logits = model(input_ids, pixel_values_list, attention_mask)
        loss = criterion(logits, labels)
        
        loss = loss / accumulation_steps
        loss.backward()
        
        current_loss_scalar = loss.item() * accumulation_steps
        total_train_loss += current_loss_scalar
        
        _, predicted = torch.max(logits.data, 1)
        batch_correct = (predicted == labels).sum().item()
        batch_total = labels.size(0)
        current_batch_acc = 100 * batch_correct / batch_total
        
        total_all += batch_total
        correct_all += batch_correct
        
        if (step + 1) % accumulation_steps == 0:
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            global_step += 1

            if global_step % logging_steps == 0:
                current_lr = optimizer.param_groups[0]['lr']
                progress_bar.set_postfix(loss=f"{current_loss_scalar:.4f}", acc=f"{current_batch_acc:.1f}%", lr=f"{current_lr:.1e}")
                
                log_entry = {
                    "step": global_step,
                    "epoch": epoch + (step + 1) / len(train_dataloader),
                    "train_loss": current_loss_scalar,
                    "train_acc": current_batch_acc,
                    "learning_rate": current_lr
                }
                trainer_state["log_history"].append(log_entry)
                with open(log_file_path, 'w', encoding='utf-8') as f:
                    json.dump(trainer_state, f, indent=2, ensure_ascii=False)
        else:
             progress_bar.set_postfix(loss=f"{current_loss_scalar:.4f}", acc=f"{current_batch_acc:.1f}%", status="Accum")

    avg_train_loss = total_train_loss / len(train_dataloader)
    train_acc = 100 * correct_all / total_all
    
    val_metrics = run_validation(model, val_dataloader, criterion, device, desc="Validating")
    
    print(f"\n[Epoch {epoch+1}] Train Loss: {avg_train_loss:.4f} | Train Acc: {train_acc:.2f}%")
    print(f"[Epoch {epoch+1}] Val Loss: {val_metrics['loss']:.4f} | Val Acc: {val_metrics['acc']:.2f}%")
    print(f"Val Precision: {val_metrics['precision']:.4f} | Recall: {val_metrics['recall']:.4f} | F1: {val_metrics['f1']:.4f}")

    print(f" >> Saving current epoch model to {last_model_path}...")
    state_dict = model.state_dict()
    for k, v in state_dict.items():
        if isinstance(v, torch.Tensor): state_dict[k] = v.contiguous()
    save_file(state_dict, last_model_path)

    trainer_state["log_history"].append({
        "step": global_step,
        "epoch": epoch + 1,
        "type": "epoch_end",
        "train_loss": avg_train_loss,
        "train_acc": train_acc,
        "val_loss": val_metrics['loss'],
        "val_acc": val_metrics['acc'],
        "val_precision": val_metrics['precision'],
        "val_recall": val_metrics['recall'],
        "val_f1": val_metrics['f1']
    })
    with open(log_file_path, 'w', encoding='utf-8') as f:
        json.dump(trainer_state, f, indent=2, ensure_ascii=False)

print("\n" + "="*50)
print("TRAINING FINISHED. STARTING FINAL TEST...")
print("="*50)

if os.path.exists(last_model_path):
    print(f"Loading LAST model from: {last_model_path}")
    state_dict = load_file(last_model_path)
    model.load_state_dict(state_dict)
else:
    print("Warning: Last model not found! Using current model in memory.")

test_metrics = run_validation(model, test_dataloader, criterion, device, desc="Final Testing")

print(f"\n>>>> FINAL TEST RESULT <<<<")
print(f"Test Loss: {test_metrics['loss']:.4f}")
print(f"Test Accuracy: {test_metrics['acc']:.2f}%")
print(f"Test Precision: {test_metrics['precision']:.4f}")
print(f"Test Recall: {test_metrics['recall']:.4f}")
print(f"Test F1 Score: {test_metrics['f1']:.4f}")
print("-" * 30)
print("Detailed Report:")
print(test_metrics['report_str'])
print("="*50)

trainer_state["log_history"].append({
    "step": global_step,
    "type": "final_test_result",
    "test_loss": test_metrics['loss'],
    "test_acc": test_metrics['acc'],
    "test_precision": test_metrics['precision'],
    "test_recall": test_metrics['recall'],
    "test_f1": test_metrics['f1']
})
with open(log_file_path, 'w', encoding='utf-8') as f:
    json.dump(trainer_state, f, indent=2, ensure_ascii=False)