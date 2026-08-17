import os
import re
import json
import random
from pathlib import Path

# Prevent tokenizer parallelism warnings and pin single GPU execution
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
os.environ['CUDA_VISIBLE_DEVICES'] = '0'

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from datasets import Dataset
from transformers import (
    AutoModelForCausalLM, AutoTokenizer,
    DataCollatorForSeq2Seq, Trainer, TrainingArguments, set_seed
)
from peft import LoraConfig, get_peft_model

# -----------------------------------------------------------------------------
# 1. Configuration & Regularized Hyperparameters
# -----------------------------------------------------------------------------
BASE_MODEL = 'Qwen/Qwen2.5-3B-Instruct'
OUTPUT_DIR = '/kaggle/working/tony_unquantized_adapter'
LOG_HISTORY_PATH = '/kaggle/working/log_history.json'
PLOT_PATH = '/kaggle/working/loss_curve.png'

USE_REFERENCE_MCU_DATA = True
REFERENCE_DATASET = 'chemboluvaibhav/tonystark-context-full-data'
DATA_PATH = None

SEED = 42
MAX_LENGTH = 512
# Validation loss peaks optimal quality at ~100-120 steps. 
MAX_STEPS = 120
LEARNING_RATE = 1e-4  # Smooth 1e-4 learning rate for FP16
LORA_RANK = 32
LORA_ALPHA = 64
LORA_DROPOUT = 0.10   # Increased dropout to 0.10 for better regularization

set_seed(SEED)
random.seed(SEED)
np.random.seed(SEED)

print('PyTorch Version:', torch.__version__)
print('CUDA Available:', torch.cuda.is_available())
if torch.cuda.is_available():
    print('GPU Device Name:', torch.cuda.get_device_name(0))
    print('Initial VRAM Allocated:', round(torch.cuda.memory_allocated(0)/1024**3, 2), 'GB')

# -----------------------------------------------------------------------------
# 2. Pure Tony Stark System Prompt & MCU Dataset Loader
# -----------------------------------------------------------------------------
SYSTEM_PROMPT = (
    'You are Tony Stark (Iron Man). Speak with sharp humor, quick-fire sarcasm, high confidence, '
    'and intelligence. Stay in character, banter with the user, and react naturally to scene context.'
)

if USE_REFERENCE_MCU_DATA:
    import kagglehub
    print(f"Downloading reference MCU dataset '{REFERENCE_DATASET}' from Kaggle...")
    reference_dir = Path(kagglehub.dataset_download(REFERENCE_DATASET))
    tabular_files = sorted(list(reference_dir.rglob('*.csv')) + list(reference_dir.rglob('*.jsonl')) + list(reference_dir.rglob('*.json')))
    text_files = sorted(reference_dir.rglob('*.txt'))
    assert tabular_files or text_files, f'No data files found in {reference_dir}'
    
    if text_files:
        print(f'Found {len(text_files)} transcript files:', [p.name for p in text_files])
        examples = []
        pair_pattern = re.compile(r'<User>:\s*(.*?)\s*<Tony Stark>:\s*(.*?)(?=\s*<(?:User|Context)>:|\Z)', re.DOTALL | re.IGNORECASE)
        for file_path in text_files:
            text = file_path.read_text(encoding='utf-8', errors='replace')
            context_matches = list(re.finditer(r'<Context>:\s*([^\n\r]+)', text, re.IGNORECASE))
            if not context_matches:
                context_matches = [None]
            for index, context_match in enumerate(context_matches):
                start = context_match.end() if context_match else 0
                end = context_matches[index + 1].start() if index + 1 < len(context_matches) else len(text)
                scene = text[start:end]
                context = context_match.group(1).strip() if context_match else f'Scene from {file_path.stem}'
                for user_text, tony_text in pair_pattern.findall(scene):
                    user_text, tony_text = user_text.strip(), tony_text.strip()
                    if user_text and tony_text:
                        examples.append({
                            'prompt': f'Scene context: {context}\n\nUser: {user_text}',
                            'response': tony_text
                        })
        df = pd.DataFrame(examples)
        print(f"Parsed {len(df)} prompt/response training pairs from MCU transcripts.")
    else:
        source_file = tabular_files[0]
        df = pd.read_csv(source_file) if source_file.suffix == '.csv' else pd.read_json(source_file, lines=source_file.suffix == '.jsonl')
elif DATA_PATH and DATA_PATH.endswith('.csv'):
    df = pd.read_csv(DATA_PATH)
elif DATA_PATH and DATA_PATH.endswith(('.jsonl', '.json')):
    df = pd.read_json(DATA_PATH, lines=DATA_PATH.endswith('.jsonl'))
else:
    raise ValueError('Please enable USE_REFERENCE_MCU_DATA=True or set DATA_PATH')

df = df[['prompt', 'response']].dropna().astype(str)
df = df[(df.prompt.str.strip() != '') & (df.response.str.strip() != '')].drop_duplicates().reset_index(drop=True)
df = df.sample(frac=1, random_state=SEED).reset_index(drop=True)

cut = max(1, int(0.1 * len(df)))
valid_df, train_df = df.iloc[:cut], df.iloc[cut:]
if len(train_df) == 0: train_df, valid_df = df, df.iloc[:1]

print(f"Total MCU pairs: {len(df)} | Train split: {len(train_df)} | Validation split: {len(valid_df)}")

# -----------------------------------------------------------------------------
# 3. Tokenizer & Response-Only Label Masking (-100)
# -----------------------------------------------------------------------------
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=False)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = 'right'

def tokenize_example(row):
    prefix_messages = [
        {'role': 'system', 'content': SYSTEM_PROMPT},
        {'role': 'user', 'content': row['prompt']},
    ]
    prefix = tokenizer.apply_chat_template(prefix_messages, tokenize=False, add_generation_prompt=True)
    full_text = prefix + row['response'] + tokenizer.eos_token
    
    encoded = tokenizer(full_text, truncation=True, max_length=MAX_LENGTH, add_special_tokens=False)
    prefix_ids = tokenizer(prefix, truncation=True, max_length=MAX_LENGTH, add_special_tokens=False)['input_ids']
    
    labels = encoded['input_ids'].copy()
    mask_len = min(len(prefix_ids), len(labels))
    labels[:mask_len] = [-100] * mask_len
    encoded['labels'] = labels
    return encoded

train_ds = Dataset.from_pandas(train_df, preserve_index=False).map(tokenize_example, remove_columns=['prompt', 'response'])
valid_ds = Dataset.from_pandas(valid_df, preserve_index=False).map(tokenize_example, remove_columns=['prompt', 'response'])
collator = DataCollatorForSeq2Seq(tokenizer, padding=True, label_pad_token_id=-100, pad_to_multiple_of=8, return_tensors='pt')

# -----------------------------------------------------------------------------
# 4. Load UNQUANTIZED Base Model in FP16 + Attach LoRA
# -----------------------------------------------------------------------------
print("Loading unquantized FP16 base model (Qwen2.5-3B-Instruct)...")
compute_dtype = torch.float16

model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    torch_dtype=compute_dtype,
    device_map={'': 0},
    low_cpu_mem_usage=True
)

model.config.use_cache = False
if hasattr(model, 'gradient_checkpointing_enable'):
    model.gradient_checkpointing_enable()

peft_config = LoraConfig(
    r=LORA_RANK,
    lora_alpha=LORA_ALPHA,
    lora_dropout=LORA_DROPOUT,
    bias='none',
    task_type='CAUSAL_LM',
    target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj']
)

model = get_peft_model(model, peft_config)
model.print_trainable_parameters()

if torch.cuda.is_available():
    print('VRAM after model load:', round(torch.cuda.memory_allocated(0)/1024**3, 2), 'GB')

# -----------------------------------------------------------------------------
# 5. Training Setup & Execution
# -----------------------------------------------------------------------------
training_args = TrainingArguments(
    output_dir='/kaggle/working/unquantized_checkpoints',
    max_steps=MAX_STEPS,
    per_device_train_batch_size=1,
    per_device_eval_batch_size=1,
    gradient_accumulation_steps=16,
    learning_rate=LEARNING_RATE,
    weight_decay=0.01,
    lr_scheduler_type='cosine',
    warmup_ratio=0.05,
    optim='adamw_torch',
    fp16=True,
    bf16=False,
    gradient_checkpointing=True,
    logging_steps=10,
    eval_strategy='steps',
    eval_steps=15,
    save_strategy='steps',
    save_steps=15,
    save_total_limit=2,
    load_best_model_at_end=True,
    metric_for_best_model='eval_loss',
    greater_is_better=False,
    report_to='none',
    seed=SEED
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_ds,
    eval_dataset=valid_ds,
    data_collator=collator,
    processing_class=tokenizer
)

print("Starting training on Tony Stark MCU Roleplay dataset...")
trainer.train()

metrics = trainer.evaluate()
print("Final Evaluation Metrics:", metrics)

# Save fine-tuned adapter and tokenizer safely
trainer.save_model(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)
Path(LOG_HISTORY_PATH).write_text(json.dumps(trainer.state.log_history, indent=2))
print(f"Tony Stark adapter saved successfully to: {OUTPUT_DIR}")

# -----------------------------------------------------------------------------
# 6. Visualize Train and Validation Loss
# -----------------------------------------------------------------------------
history = pd.DataFrame(json.loads(Path(LOG_HISTORY_PATH).read_text()))
plt.figure(figsize=(9, 4))
train_log = history.dropna(subset=['loss'])
eval_log = history.dropna(subset=['eval_loss'])

plt.plot(train_log['step'], train_log['loss'], marker='o', label='Train Loss', color='#2b5c8f')
plt.plot(eval_log['step'], eval_log['eval_loss'], marker='s', label='Validation Loss', color='#e05d44')
plt.xlabel('Training Step')
plt.ylabel('Cross-Entropy Loss')
plt.title('Tony Stark Unquantized FP16 Fine-Tuning Loss')
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig(PLOT_PATH, dpi=160)
plt.show()
print(f"Loss plot saved to: {PLOT_PATH}")

# -----------------------------------------------------------------------------
# 7. Quick Roleplay Test Inference
# -----------------------------------------------------------------------------
print("\n--- Running Test Roleplay Inference with Saved Adapter ---")
model.eval()

def generate_response(prompt_text, do_sample=True, temperature=0.7):
    # Auto-wrap input with default scene context if user asks a general question
    if 'Scene context:' not in prompt_text:
        formatted_prompt = f"Scene context: General banter with Tony Stark.\n\nUser: {prompt_text}"
    else:
        formatted_prompt = prompt_text

    messages = [
        {'role': 'system', 'content': SYSTEM_PROMPT},
        {'role': 'user', 'content': formatted_prompt}
    ]
    input_ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_tensors='pt').to('cuda')
    kwargs = dict(
        max_new_tokens=150,
        do_sample=do_sample,
        repetition_penalty=1.08,
        pad_token_id=tokenizer.eos_token_id
    )
    if do_sample:
        kwargs.update(temperature=temperature, top_p=0.9)
    with torch.inference_mode():
        output = model.generate(input_ids, **kwargs)
    return tokenizer.decode(output[0][input_ids.shape[-1]:], skip_special_tokens=True)

test_prompts = [
    'Scene context: Tony is in the lab working on a new Mark armor suit.\n\nUser: Stark, we need to upgrade the power source before the test.',
    'Do you ever stop talking, Tony?'
]

for prompt in test_prompts:
    print('PROMPT:', prompt)
    print('TONY  :', generate_response(prompt, do_sample=True))
    print('-' * 80)
