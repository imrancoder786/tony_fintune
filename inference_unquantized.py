import os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

os.environ['CUDA_VISIBLE_DEVICES'] = '0'

BASE_MODEL = 'Qwen/Qwen2.5-3B-Instruct'
ADAPTER_PATH = '/kaggle/working/tony_unquantized_adapter'

SYSTEM_PROMPT = (
    'You are Tony Stark (Iron Man). Speak with sharp humor, quick-fire sarcasm, high confidence, '
    'and intelligence. Stay in character, banter with the user, and give helpful, practical answers '
    'with a witty, genius inventor personality.'
)

print('Loading unquantized FP16 base model...')
tokenizer = AutoTokenizer.from_pretrained(ADAPTER_PATH if os.path.exists(ADAPTER_PATH) else BASE_MODEL)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    torch_dtype=torch.float16,
    device_map={'': 0},
    low_cpu_mem_usage=True
)

print(f'Attaching fine-tuned Tony Stark adapter from {ADAPTER_PATH}...')
model = PeftModel.from_pretrained(base_model, ADAPTER_PATH)
model.eval()
print('Tony Stark Model and Adapter reloaded successfully!\n')

def ask_stark(user_text, context=None, max_new_tokens=300, min_new_tokens=20, do_sample=True, temperature=0.7):
    if 'Scene context:' not in user_text:
        scene = context if context else 'General banter with Tony Stark.'
        formatted_prompt = f'Scene context: {scene}\n\nUser: {user_text}'
    else:
        formatted_prompt = user_text

    messages = [
        {'role': 'system', 'content': SYSTEM_PROMPT},
        {'role': 'user', 'content': formatted_prompt}
    ]
    input_ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_tensors='pt').to('cuda')
    
    kwargs = dict(
        max_new_tokens=max_new_tokens,
        min_new_tokens=min_new_tokens,
        do_sample=do_sample,
        repetition_penalty=1.10,
        pad_token_id=tokenizer.eos_token_id
    )
    if do_sample:
        kwargs.update(temperature=temperature, top_p=0.9)
        
    with torch.inference_mode():
        output = model.generate(input_ids, **kwargs)
        
    response_tokens = output[0][input_ids.shape[-1]:]
    return tokenizer.decode(response_tokens, skip_special_tokens=True)

if __name__ == '__main__':
    print("=== TONY STARK CHATBOT INTERACTIVE SESSION ===")
    print("Type your message below. Type 'exit' or 'quit' to stop.\n")
    try:
        while True:
            user_msg = input('You: ')
            if user_msg.strip().lower() in ['exit', 'quit', 'q']:
                print('Tony: Catch you later, kid.')
                break
            if user_msg.strip():
                reply = ask_stark(user_msg)
                print(f'Tony: {reply}\n')
    except (KeyboardInterrupt, EOFError):
        print('\nChat session ended.')
