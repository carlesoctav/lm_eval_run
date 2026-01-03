"""
Script to download gemma2-2b-it, add a thinking template, and upload to Hub.
"""

from transformers import AutoModelForCausalLM, AutoTokenizer
from huggingface_hub import login, HfApi
import os
import tempfile

DEFAULT_SYSTEM = """You are given a problem. Think about the problem and \
provide your reasoning. Place it between <reasoning> and \
</reasoning>. Then, provide the final answer between <answer> and </answer>."""

# Model configuration
SOURCE_MODEL = "google/gemma-3-12b-it"
TARGET_REPO = "carlesoctav/gemma-12b-think-template"


def main():
    # Login to Hugging Face Hub (make sure you have HF_TOKEN set or run huggingface-cli login)
    token = os.environ.get("HF_TOKEN")
    if token:
        login(token=token)
    else:
        print("No HF_TOKEN found in environment. Assuming you're already logged in.")

    print(f"Downloading model: {SOURCE_MODEL}")

    # Download the model and tokenizer
    model = AutoModelForCausalLM.from_pretrained(
        SOURCE_MODEL,
        torch_dtype="auto",
        device_map="auto",
    )
    tokenizer = AutoTokenizer.from_pretrained(SOURCE_MODEL)

    # Define the custom chat template based on Gemma 3's original template
    # We inject our system message as a prefix to the first user message
    custom_chat_template = """{{ bos_token }}
{%- set first_user_prefix = '""" + DEFAULT_SYSTEM + """\n\n' -%}
{%- set loop_messages = messages -%}
{%- for message in loop_messages -%}
    {%- if (message['role'] == 'user') != (loop.index0 % 2 == 0) -%}
        {{ raise_exception("Conversation roles must alternate user/assistant/user/assistant/...") }}
    {%- endif -%}
    {%- if (message['role'] == 'assistant') -%}
        {%- set role = "model" -%}
    {%- else -%}
        {%- set role = message['role'] -%}
    {%- endif -%}
    {{ '<start_of_turn>' + role + '\n' + (first_user_prefix if loop.first else "") }}
    {%- if message['content'] is string -%}
        {{ message['content'] | trim }}
    {%- elif message['content'] is iterable -%}
        {%- for item in message['content'] -%}
            {%- if item['type'] == 'image' -%}
                {{ '<start_of_image>' }}
            {%- elif item['type'] == 'text' -%}
                {{ item['text'] | trim }}
            {%- endif -%}
        {%- endfor -%}
    {%- else -%}
        {{ raise_exception("Invalid content type") }}
    {%- endif -%}
    {{ '<end_of_turn>\n' }}
{%- endfor -%}
{%- if add_generation_prompt -%}
    {{'<start_of_turn>model\n'}}
{%- endif -%}
"""

    # Set the custom chat template
    tokenizer.chat_template = custom_chat_template

    print("Custom thinking template added to tokenizer.")

    # Test the template
    test_messages = [
        {"role": "user", "content": "What is 2 + 2?"},
    ]
    formatted = tokenizer.apply_chat_template(test_messages, tokenize=False, add_generation_prompt=True)
    print("\n--- Template Test ---")
    print(formatted)
    print("--- End Template Test ---\n")

    # Push to Hub - use /mnt/carles for temp storage to avoid disk space issues
    print(f"Uploading to: {TARGET_REPO}")
    
    save_dir = "/mnt/carles/temp_model_upload"
    os.makedirs(save_dir, exist_ok=True)
    
    print(f"Saving model to {save_dir}...")
    model.save_pretrained(save_dir)
    tokenizer.save_pretrained(save_dir)
    
    print(f"Uploading from {save_dir} to Hub...")
    api = HfApi()
    api.create_repo(repo_id=TARGET_REPO, exist_ok=True, private=False)
    api.upload_folder(folder_path=save_dir, repo_id=TARGET_REPO)

    print(f"Successfully uploaded model and tokenizer to {TARGET_REPO}")


if __name__ == "__main__":
    main()
