from transformers import AutoProcessor, AutoTokenizer

model_id = "llava-hf/llava-onevision-qwen2-0.5b-ov-hf"

processor = AutoProcessor.from_pretrained(model_id)
tokenizer = AutoTokenizer.from_pretrained(model_id)

conversation = [
    {
        "role": "system",
        "content": "You are an AI assistant that describes images in detail."
    },
    {
        "role": "user",
        "content": "<image>\nDescribe this image in detail."
    }
]

prompt = processor.apply_chat_template(
    conversation,
    add_generation_prompt=True
)

inputs = tokenizer(prompt, return_tensors="pt")

input_ids = inputs["input_ids"][0].tolist()

# 저장
with open("prompt_caption_ids.txt", "w") as f:
    f.write(" ".join(map(str, input_ids)))

print("Saved prompt_caption_ids.txt")
print("Length:", len(input_ids))
