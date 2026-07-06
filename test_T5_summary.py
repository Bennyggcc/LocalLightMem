
'''

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained(
    "google-t5/t5-base"
    )
model = AutoModelForSeq2SeqLM.from_pretrained(
    "google-t5/t5-base",
    dtype=torch.float16,
    device_map={"": 0},
)

input_ids = tokenizer(
    "translate English to Chinese: The weather is nice today.",
    return_tensors="pt",
).to("cuda:0")

output = model.generate(**input_ids, cache_implementation="static")
print(tokenizer.decode(output[0], skip_special_tokens=True))

'''



import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

model_name = "google/flan-t5-base"
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSeq2SeqLM.from_pretrained(model_name).to(device)
model.eval()

sentence = """
I'm looking for some new fiction audiobook recommendations. I've been enjoying audiobooks a lot lately, especially during my daily commute.
"""

text = sentence.strip()
# 明确「一句 + 字数上限 + 禁止整段照抄」，配合 length_penalty 鼓励更短解码
prompt = (
    "In one short sentence (at most 35 words), state only the core request or main idea. "
    "Do not repeat or quote the entire passage.\n\n"
    + text
)

inputs = tokenizer(
    prompt, return_tensors="pt", truncation=True, max_length=512
).to(device)

with torch.inference_mode():
    outputs = model.generate(
        **inputs,
        max_new_tokens=64,
        num_beams=5,
        length_penalty=0.65,
        early_stopping=True,
        no_repeat_ngram_size=4,
    )

print(tokenizer.decode(outputs[0], skip_special_tokens=True))