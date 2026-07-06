import os, openai

# client = openai.OpenAI(
#     api_key="sk-poe-hpTC9QbCPNqSPUyBnpVJjA09W-TsbXBfD2PtRnY5jMQ", # https://poe.com/api/keys
#     base_url="https://api.poe.com/v1",
# )

client = openai.OpenAI(
    api_key="sk-zqdllkjdzzjopnmqbtzighyheetkjdmmkrcfwymusfkebgxg", # https://poe.com/api/keys
    base_url="https://api.siliconflow.cn/v1",
)

chat = client.chat.completions.create(
    model="Qwen/Qwen3.5-27B",  # or others (Claude-Sonnet-4.6, Gemini-3.1-Pro, GPT-5.4 ...)
    messages=[{"role": "user", "content": "你好"}],
)
print(chat.choices[0].message.content)

