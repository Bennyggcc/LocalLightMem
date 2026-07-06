import sys
from pathlib import Path

# 优先使用本仓库 LocalLightMem/src，避免环境里「另一个 lightmem 可编辑安装」被先 import，导致 Debug 单步跳进旧工程。
_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT / "src"))

from openai import OpenAI
import json
from tqdm import tqdm
import datetime
import time
import os
from lightmem.memory.lightmem import LightMemory

# ============ API Configuration ============
# JUDGE_MODEL_API_KEY='sk-zqdllkjdzzjopnmqbtzighyheetkjdmmkrcfwymusfkebgxg'
# JUDGE_MODEL_BASE_URL='https://api.siliconflow.cn/v1'
# JUDGE_MODEL='Qwen/Qwen3.5-27B'
# API_KEY='sk-zqdllkjdzzjopnmqbtzighyheetkjdmmkrcfwymusfkebgxg'
# API_BASE_URL='https://api.siliconflow.cn/v1'
# LLM_MODEL='Qwen/Qwen3.5-27B'


JUDGE_MODEL_API_KEY='sk-poe-hpTC9QbCPNqSPUyBnpVJjA09W-TsbXBfD2PtRnY5jMQ'
JUDGE_MODEL_BASE_URL='https://api.poe.com/v1'
JUDGE_MODEL='qwen3.5-flash'
API_KEY='sk-poe-hpTC9QbCPNqSPUyBnpVJjA09W-TsbXBfD2PtRnY5jMQ'
API_BASE_URL='https://api.poe.com/v1'
LLM_MODEL='qwen3.5-flash'


# JUDGE_MODEL_API_KEY='sk-a17aa4914a3f48238146886d86d9f04b'
# JUDGE_MODEL_BASE_URL='https://dashscope.aliyuncs.com/compatible-mode/v1'
# JUDGE_MODEL='qwen3.6-flash'
# API_KEY='sk-a17aa4914a3f48238146886d86d9f04b'
# API_BASE_URL='https://dashscope.aliyuncs.com/compatible-mode/v1'
# LLM_MODEL='qwen-flash'


# ============ Model Paths ============
LLMLINGUA_MODEL_PATH='/home/xiaobin/code/LLM/my_work/LocalLightMem/mode_path/llmlingua-2-bert-base-multilingual-cased-meetingbank'
EMBEDDING_MODEL_PATH='/home/xiaobin/code/LLM/my_work/LocalLightMem/mode_path/all-MiniLM-L6-v2'
NUEXTRACT_MODEL_PATH='numind/NuExtract-2.0-2B'

# ============ Data Configuration ============
DATA_PATH='/home/xiaobin/code/LLM/my_work/LocalLightMem/dataset/longmemeval/longmemeval_s_cleaned.json'
RESULTS_DIR='/home/xiaobin/code/LLM/my_work/LocalLightMem/results'
QDRANT_DATA_DIR='/home/xiaobin/code/LLM/my_work/LocalLightMem/qdrant_data'

def get_anscheck_prompt(task, question, answer, response, abstention=False):
    if not abstention:
        if task in ['single-session-user', 'single-session-assistant', 'multi-session']:
            template = "I will give you a question, a correct answer, and a response from a model. Please answer yes if the response contains the correct answer. Otherwise, answer no. If the response is equivalent to the correct answer or contains all the intermediate steps to get the correct answer, you should also answer yes. If the response only contains a subset of the information required by the answer, answer no. \n\nQuestion: {}\n\nCorrect Answer: {}\n\nModel Response: {}\n\nIs the model response correct? Answer yes or no only."
            prompt = template.format(question, answer, response)
        elif task == 'temporal-reasoning':
            template = "I will give you a question, a correct answer, and a response from a model. Please answer yes if the response contains the correct answer. Otherwise, answer no. If the response is equivalent to the correct answer or contains all the intermediate steps to get the correct answer, you should also answer yes. If the response only contains a subset of the information required by the answer, answer no. In addition, do not penalize off-by-one errors for the number of days. If the question asks for the number of days/weeks/months, etc., and the model makes off-by-one errors (e.g., predicting 19 days when the answer is 18), the model's response is still correct. \n\nQuestion: {}\n\nCorrect Answer: {}\n\nModel Response: {}\n\nIs the model response correct? Answer yes or no only."
            prompt = template.format(question, answer, response)
        elif task == 'knowledge-update':
            template = "I will give you a question, a correct answer, and a response from a model. Please answer yes if the response contains the correct answer. Otherwise, answer no. If the response contains some previous information along with an updated answer, the response should be considered as correct as long as the updated answer is the required answer.\n\nQuestion: {}\n\nCorrect Answer: {}\n\nModel Response: {}\n\nIs the model response correct? Answer yes or no only."
            prompt = template.format(question, answer, response)
        elif task == 'single-session-preference':
            template = "I will give you a question, a rubric for desired personalized response, and a response from a model. Please answer yes if the response satisfies the desired response. Otherwise, answer no. The model does not need to reflect all the points in the rubric. The response is correct as long as it recalls and utilizes the user's personal information correctly.\n\nQuestion: {}\n\nRubric: {}\n\nModel Response: {}\n\nIs the model response correct? Answer yes or no only."
            prompt = template.format(question, answer, response)
        else:
            raise NotImplementedError
    else:
        template = "I will give you an unanswerable question, an explanation, and a response from a model. Please answer yes if the model correctly identifies the question as unanswerable. The model could say that the information is incomplete, or some other information is given but the asked information is not.\n\nQuestion: {}\n\nExplanation: {}\n\nModel Response: {}\n\nDoes the model correctly identify the question as unanswerable? Answer yes or no only."
        prompt = template.format(question, answer, response) 
    return prompt

def true_or_false(response):
    if response is None:
        return False
    normalized = str(response).strip().lower()
    if not normalized:
        return False
    first_line = normalized.splitlines()[0].strip()
    tokens = first_line.replace('.', '').replace('!', '').replace(':', '').replace(';', '').split()
    if not tokens:
        return False
    head = tokens[0]
    if head in ("yes", "y"):
        return True
    if head in ("no", "n"):
        return False
    if "yes" in first_line:
        return True
    if "no" in first_line:
        return False
    return False


class LLMModel:
    def __init__(self, model_name, api_key, base_url):
        self.name = model_name
        self.api_key = api_key
        self.base_url = base_url
        self.max_tokens = 2000
        self.temperature = 0.0
        self.top_p = 0.8
        self.client = OpenAI(api_key=self.api_key, base_url=self.base_url)

    def call(self, messages: list, **kwargs):
        max_retries = kwargs.get("max_retries", 3)
    
        for attempt in range(max_retries):
            try:
                completion = self.client.chat.completions.create(
                    model=self.name,
                    messages=messages,
                    max_tokens=self.max_tokens,
                    temperature=self.temperature,
                    top_p=self.top_p,
                    stream=False
                )
                response = completion.choices[0].message.content
                print(response)
                return response
            except Exception as e:
                print(f"[Retry {attempt + 1}/{max_retries}]  {type(e).__name__}: {e}")
                if attempt == max_retries - 1:
                    raise

def load_lightmem(collection_name):
    config = {
        "nuextract_config": {
            "model_name": NUEXTRACT_MODEL_PATH,
            "max_facts": 12,
            "max_new_tokens": 768,
            "use_examples": True,
            "max_examples": 9,
            "device_map": "auto",
        },
        "messages_use": "user_only",
        "metadata_generate": True,
        "text_summary": True,
        "memory_manager": {
            "model_name": "openai",
            "configs": {
                "model": LLM_MODEL,
                "api_key": API_KEY,
                "max_tokens": 16000,
                "openai_base_url": API_BASE_URL
            }
        },
        "extract_threshold": 0.1,
        "index_strategy": "embedding",
        "text_embedder": {
            "model_name": "huggingface",
            "configs": {
                "model": EMBEDDING_MODEL_PATH,
                "embedding_dims": 384,
                "model_kwargs": {"device": "cuda"},
            },
        },
        "retrieve_strategy": "embedding",
        "embedding_retriever": {
            "model_name": "qdrant",
            "configs": {
                "collection_name": collection_name,
                "embedding_model_dims": 384,
                "path": f'{QDRANT_DATA_DIR}/{collection_name}',
            }
        },
        "logging": {
            "level": "INFO",          # 根日志级别
            "console_enabled": True,  # 终端打印
            "file_enabled": True,     # 开启文件日志
            "log_dir": f"./logs/{collection_name}",      # 日志目录（相对当前工作目录）
            "file_level": "DEBUG",    # 文件里记录更详细
            "file_mode": "a",         # 追加写
        },
        "update": "offline",
    }
    lightmem = LightMemory.from_config(config)
    return lightmem

def _flatten_session(session, timestamp):
    """单条 haystack session -> 带 time_stamp 的 user/assistant 扁平列表（仅合法 user-assistant 对）。"""
    session_messages = []
    session = list(session)
    while session and session[0]["role"] != "user":
        session.pop(0)
    num_turns = len(session) // 2
    for turn_idx in range(num_turns):
        turn_messages = session[turn_idx * 2 : turn_idx * 2 + 2]
        if (
            len(turn_messages) < 2
            or turn_messages[0]["role"] != "user"
            or turn_messages[1]["role"] != "assistant"
        ):
            continue
        for msg in turn_messages:
            msg["time_stamp"] = timestamp
        session_messages.extend(turn_messages)
    return session_messages

llm_judge = LLMModel(JUDGE_MODEL, JUDGE_MODEL_API_KEY, JUDGE_MODEL_BASE_URL)
llm = LLMModel(LLM_MODEL, API_KEY, API_BASE_URL)

data_raw = json.load(open(DATA_PATH, "r"))
data = data_raw[:10]

INIT_RESULT = {
    "add_input_prompt": [],
    "add_output_prompt": [],
    "api_call_nums": 0
}

for item in tqdm(data):
    print(item["question_id"])
    lightmem = load_lightmem(collection_name=item["question_id"])
    sessions = item["haystack_sessions"]
    timestamps = item["haystack_dates"]

    results_list = []

    time_start = time.time()
    for session, timestamp in zip(sessions, timestamps):
        batch = _flatten_session(session, timestamp)
        if not batch:
            continue
        result = lightmem.add_memory(
            messages=batch,
            force_segment=True,
            force_extract=True,
        )
        if result != INIT_RESULT:
            results_list.append(result)

    time_end = time.time()
    construction_time = time_end - time_start

    related_memories = lightmem.retrieve(item["question"], limit=20)  # retrieve related memories from the vector database
    messages = []
    messages.append({"role": "system", "content": "You are a helpful assistant."})
    messages.append({
        "role": "user",
        "content": f"Question time:{item['question_date']} and question:{item['question']}\nPlease answer the question based on the following memories: {str(related_memories)}"
    })
    generated_answer = llm.call(messages)

    if 'abs' in item["question_id"]:
        prompt = get_anscheck_prompt(
            item["question_type"], item["question"], item["answer"], generated_answer, abstention=True
        )
    else:
        prompt = get_anscheck_prompt(
            item["question_type"], item["question"], item["answer"], generated_answer
        )
    messages = [{"role": "user", "content": prompt}]
    response = llm_judge.call(messages)

    correct = 1 if true_or_false(response) else 0

    save_data = {
        "question_id": item["question_id"],
        "results": results_list,
        "construction_time": construction_time,
        "generated_answer": generated_answer,
        "ground_truth": item["answer"],
        "correct": correct,
    }

    filename = f"../results/result_{item['question_id']}.json"
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    with open(filename, "w", encoding="utf-8") as f:
        json.dump(save_data, f, ensure_ascii=False, indent=4)
