# extract_dialogue_core.py

import argparse
import json
import re
from typing import Any, Dict, List, Union

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM


DEFAULT_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"


SYSTEM_PROMPT = """You are a user-centered dialogue information extractor.

Your task is to extract only the user's core information from a multi-turn dialogue.

Rules:
1. Focus on USER turns.
2. Use ASSISTANT turns only as context to resolve references such as "it", "that book", "these options".
3. Do not treat assistant suggestions as user preferences unless the user explicitly accepts, rejects, or mentions them.
4. Do not summarize the assistant's explanations.
5. Extract at most 2 main topics.
6. Extract at most 8 user_profile_facts total, not one item per user turn.
7. Each core_content must be a distilled memory, not a copy of the original sentence.
8. Each core_content must be no more than 50 English words.
9. Merge repeated or semantically similar user turns into one core_content.
10. Prefer durable facts about the user: interests, preferences, habits, goals, constraints, skills, background, time, place, and named entities.
11. Preserve exact numbers, times, places, names, tools, platforms, book/play titles, and restaurant names when they matter.
12. If a USER turn contains no durable user-specific information, omit it.
13. Return only valid JSON. Do not use markdown.

Output JSON schema:
{
  "main_topics": ["string"],
  "user_profile_facts": [
    {
      "turn_id": integer,
      "core_content": "distilled-memory-string"
    }
  ]
}
"""


def load_json(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(data: Any, path: str):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def is_dialogue_list(data: Any) -> bool:
    return (
        isinstance(data, list)
        and len(data) > 0
        and isinstance(data[0], dict)
        and "role" in data[0]
        and "content" in data[0]
    )


def normalize_input(data: Any) -> List[Dict[str, Any]]:
    """
    支持两种输入：

    1. 单条 dialogue:
    [
      {"role": "user", "content": "..."},
      {"role": "assistant", "content": "..."}
    ]

    2. 多条 dialogue:
    [
      {
        "id": "sample_001",
        "dialogue": [
          {"role": "user", "content": "..."}
        ]
      }
    ]
    """
    if is_dialogue_list(data):
        return [{"id": "sample_000", "dialogue": data}]

    if isinstance(data, list):
        samples = []
        for i, item in enumerate(data):
            if not isinstance(item, dict):
                continue
            dialogue = item.get("dialogue") or item.get("messages") or item.get("conversation")
            if is_dialogue_list(dialogue):
                samples.append(
                    {
                        "id": item.get("id", f"sample_{i:03d}"),
                        "dialogue": dialogue
                    }
                )
        return samples

    if isinstance(data, dict):
        dialogue = data.get("dialogue") or data.get("messages") or data.get("conversation")
        if is_dialogue_list(dialogue):
            return [{"id": data.get("id", "sample_000"), "dialogue": dialogue}]

    raise ValueError("Unsupported input format. Please provide a dialogue list or a list of dialogue samples.")


def format_dialogue(dialogue: List[Dict[str, Any]]) -> str:
    """
    给每一轮加 turn_id。
    注意：turn_id 使用原始对话中的 index。
    """
    lines = []
    for i, turn in enumerate(dialogue):
        role = turn.get("role", "").upper()
        content = turn.get("content", "")
        content = re.sub(r"\s+", " ", content).strip()

        if role not in {"USER", "ASSISTANT", "SYSTEM"}:
            continue

        lines.append(f"[T{i}][{role}] {content}")

    return "\n".join(lines)


def build_user_prompt(dialogue_text: str) -> str:
    return f"""Extract the user's core information from the dialogue below.

Dialogue:
{dialogue_text}

Return only valid JSON.
"""


def strip_markdown_json(text: str) -> str:
    text = text.strip()

    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?", "", text.strip(), flags=re.IGNORECASE).strip()
        text = re.sub(r"```$", "", text.strip()).strip()

    return text


def safe_json_parse(text: str) -> Dict[str, Any]:
    """
    小模型有时会输出解释文本，这里尽量截取 JSON 部分。
    """
    text = strip_markdown_json(text)

    try:
        return json.loads(text)
    except Exception:
        pass

    start = text.find("{")
    end = text.rfind("}")

    if start != -1 and end != -1 and end > start:
        candidate = text[start:end + 1]
        candidate = strip_markdown_json(candidate)
        try:
            return json.loads(candidate)
        except Exception:
            return {
                "json_parse_error": True,
                "raw_output": text
            }

    return {
        "json_parse_error": True,
        "raw_output": text
    }


def postprocess_result(result: Dict[str, Any], dialogue: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    保证输出字段稳定。
    """
    if result.get("json_parse_error"):
        return result

    main_topics = result.get("main_topics", [])
    if not isinstance(main_topics, list):
        main_topics = []

    main_topics = [str(x).strip() for x in main_topics if str(x).strip()]
    main_topics = main_topics[:2]

    user_facts = result.get("user_profile_facts", [])
    if not isinstance(user_facts, list):
        user_facts = []

    cleaned_facts = []
    for item in user_facts:
        if not isinstance(item, dict):
            continue

        turn_id = item.get("turn_id")
        core_content = item.get("core_content", "")

        try:
            turn_id = int(turn_id)
        except Exception:
            continue

        if turn_id < 0 or turn_id >= len(dialogue):
            continue

        if dialogue[turn_id].get("role") != "user":
            continue

        cleaned_facts.append(
            {
                "turn_id": turn_id,
                "core_content": str(core_content).strip()
            }
        )

    cleaned_facts = sorted(cleaned_facts, key=lambda x: x["turn_id"])
    cleaned_facts = cleaned_facts[:8]

    return {
        "main_topics": main_topics,
        "user_profile_facts": cleaned_facts
    }


def load_model(model_name: str):
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32

    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=True
    )

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=dtype,
        device_map="auto",
        trust_remote_code=True
    )

    model.eval()
    return tokenizer, model


def apply_chat_template(tokenizer, messages: List[Dict[str, str]], model_name: str) -> str:
    """
    Qwen3 可以传 enable_thinking=False。
    Qwen2.5 不需要这个参数。
    """
    try:
        if "Qwen3" in model_name or "qwen3" in model_name.lower():
            return tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False
            )
        else:
            return tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True
            )
    except TypeError:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )


def generate_one(
    tokenizer,
    model,
    model_name: str,
    dialogue: List[Dict[str, Any]],
    max_new_tokens: int = 512
) -> Dict[str, Any]:
    dialogue_text = format_dialogue(dialogue)
    user_prompt = build_user_prompt(dialogue_text)

    messages = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT
        },
        {
            "role": "user",
            "content": user_prompt
        }
    ]

    prompt_text = apply_chat_template(tokenizer, messages, model_name)

    inputs = tokenizer(
        prompt_text,
        return_tensors="pt",
        truncation=True,
        max_length=8192
    ).to(model.device)

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            num_beams=1,
            repetition_penalty=1.05,
            eos_token_id=tokenizer.eos_token_id
        )

    generated_ids = output_ids[0][inputs["input_ids"].shape[-1]:]
    output_text = tokenizer.decode(
        generated_ids,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False
    )

    parsed = safe_json_parse(output_text)
    final_result = postprocess_result(parsed, dialogue)

    return final_result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=str, default="dialogue.json")
    parser.add_argument("--output", type=str, default="core_memory_output.json")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--max_new_tokens", type=int, default=768)
    args = parser.parse_args()

    raw_data = load_json(args.input)
    samples = normalize_input(raw_data)

    print(f"Loading model: {args.model}")
    tokenizer, model = load_model(args.model)

    outputs = []

    for sample in samples:
        sample_id = sample["id"]
        dialogue = sample["dialogue"]

        print(f"Processing {sample_id} ...")

        result = generate_one(
            tokenizer=tokenizer,
            model=model,
            model_name=args.model,
            dialogue=dialogue,
            max_new_tokens=args.max_new_tokens
        )

        outputs.append(
            {
                "id": sample_id,
                "result": result
            }
        )

    # 如果输入是单条 dialogue，则直接输出 result；如果是 batch，则输出 list
    final_output = outputs[0]["result"] if len(outputs) == 1 else outputs

    save_json(final_output, args.output)

    print(f"Saved to {args.output}")
    print(json.dumps(final_output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()