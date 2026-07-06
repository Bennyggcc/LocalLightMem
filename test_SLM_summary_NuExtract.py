"""
Use NuExtract to extract compact fixed-schema user facts.
"""

import argparse
import json
import re
from typing import Any

import torch
from transformers import AutoModelForVision2Seq, AutoTokenizer


MODEL_NAME = "numind/NuExtract-2.0-2B"

FACT_TEMPLATE = {
    "facts": [
        {
            "subject": "string",
            "relation": "string",
            "object": "string-or-null",
            "time": "verbatim-string-or-null",
            "location": "verbatim-string-or-null",
        }
    ]
}


# Short type anchors for user-profile extraction. Each example teaches an
# information category, not a target dialogue sentence.
COMPACT_EXAMPLES = [
    {
        "input": "Text: My old last name was Johnson, but now it's Winters.",
        "output": json.dumps(
            {"facts": [
                {"subject": "user", "relation": "old last name", "object": "Johnson", "time": None, "location": None},
                {"subject": "user", "relation": "current last name", "object": "Winters", "time": "now", "location": None},
            ]},
            ensure_ascii=False,
        ),
    },
    {
        "input": "Text: I moved to Austin last June and work from home on Fridays.",
        "output": json.dumps(
            {"facts": [
                {"subject": "user", "relation": "moved to", "object": "Austin", "time": "last June", "location": "Austin"},
                {"subject": "user", "relation": "works from home", "object": None, "time": "Fridays", "location": "home"},
            ]},
            ensure_ascii=False,
        ),
    },
    {
        "input": "Text: My commute takes about 40 minutes each way, so I usually listen to podcasts on the train.",
        "output": json.dumps(
            {"facts": [
                {"subject": "user", "relation": "commute takes", "object": "about 40 minutes each way", "time": None, "location": "commute"},
                {"subject": "user", "relation": "usually listens to", "object": "podcasts", "time": "commute", "location": "train"},
            ]},
            ensure_ascii=False,
        ),
    },
    {
        "input": "Text: I am reading Project Hail Mary and finished The Midnight Library yesterday.",
        "output": json.dumps(
            {"facts": [
                {"subject": "user", "relation": "is reading", "object": "Project Hail Mary", "time": None, "location": None},
                {"subject": "user", "relation": "finished", "object": "The Midnight Library", "time": "yesterday", "location": None},
            ]},
            ensure_ascii=False,
        ),
    },
    {
        "input": "Text: I keep replaying Blinding Lights by The Weeknd and Tameca Jones' album.",
        "output": json.dumps(
            {"facts": [
                {"subject": "user", "relation": "keeps replaying", "object": "Blinding Lights by The Weeknd", "time": None, "location": None},
                {"subject": "user", "relation": "keeps replaying", "object": "Tameca Jones' album", "time": None, "location": None},
            ]},
            ensure_ascii=False,
        ),
    },
    {
        "input": "Text: I created a Spotify playlist called Summer Vibes and have 20 playlists on Spotify already.",
        "output": json.dumps(
            {"facts": [
                {"subject": "user", "relation": "created", "object": "playlist called Summer Vibes", "time": None, "location": "Spotify"},
                {"subject": "user", "relation": "has", "object": "20 playlists", "time": "already", "location": "Spotify"},
            ]},
            ensure_ascii=False,
        ),
    },
    {
        "input": "Text: I attended a production of The Glass Menagerie at the Lyric Theatre last night.",
        "output": json.dumps(
            {"facts": [
                {"subject": "user", "relation": "attended", "object": "a production of The Glass Menagerie", "time": "last night", "location": "Lyric Theatre"},
            ]},
            ensure_ascii=False,
        ),
    },
    {
        "input": "Text: I need to update my address with Blue Cross before March 15.",
        "output": json.dumps(
            {"facts": [
                {"subject": "user", "relation": "needs to update", "object": "address with Blue Cross", "time": "before March 15", "location": None},
            ]},
            ensure_ascii=False,
        ),
    },
    {
        "input": "Text: Emily is my daughter, and I want her to audition for a school play.",
        "output": json.dumps(
            {"facts": [
                {"subject": "Emily", "relation": "is daughter of", "object": "user", "time": None, "location": None},
                {"subject": "user", "relation": "wants", "object": "Emily to audition for a school play", "time": None, "location": "school"},
            ]},
            ensure_ascii=False,
        ),
    },
]



def load_json(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(data: Any, path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def normalize_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def is_dialogue_list(data: Any) -> bool:
    return (
        isinstance(data, list)
        and bool(data)
        and isinstance(data[0], dict)
        and "role" in data[0]
        and "content" in data[0]
    )


def collect_user_text_from_dialogue(dialogue: list[dict[str, Any]]) -> str:
    lines = []
    for turn_id, turn in enumerate(dialogue):
        if turn.get("role") != "user":
            continue
        content = turn.get("content")
        if isinstance(content, str) and content.strip():
            lines.append(f"[T{turn_id}] {normalize_whitespace(content)}")
    return "\n".join(lines)


def load_input_text(dialogue_path: str | None, text: str | None) -> str:
    if text:
        return normalize_whitespace(text)

    if not dialogue_path:
        raise ValueError("Please provide either --text or --dialogue.")

    data = load_json(dialogue_path)

    if is_dialogue_list(data):
        return collect_user_text_from_dialogue(data)

    if isinstance(data, dict):
        dialogue = data.get("dialogue") or data.get("messages") or data.get("conversation")
        if is_dialogue_list(dialogue):
            return collect_user_text_from_dialogue(dialogue)
        if isinstance(data.get("text"), str):
            return normalize_whitespace(data["text"])

    if isinstance(data, list):
        samples = []
        for item in data:
            if not isinstance(item, dict):
                continue
            dialogue = item.get("dialogue") or item.get("messages") or item.get("conversation")
            if is_dialogue_list(dialogue):
                sample_id = item.get("id", f"sample_{len(samples):03d}")
                sample_text = collect_user_text_from_dialogue(dialogue)
                if sample_text:
                    samples.append(f"[{sample_id}]\n{sample_text}")
        if samples:
            return "\n\n".join(samples)

    raise ValueError("Unsupported input format. Use --text or a dialogue JSON file.")


def build_prompt_text(text: str, max_facts: int) -> str:
    return (
        "Task: Extract the user's core memory facts from the text.\n"
        "Rules: return only explicit USER facts; normalize I/me/my to subject \"user\"; "
        "use exactly subject, relation, object, time, location; use null when unknown; "
        "keep relation short and verb-like. Extract events plus durable non-events: "
        "identity changes, preferences, interests, needs, plans, owned/created items, "
        "attended works, relationships, constraints, habits, and quantities. Preserve exact "
        "numbers, money, counts, totals, durations, frequencies, old/new values, people, "
        "titles, books, plays, songs, playlists, apps, providers, organizations, genres, "
        "locations, dates, and amounts. If a user-specific number is stated, extract it as "
        "a separate fact. For changes, keep both old and new values. For owned/created named "
        "items, keep item name and platform. Omit assistant recommendations unless the user "
        "explicitly accepts or mentions them as their own situation. Treat commute/trip durations "
        "as core facts, including relative clauses or side comments like \"takes ... each way\"; "
        "preserve the exact duration wording and do not round, recalculate, or replace it. "
        f"Extract at most {max_facts} facts; merge duplicates without dropping names, titles, values, or quantities.\n\n"
        f"Text:\n{text}"
    )


def safe_json_parse(text: str) -> dict[str, Any]:
    text = text.strip()
    try:
        return json.loads(text)
    except Exception:
        pass

    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        try:
            return json.loads(text[start:end + 1])
        except Exception:
            pass

    return {"json_parse_error": True, "raw_output": text}


def clean_string_or_none(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        value = normalize_whitespace(value)
        if not value or value.lower() in {"null", "none", "unknown", "n/a"}:
            return None
        return value
    return normalize_whitespace(str(value))


def normalize_fact(item: Any) -> dict[str, str | None] | None:
    if not isinstance(item, dict):
        return None

    subject = clean_string_or_none(item.get("subject"))
    relation = clean_string_or_none(item.get("relation"))
    obj = clean_string_or_none(item.get("object"))

    if not subject or not relation:
        return None

    return {
        "subject": subject,
        "relation": relation,
        "object": obj,
        "time": clean_string_or_none(item.get("time")),
        "location": clean_string_or_none(item.get("location")),
    }


def normalize_result(result: dict[str, Any], max_facts: int) -> dict[str, Any]:
    if result.get("json_parse_error"):
        return result

    facts = result.get("facts", [])
    if isinstance(facts, dict):
        facts = [facts]
    if not isinstance(facts, list):
        facts = []

    normalized_facts = []
    seen = set()

    for item in facts:
        fact = normalize_fact(item)
        if not fact:
            continue

        signature = tuple(fact[field] for field in FACT_TEMPLATE["facts"][0])
        if signature in seen:
            continue

        seen.add(signature)
        normalized_facts.append(fact)
        if len(normalized_facts) >= max_facts:
            break

    return {"facts": normalized_facts}


def fact_to_core_sentence(fact: dict[str, str | None]) -> str:
    sentence = f"{fact['subject']} {fact['relation']}"
    if fact.get("object"):
        sentence += f" {fact['object']}"

    context = []
    if fact.get("time"):
        context.append(f"time: {fact['time']}")
    if fact.get("location"):
        context.append(f"location: {fact['location']}")
    if context:
        sentence += f" ({'; '.join(context)})"

    return sentence


def simplify_result(result: dict[str, Any], max_facts: int) -> dict[str, list[str]]:
    if result.get("json_parse_error"):
        return {"core_facts": [result.get("raw_output", "")[:500]]}

    core_facts = [
        fact_to_core_sentence(fact)
        for fact in result.get("facts", [])[:max_facts]
        if isinstance(fact, dict)
    ]
    return {"core_facts": core_facts}


def load_model(model_name: str = MODEL_NAME):
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32

    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=True,
        padding_side="left",
        use_fast=True,
    )

    model = AutoModelForVision2Seq.from_pretrained(
        model_name,
        trust_remote_code=True,
        dtype=dtype,
        device_map="auto",
        attn_implementation="sdpa",
    )

    model.eval()
    return tokenizer, model


def extract_with_nuextract(
    tokenizer,
    model,
    document: str,
    max_facts: int,
    max_new_tokens: int,
    use_examples: bool,
    max_examples: int,
) -> dict[str, Any]:

    template_str = json.dumps(FACT_TEMPLATE, ensure_ascii=False, indent=2)
    messages = [{"role": "user", "content": document}]
    chat_kwargs = {
        "template": template_str,
        "tokenize": False,
        "add_generation_prompt": True,
    }
    if use_examples:
        chat_kwargs["examples"] = COMPACT_EXAMPLES[:max_examples]

    prompt = tokenizer.apply_chat_template(
        messages,
        **chat_kwargs,
    )

    inputs = tokenizer([prompt], padding=True, return_tensors="pt")
    inputs = {
        key: value.to(model.device) if hasattr(value, "to") else value
        for key, value in inputs.items()
    }

    with torch.no_grad():
        generated_ids = model.generate(
            **inputs,
            do_sample=False,
            num_beams=1,
            max_new_tokens=max_new_tokens,
        )

    generated_ids_trimmed = [
        out_ids[len(in_ids):]
        for in_ids, out_ids in zip(inputs["input_ids"], generated_ids)
    ]
    output_text = tokenizer.batch_decode(
        generated_ids_trimmed,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )[0]

    return normalize_result(safe_json_parse(output_text), max_facts)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dialogue", type=str, default="dialogue.json")
    parser.add_argument("--text", type=str, default=None)
    parser.add_argument("--output", type=str, default="nuextract_result.json")
    parser.add_argument("--simple_output", type=str, default="nuextract_simple_result.json")
    parser.add_argument("--max_new_tokens", type=int, default=768)
    parser.add_argument("--max_facts", type=int, default=12)
    parser.add_argument("--max_examples", type=int, default=9)
    parser.add_argument("--no_examples", action="store_true")
    args = parser.parse_args()

    text = load_input_text(args.dialogue, args.text)
    document = build_prompt_text(text, args.max_facts)

    print("Loading NuExtract 2.0 2B...")
    tokenizer, model = load_model(MODEL_NAME)

    print("Running compact fact extraction...")
    result = extract_with_nuextract(
        tokenizer=tokenizer,
        model=model,
        document=document,
        max_facts=args.max_facts,
        max_new_tokens=args.max_new_tokens,
        use_examples=not args.no_examples,
        max_examples=args.max_examples,
    )
    simple_result = simplify_result(result, args.max_facts)

    save_json(result, args.output)
    save_json(simple_result, args.simple_output)

    print("\n===== Facts =====")
    print(json.dumps(result, ensure_ascii=False, indent=2))

    print("\n===== Simple Result =====")
    print(json.dumps(simple_result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
