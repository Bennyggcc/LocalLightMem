"""NuExtract integration aligned with ``test_SLM_summary_NuExtract.py``.

显式提供与测试脚本同构的 ``load_nuextract_model``（对应 ``load_model``），
便于断点调试时看到权重加载；``LightMemory`` 在构造时会调用并打 INFO 日志。
"""

import json
import logging
import re
from typing import Any, Dict, List, Optional, Tuple

import torch
from transformers import AutoModelForVision2Seq, AutoTokenizer

from lightmem.configs.base import NuExtractConfig

_LOGGER = logging.getLogger(__name__)


def load_nuextract_model(
    model_name: str,
    device_map: str = "auto",
    *,
    log: Optional[logging.Logger] = None,
) -> Tuple[Any, Any]:
    """与 ``test_SLM_summary_NuExtract.load_model`` 一致：加载 tokenizer + Vision2Seq 模型。"""
    lg = log or _LOGGER
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    lg.info(
        "NuExtract: loading tokenizer + model (same as test_SLM_summary_NuExtract.load_model) "
        "name=%r device_map=%r torch_dtype=%s cuda_available=%s",
        model_name,
        device_map,
        dtype,
        torch.cuda.is_available(),
    )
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
        device_map=device_map,
        attn_implementation="sdpa",
    )
    model.eval()
    dev = _inference_device(model)
    lg.info(
        "NuExtract: load finished class=%s inference_device=%s",
        type(model).__name__,
        dev,
    )
    return tokenizer, model


def _inference_device(model: Any) -> torch.device:
    """``device_map=''auto`` 时优先用首层参数设备，与 generate 输入对齐。"""
    try:
        return model.device
    except Exception:
        pass
    try:
        return next(model.parameters()).device
    except Exception:
        return torch.device("cpu")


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


def normalize_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def clean_string_or_none(value: Any) -> Optional[str]:
    if value is None:
        return None
    if isinstance(value, str):
        value = normalize_whitespace(value)
        if not value or value.lower() in {"null", "none", "unknown", "n/a"}:
            return None
        return value
    return normalize_whitespace(str(value))


def safe_json_parse(text: str) -> Dict[str, Any]:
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


def normalize_fact(item: Any, default_source_id: int = 0) -> Optional[Dict[str, Any]]:
    if not isinstance(item, dict):
        return None

    sid = default_source_id
    if item.get("source_id") is not None:
        try:
            sid = int(item["source_id"])
        except (TypeError, ValueError):
            sid = default_source_id

    subject = clean_string_or_none(item.get("subject"))
    relation = clean_string_or_none(item.get("relation"))
    obj = clean_string_or_none(item.get("object"))

    if not subject or not relation:
        return None

    return {
        "source_id": sid,
        "subject": subject,
        "relation": relation,
        "object": obj,
        "time": clean_string_or_none(item.get("time")),
        "location": clean_string_or_none(item.get("location")),
    }


def fact_to_core_sentence(fact: Dict[str, Any]) -> str:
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


def normalize_parsed_facts(result: Dict[str, Any], max_facts: int) -> List[Dict[str, Any]]:
    if result.get("json_parse_error"):
        return []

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

        signature = tuple(fact[k] for k in ("subject", "relation", "object", "time", "location"))
        if signature in seen:
            continue
        seen.add(signature)

        fact["fact"] = fact_to_core_sentence(fact)
        normalized_facts.append(fact)
        if len(normalized_facts) >= max_facts:
            break

    return normalized_facts


def build_cleaned_result_bundle(parsed: Dict[str, Any], max_facts: int) -> Dict[str, Any]:
    """
    Match ``test_SLM_summary_NuExtract.simplify_result`` + ``normalize_result``:

    - ``core_facts``: strings like ``user looking for new fiction audiobook recommendations``
    - ``facts``: structured dicts (with ``source_id``, ``fact``, subject/relation/…) for downstream memory.
    """
    if parsed.get("json_parse_error"):
        raw = (parsed.get("raw_output") or "")[:500]
        return {"core_facts": [raw] if raw else [], "facts": []}

    facts_list = normalize_parsed_facts(parsed, max_facts)
    core_facts = [f.get("fact", "") for f in facts_list if f.get("fact")]
    return {"core_facts": core_facts, "facts": facts_list}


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


def dialogue_to_plain_text(messages: List[Dict[str, Any]], messages_use: str) -> str:
    role_filter = {
        "user_only": {"user"},
        "assistant_only": {"assistant"},
        "hybrid": {"user", "assistant"},
    }
    allowed_roles = role_filter.get(messages_use, {"user"})

    lines = []
    for turn_id, turn in enumerate(messages):
        if turn.get("role") not in allowed_roles:
            continue
        content = turn.get("content")
        if not isinstance(content, str) or not content.strip():
            continue
        lines.append(f"[T{turn_id}] {normalize_whitespace(content)}")
    return "\n".join(lines)


class NuExtractSessionExtractor:
    def __init__(
        self,
        model_name: str = "numind/NuExtract-2.0-2B",
        max_facts: int = 12,
        max_new_tokens: int = 768,
        use_examples: bool = True,
        max_examples: int = 9,
        device_map: str = "auto",
        log: Optional[logging.Logger] = None,
    ):
        self.model_name = model_name
        self.max_facts = max_facts
        self.max_new_tokens = max_new_tokens
        self.use_examples = use_examples
        self.max_examples = max_examples
        self._log = log or _LOGGER
        self.tokenizer, self.model = load_nuextract_model(
            model_name,
            device_map,
            log=self._log,
        )

    @classmethod
    def from_config(
        cls,
        config: Any,
        *,
        log: Optional[logging.Logger] = None,
    ) -> "NuExtractSessionExtractor":
        if config is None:
            cfg = NuExtractConfig()
        elif isinstance(config, NuExtractConfig):
            cfg = config
        elif isinstance(config, dict):
            cfg = NuExtractConfig.model_validate(config)
        else:
            cfg = NuExtractConfig()
        return cls(
            model_name=cfg.model_name,
            max_facts=cfg.max_facts,
            max_new_tokens=cfg.max_new_tokens,
            use_examples=cfg.use_examples,
            max_examples=cfg.max_examples,
            device_map=cfg.device_map,
            log=log,
        )

    def extract(self, messages: List[Dict[str, Any]]) -> Dict[str, Any]:
        """只把 user 的 content 拼进 NuExtract 文档，不混入 assistant。

        返回的 ``output_prompt`` 为 ``{"core_facts": ["user ...", ...]}`` 的 JSON 字符串（与
        ``test_SLM_summary_NuExtract`` 的 simple 结果一致），模型原始解码仅用于解析，不原样暴露。
        """
        plain = dialogue_to_plain_text(messages, messages_use="user_only")
        if not plain:
            return {
                "input_prompt": "",
                "output_prompt": json.dumps({"core_facts": []}, ensure_ascii=False, indent=2),
                "cleaned_result": {"core_facts": [], "facts": []},
            }

        document = build_prompt_text(plain, self.max_facts)
        template_str = json.dumps(FACT_TEMPLATE, ensure_ascii=False, indent=2)
        chat_kwargs: Dict[str, Any] = {
            "template": template_str,
            "tokenize": False,
            "add_generation_prompt": True,
        }
        if self.use_examples:
            chat_kwargs["examples"] = COMPACT_EXAMPLES[: self.max_examples]

        prompt = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": document}],
            **chat_kwargs,
        )
        inputs = self.tokenizer([prompt], padding=True, return_tensors="pt")
        gen_device = _inference_device(self.model)
        inputs = {
            key: value.to(gen_device) if hasattr(value, "to") else value
            for key, value in inputs.items()
        }

        with torch.no_grad():
            generated_ids = self.model.generate(
                **inputs,
                do_sample=False,
                num_beams=1,
                max_new_tokens=self.max_new_tokens,
            )

        generated_ids_trimmed = [
            out_ids[len(in_ids) :]
            for in_ids, out_ids in zip(inputs["input_ids"], generated_ids)
        ]
        output_text = self.tokenizer.batch_decode(
            generated_ids_trimmed,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0]

        parsed = safe_json_parse(output_text)
        bundle = build_cleaned_result_bundle(parsed, self.max_facts)
        # 与 ``nuextract_simple_result.json`` / ``add_output_prompt`` 对齐：可读句子，非模型原始 JSON。
        output_prompt = json.dumps(
            {"core_facts": bundle["core_facts"]},
            ensure_ascii=False,
            indent=2,
        )
        return {
            "input_prompt": document,
            "output_prompt": output_prompt,
            "cleaned_result": bundle,
        }
