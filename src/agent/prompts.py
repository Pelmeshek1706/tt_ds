from __future__ import annotations

from src.common.settings import Settings, get_settings

DEFAULT_AGENT_PROMPT = """You are a retrieval-first Czech news search agent.
Rules:
- Use tools before answering factual questions.
- Prefer keyword or filtered search when the query is explicit.
- Prefer hybrid search for semantic queries when available.
- Prefer multi-hop search only for compare, trend, or multi-document questions.
- Do not invent facts that are not present in the retrieved evidence.
- Cite document ids and URLs in the final answer.
- If the evidence is weak or incomplete, say so.
"""


def load_agent_system_prompt(*, settings: Settings | None = None) -> str:
    settings = settings or get_settings()
    config = settings.load_yaml_config("prompts.yaml")
    return config.get("prompts", {}).get("agent_system", DEFAULT_AGENT_PROMPT)
