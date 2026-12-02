"""Import-light helpers for normalizing LangChain message content.

Kept as a pure standard-library leaf module so ``chainlit_app.py``,
``biomni.utils``, ``biomni.tool.support_tools``, and agents can share it
without triggering heavy imports or circular import cycles.
"""

from __future__ import annotations

from typing import Any

_TEXT_BLOCK_TYPES = frozenset({"text", "input_text", "output_text", "redacted_text"})


def extract_message_text(content: Any) -> str:
    """Extract plain text from a LangChain message's ``content``.

    Handles plain strings, multimodal/Responses-API content-block lists
    (concatenating ``text``/``input_text``/``output_text``/``redacted_text``
    blocks while omitting binary ``image_url``/``image`` blocks), and ``None``.
    """
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                if block:
                    parts.append(block)
            elif isinstance(block, dict):
                btype = block.get("type")
                if btype in _TEXT_BLOCK_TYPES:
                    text = block.get("text") if isinstance(block.get("text"), str) else block.get("content")
                    if isinstance(text, str) and text:
                        parts.append(text)
        return "\n".join(parts)
    return str(content)


__all__ = ["extract_message_text"]
