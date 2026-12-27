"""Semantic Router client: ask which backend to use, then Junctions serves it."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

import httpx

from junctions.placement import ModelView, parse_time

AUTO_MODEL_ID = "junctions/auto"
DEFAULT_ENTRYPOINT = "vllm-sr/auto"
PREVIEW_PATH = "/api/v1/routing/preview"
SELECTED_MODEL_HEADER = "x-junctions-selected-model"


class RouterError(RuntimeError):
    """Raised when Semantic Router cannot name a backend model."""


class RouterUnavailable(RouterError):
    """Raised when the Semantic Router sidecar is down or returns no selection."""


@dataclass(frozen=True)
class RouteDecision:
    model_name: str
    source: str
    requested: str


class SemanticRouter(Protocol):
    async def select_model(self, payload: dict[str, Any]) -> str:
        ...


def is_auto_model(name: str | None) -> bool:
    return bool(name) and name.strip() == AUTO_MODEL_ID


def extract_prompt(payload: dict[str, Any]) -> str:
    """Turn a chat or completions body into the text Semantic Router scores."""

    messages = payload.get("messages")
    if isinstance(messages, list):
        parts: list[str] = []
        for item in messages:
            if not isinstance(item, dict):
                continue
            content = item.get("content")
            text = _content_text(content)
            if text:
                parts.append(text)
        if parts:
            return "\n".join(parts)
    prompt = payload.get("prompt")
    if isinstance(prompt, str) and prompt.strip():
        return prompt.strip()
    if isinstance(prompt, list):
        joined = "\n".join(str(item) for item in prompt if str(item).strip())
        if joined.strip():
            return joined.strip()
    text = payload.get("text")
    if isinstance(text, str) and text.strip():
        return text.strip()
    return ""


def _content_text(content: Any) -> str:
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str) and item.strip():
                parts.append(item.strip())
            elif isinstance(item, dict):
                text = item.get("text")
                if isinstance(text, str) and text.strip():
                    parts.append(text.strip())
        return "\n".join(parts)
    return ""


def selected_model_from_preview(payload: Any) -> str:
    if not isinstance(payload, dict):
        raise RouterUnavailable("router preview response must be a JSON object")
    error = payload.get("error")
    if isinstance(error, dict) and error.get("message"):
        raise RouterUnavailable(str(error["message"]))
    for key in ("selected_model", "model", "recommended_model"):
        value = payload.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    recommended = payload.get("recommended_models")
    if isinstance(recommended, list):
        for item in recommended:
            if isinstance(item, str) and item.strip():
                return item.strip()
    raise RouterUnavailable("router preview returned no selected_model")


def catalog_names(views: list[ModelView]) -> list[str]:
    names: list[str] = []
    seen: set[str] = set()
    for view in views:
        name = view.entry.name
        if name in seen:
            continue
        seen.add(name)
        names.append(name)
    return names


def match_catalog_name(selected: str, names: list[str]) -> str | None:
    if selected in names:
        return selected
    lowered = {name.lower(): name for name in names}
    return lowered.get(selected.lower())


def fallback_chat_model(
    views: list[ModelView],
    *,
    default_model: str | None,
) -> str:
    """Pick last-used catalog model, then the configured default chat model."""

    names = catalog_names(views)
    if not names:
        raise RouterError("no catalog models available for junctions/auto fallback")

    used: list[tuple[Any, str]] = []
    for view in views:
        stamp = parse_time(view.state.last_used_at)
        if stamp is None:
            continue
        used.append((stamp, view.entry.name))
    if used:
        used.sort(key=lambda item: item[0], reverse=True)
        return used[0][1]

    if default_model:
        matched = match_catalog_name(default_model, names)
        if matched is not None:
            return matched
    return names[0]


class HttpSemanticRouter:
    """Ask the CPU Semantic Router sidecar which Junctions backend to use."""

    def __init__(
        self,
        management_url: str = "http://127.0.0.1:8080",
        *,
        entrypoint: str = DEFAULT_ENTRYPOINT,
        timeout_s: float = 5.0,
    ) -> None:
        self.management_url = management_url.rstrip("/")
        self.entrypoint = entrypoint
        self.timeout = httpx.Timeout(timeout_s)

    async def select_model(self, payload: dict[str, Any]) -> str:
        body: dict[str, Any] = {
            "model": self.entrypoint,
            "text": extract_prompt(payload),
        }
        messages = payload.get("messages")
        if isinstance(messages, list):
            body["messages"] = messages
        tools = payload.get("tools")
        if isinstance(tools, list):
            body["tools"] = tools

        url = f"{self.management_url}{PREVIEW_PATH}"
        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                response = await client.post(url, json=body)
        except httpx.HTTPError as exc:
            raise RouterUnavailable(f"semantic router unreachable: {exc}") from exc

        if response.status_code >= 400:
            raise RouterUnavailable(
                f"semantic router preview failed: HTTP {response.status_code}"
            )
        try:
            data = response.json()
        except ValueError as exc:
            raise RouterUnavailable("semantic router preview returned invalid JSON") from exc
        return selected_model_from_preview(data)


async def resolve_auto_model(
    payload: dict[str, Any],
    *,
    router: SemanticRouter,
    views: list[ModelView],
    default_model: str | None,
) -> RouteDecision:
    """Ask Semantic Router, then fall back to last-used or the default chat model."""

    names = catalog_names(views)
    try:
        selected = await router.select_model(payload)
        matched = match_catalog_name(selected, names)
        if matched is not None:
            return RouteDecision(model_name=matched, source="router", requested=AUTO_MODEL_ID)
    except RouterError:
        pass
    fallback = fallback_chat_model(views, default_model=default_model)
    return RouteDecision(model_name=fallback, source="fallback", requested=AUTO_MODEL_ID)
