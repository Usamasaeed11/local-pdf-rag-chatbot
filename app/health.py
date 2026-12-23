"""Checks that Ollama is running and the needed models are installed."""
from __future__ import annotations

import json
import urllib.error
import urllib.request
from dataclasses import dataclass, field

from app.config import Settings


@dataclass
class Health:
    ok: bool
    reachable: bool
    missing: list[str] = field(default_factory=list)
    detail: str = ""


def _normalize(name: str) -> str:
    name = name.strip()
    return name if ":" in name else f"{name}:latest"


def installed_models(settings: Settings, timeout: float = 3.0) -> list[str]:
    url = settings.ollama_base_url.rstrip("/") + "/api/tags"
    with urllib.request.urlopen(url, timeout=timeout) as response:  # noqa: S310 - local URL from settings
        data = json.load(response)
    return [m.get("name", "") for m in data.get("models", [])]


def check_ollama(settings: Settings, timeout: float = 3.0) -> Health:
    try:
        names = installed_models(settings, timeout)
    except (urllib.error.URLError, OSError, ValueError):
        return Health(
            ok=False,
            reachable=False,
            detail=(
                f"Cannot reach Ollama at {settings.ollama_base_url}. "
                "Start the Ollama app (or run `ollama serve`) and try again."
            ),
        )

    installed = {_normalize(n) for n in names}
    wanted: list[str] = []
    for model in (settings.llm_model, settings.embed_model):
        if model not in wanted:
            wanted.append(model)
    missing = [m for m in wanted if _normalize(m) not in installed]
    if missing:
        commands = "; ".join(f"ollama pull {m}" for m in missing)
        return Health(
            ok=False,
            reachable=True,
            missing=missing,
            detail=f"Ollama is running but these models are not installed: {', '.join(missing)}. Run: {commands}",
        )
    return Health(ok=True, reachable=True)


def main() -> int:
    """python -m app.health : is Ollama running, and are the configured models installed?"""
    from app.config import get_settings

    settings = get_settings()
    result = check_ollama(settings)
    print(f"Chat model:      {settings.llm_model}")
    print(f"Embedding model: {settings.embed_model}")
    if result.reachable:
        print("Installed in Ollama: " + (", ".join(sorted(installed_models(settings))) or "(none)"))
    print("OK: everything is ready." if result.ok else result.detail)
    return 0 if result.ok else 1


if __name__ == "__main__":
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    raise SystemExit(main())
