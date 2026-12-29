from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv

load_dotenv()


@dataclass
class ObservabilityStatus:
    """Поточний статус підключення систем observability (LangSmith / Langfuse)."""

    langsmith_enabled: bool
    langsmith_project: str
    langsmith_endpoint: str
    langfuse_enabled: bool
    callbacks: List[Any]


def configure_observability(
    project_name: Optional[str] = None,
    enable_langfuse: bool = True,
) -> ObservabilityStatus:
    """
    Ініціалізує observability для LangGraph MAS:
    1) LangSmith — активується автоматично, якщо в `.env` задано `LANGCHAIN_API_KEY`
       (або `LANGSMITH_API_KEY`) та `LANGCHAIN_TRACING_V2=true` (або `LANGSMITH_TRACING=true`).
    2) Langfuse — опціонально підключає CallbackHandler, якщо встановлено пакет `langfuse`
       і заповнені `LANGFUSE_PUBLIC_KEY` та `LANGFUSE_SECRET_KEY`.
    """
    ls_api_key = os.getenv("LANGSMITH_API_KEY") or os.getenv("LANGCHAIN_API_KEY") or ""
    ls_flag = (
        os.getenv("LANGSMITH_TRACING", "")
        or os.getenv("LANGCHAIN_TRACING_V2", "")
    ).strip().lower()
    ls_project = (
        project_name
        or os.getenv("LANGSMITH_PROJECT")
        or os.getenv("LANGCHAIN_PROJECT")
        or "fitness-mas-langgraph"
    )
    ls_endpoint = (
        os.getenv("LANGSMITH_ENDPOINT")
        or os.getenv("LANGCHAIN_ENDPOINT")
        or "https://api.smith.langchain.com"
    )

    langsmith_enabled = bool(ls_api_key) and ls_flag in ("true", "1", "yes")
    if langsmith_enabled:
        # Синхронізуємо обидва набори змінних середовища (LangSmith SDK v0.2+ і LangChain v0.3+)
        os.environ["LANGSMITH_TRACING"] = "true"
        os.environ["LANGCHAIN_TRACING_V2"] = "true"
        os.environ["LANGSMITH_API_KEY"] = ls_api_key
        os.environ["LANGCHAIN_API_KEY"] = ls_api_key
        os.environ["LANGSMITH_PROJECT"] = ls_project
        os.environ["LANGCHAIN_PROJECT"] = ls_project
        os.environ["LANGSMITH_ENDPOINT"] = ls_endpoint
        os.environ["LANGCHAIN_ENDPOINT"] = ls_endpoint

    callbacks: List[Any] = []
    langfuse_enabled = False

    if enable_langfuse and os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY"):
        try:
            from langfuse.langchain import CallbackHandler  # type: ignore

            callbacks.append(CallbackHandler())
            langfuse_enabled = True
        except Exception:
            try:
                from langfuse.callback import CallbackHandler  # type: ignore

                callbacks.append(CallbackHandler())
                langfuse_enabled = True
            except Exception:
                langfuse_enabled = False

    return ObservabilityStatus(
        langsmith_enabled=langsmith_enabled,
        langsmith_project=ls_project,
        langsmith_endpoint=ls_endpoint,
        langfuse_enabled=langfuse_enabled,
        callbacks=callbacks,
    )


def build_traced_config(
    thread_id: str,
    run_name: str,
    tags: Optional[List[str]] = None,
    metadata: Optional[Dict[str, Any]] = None,
    status: Optional[ObservabilityStatus] = None,
) -> Dict[str, Any]:
    """
    Формує конфігурацію `config` для `graph.invoke(...)` із прив'язкою до thread_id,
    назви запуску (run_name), тегів та метаданих для зручного перегляду у LangSmith.
    """
    obs = status if status is not None else configure_observability()
    cfg: Dict[str, Any] = {
        "configurable": {"thread_id": str(thread_id)},
        "run_name": run_name,
        "tags": tags or ["fitness-mas", "gemini-3.5-flash-lite"],
        "metadata": {
            "domain": "sports_fitness_tracker",
            "thread_id": str(thread_id),
            **(metadata or {}),
        },
    }
    if obs.callbacks:
        cfg["callbacks"] = obs.callbacks
    return cfg


def print_observability_banner(status: Optional[ObservabilityStatus] = None) -> ObservabilityStatus:
    """Виводить діагностику підключення LangSmith / Langfuse у консоль."""
    obs = status if status is not None else configure_observability()
    print("=" * 82)
    print("OBSERVABILITY STATUS (LangSmith / Langfuse)")
    print("=" * 82)
    if obs.langsmith_enabled:
        print(f"  LangSmith : УВІМКНЕНО (проєкт: '{obs.langsmith_project}')")
        print(f"  Dashboard : https://smith.langchain.com (перейдіть у Tracing Projects -> {obs.langsmith_project})")
    else:
        print("  LangSmith : ВИМКНЕНО (для активації додайте LANGCHAIN_TRACING_V2=true та LANGCHAIN_API_KEY у .env)")
    print(f"  Langfuse  : {'УВІМКНЕНО' if obs.langfuse_enabled else 'ВИМКНЕНО (опціонально)'}")
    print("=" * 82)
    return obs


def main() -> None:
    """Тестовий запуск observability: перевіряє змінні середовища та виконує 1 трасований запит."""
    obs = print_observability_banner()

    from mas_langgraph import build_mas_graph, extract_text, make_initial_mas_state

    graph = build_mas_graph(enable_guardrails=True)
    query = (
        "Перевір мою історію тренувань за останні 7 днів, а потім поясни науково "
        "за базою знань, навіщо потрібен тиждень розвантаження (deload)."
    )
    cfg = build_traced_config(
        thread_id="obs-trace-demo-1",
        run_name="MAS_CrossAgent_Trace_Demo",
        tags=["observability-demo", "cross-agent-handoff"],
        status=obs,
    )
    print(f"\n[TRACE DEMO] Запит: {query}")
    state = graph.invoke(make_initial_mas_state(query, session_id="obs-trace-demo-1"), config=cfg)

    agents_chain = []
    for step in state.get("trajectory", []):
        name = step.get("agent_name")
        if name and name not in agents_chain:
            agents_chain.append(name)

    print(f"\n[TRACE DEMO] Ланцюжок агентів: {' -> '.join(agents_chain)}")
    print("-" * 82)
    print(extract_text(state["messages"][-1].content))
    print("-" * 82)
    if obs.langsmith_enabled:
        print(
            f"\nТрейс 'MAS_CrossAgent_Trace_Demo' відправлено в LangSmith -> "
            f"проєкт '{obs.langsmith_project}'."
        )


if __name__ == "__main__":
    main()