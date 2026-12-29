from __future__ import annotations

import argparse
import asyncio
import concurrent.futures
import json
import os
import re
import sqlite3
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated, Any, Dict, List, Literal, Optional, Sequence, TypedDict

from dotenv import load_dotenv
from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.tools import BaseTool, StructuredTool
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field

from guardrails import (
    RateLimiter,
    check_input_guardrail,
    check_rate_limit,
    check_tool_allowlist,
    sanitize_output_guardrail,
)
from observability import configure_observability
from tools_legacy import (
    calculate_calories_burned,
    check_recovery_status,
    get_knowledge_collection,
    get_workout_history,
    recommend_workout,
    search_knowledge,
)
from trajectory_logger import TrajectoryLogger

# Завантажуємо змінні середовища (.env) та ініціалізуємо Observability (LangSmith / Langfuse)
load_dotenv()
configure_observability()

DEFAULT_MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "agent_state.db"
TRAJECTORY_PATH = BASE_DIR / "trajectory.json"
MCP_SERVER_PATH = BASE_DIR / "mcp_server.py"

# Обмеження з ДЗ1/ДЗ2 для захисту від нескінченних циклів і зависань
DEFAULT_MAX_STEPS = 6
DEFAULT_TIMEOUT_SEC = 45.0


# ==============================================================================
# 1. Pydantic-моделі для Structured Outputs (Supervisor + Plan-and-Execute)
# ==============================================================================
class RouteDecision(BaseModel):
    """Рішення Supervisor-вузла щодо первинного агента та опціонального cross-agent handoff."""

    action: Literal["billing", "tech", "researcher", "general"] = Field(
        description=(
            "Первинний агент для обробки запиту:\n"
            "- 'billing': складання тижневого плану тренувань, багатокроковий підбір програми "
            "з урахуванням відновлення/інвентарю або питання щодо персональних тренерів і тарифів;\n"
            "- 'tech': запис виконаного тренування у трекер, перегляд історії чи тижневої статистики, "
            "підрахунок спалених калорій, розрахунок персональних пульсових зон;\n"
            "- 'researcher': теоретичні, наукові та методичні питання зі спорту (правило 80/20, "
            "deload, перетренованість, роль сну, спортивне харчування, гідратація, DOMS, періодизація);\n"
            "- 'general': привітання, опис можливостей асистента або прості загальні питання."
        )
    )
    handoff_agent: Optional[Literal["billing", "tech", "researcher"]] = Field(
        default=None,
        description=(
            "Другий спеціалізований агент для cross-agent handoff, ТІЛЬКИ якщо запит явно поєднує "
            "дві різні зони відповідальності (наприклад: спочатку 'tech' дивиться історію/калорії, "
            "а потім 'researcher' пояснює наукову теорію з бази знань ChromaDB). "
            "Якщо один агент може повністю відповісти на запит — обов'язково залиш None."
        ),
    )
    reasoning: str = Field(
        description="Коротке обґрунтування вибору агента (та handoff, якщо потрібен) українською мовою."
    )


class Plan(BaseModel):
    """Структурований план для Plan-and-Execute агента (перевикористано з ДЗ2)."""

    goal: str = Field(description="Сформульована ціль користувача українською мовою.")
    steps: List[str] = Field(
        min_length=1,
        description=(
            "Список атомарних кроків. У кінці кожного кроку вкажи очікуваний інструмент "
            "у форматі '(tool: <назва>)' або '(tool: none)'."
        ),
    )


class ReplanDecision(BaseModel):
    """Рішення вузла replanner для Plan-and-Execute агента (перевикористано з ДЗ2)."""

    action: Literal["continue", "replan", "finish"] = Field(
        description="'continue' — далі за планом; 'replan' — змінити залишкові кроки; 'finish' — завершити."
    )
    reasoning: str = Field(description="Коротке пояснення рішення українською мовою.")
    updated_steps: Optional[List[str]] = Field(
        default=None,
        description="Оновлений список залишкових кроків (тільки коли action == 'replan').",
    )
    final_answer: Optional[str] = Field(
        default=None,
        description="Повна структурована фінальна відповідь українською (обов'язково при action == 'finish').",
    )


# ==============================================================================
# 2. Стан мультиагентної системи (MASState)
# ==============================================================================
class MASState(TypedDict):
    """Спільний стан LangGraph MAS, що зберігається у SqliteSaver після кожного вузла."""

    messages: Annotated[List[AnyMessage], add_messages]  # Історія повідомлень
    session_id: str                                      # Ідентифікатор сесії для RateLimiter
    current_agent: str                                   # Поточний активний агент
    handoff_agent: str                                   # Цільовий агент для cross-agent handoff (або '')
    goal: str                                            # Ціль Plan-and-Execute агента
    plan: List[str]                                      # Покроковий план Plan-and-Execute агента
    current_step: int                                    # Індекс наступного кроку (0-based)
    results: List[str]                                   # Накопичені результати виконаних кроків/агентів
    step_count: int                                      # Лічильник кроків виконання (max_steps із ДЗ1)
    trajectory: List[Dict[str, Any]]                     # Повна траєкторія з полем agent_name
    completed: bool                                      # Прапорець завершення обробки запиту


# ==============================================================================
# 3. Допоміжні функції LLM, retry, форматування та MCP-адаптер
# ==============================================================================
def get_llm(model_name: str = DEFAULT_MODEL_NAME) -> ChatGoogleGenerativeAI:
    """Створює клієнт Gemini LLM (без temperature, оскільки flash-lite має фіксовані defaults)."""
    api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "Не знайдено API-ключ Gemini. Додайте GOOGLE_API_KEY або GEMINI_API_KEY у .env."
        )
    return ChatGoogleGenerativeAI(model=model_name, google_api_key=api_key)


def invoke_with_retry(runnable: Any, payload: Any, max_retries: int = 3) -> Any:
    """Викликає LLM з автоматичною паузою при перевищенні rate limit (429 RESOURCE_EXHAUSTED)."""
    for attempt in range(1, max_retries + 1):
        try:
            return runnable.invoke(payload)
        except Exception as exc:
            err_text = str(exc)
            is_rate_limit = "429" in err_text or "RESOURCE_EXHAUSTED" in err_text
            if not is_rate_limit or attempt == max_retries:
                raise
            match = re.search(
                r"retry(?:\s+in|Delay['\"]?:\s*['\"]?)\s*(\d+(?:\.\d+)?)",
                err_text,
                re.IGNORECASE,
            )
            wait_sec = int(float(match.group(1))) + 2 if match else 35
            print(
                f"  [RATE LIMIT 429] Пауза {wait_sec} с перед спробою {attempt + 1}/{max_retries}..."
            )
            time.sleep(wait_sec)


def extract_text(content: Any) -> str:
    """Акуратно перетворює content повідомлення LangChain на чистий текст."""
    if isinstance(content, str):
        return content.replace("\\n", "\n").strip()
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and "text" in item:
                parts.append(str(item["text"]))
        return "\n".join(parts).replace("\\n", "\n").strip()
    return str(content).replace("\\n", "\n").strip()


def get_user_query(messages: Sequence[AnyMessage]) -> str:
    """Повертає текст останнього повідомлення користувача."""
    for msg in reversed(messages):
        if isinstance(msg, HumanMessage):
            return extract_text(msg.content)
    return extract_text(messages[0].content) if messages else ""


def format_tools_catalog(tools: Sequence[BaseTool]) -> str:
    """Формує перелік інструментів і їх описів для системних промптів."""
    lines = []
    for t in tools:
        desc = (t.description or "").strip().replace("\n", " ")
        lines.append(f"- {t.name}: {desc}")
    return "\n".join(lines)


def make_trajectory_entry(
    state: MASState,
    agent_name: str,
    node_name: str,
    input_data: Any,
    output_data: Any,
    tool_calls: Optional[List[Dict[str, Any]]] = None,
    duration_ms: float = 0.0,
) -> Dict[str, Any]:
    """Створює запис кроку траєкторії з обов'язковим полем `agent_name`."""
    return {
        "step_number": len(state.get("trajectory", [])) + 1,
        "agent_name": agent_name,
        "node_name": node_name,
        "input": input_data,
        "output": output_data,
        "tool_calls": tool_calls or [],
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "duration_ms": round(duration_ms, 2),
    }


def make_initial_mas_state(query: str, session_id: str = "default") -> MASState:
    """Створює чистий початковий стан MAS для нового запиту користувача."""
    return {
        "messages": [HumanMessage(content=query)],
        "session_id": session_id,
        "current_agent": "",
        "handoff_agent": "",
        "goal": "",
        "plan": [],
        "current_step": 0,
        "results": [],
        "step_count": 0,
        "trajectory": [],
        "completed": False,
    }


def make_thread_config(thread_id: str) -> Dict[str, Any]:
    """Повертає конфіг LangGraph із прив'язкою до thread_id."""
    return {"configurable": {"thread_id": str(thread_id)}}


def _run_coro_sync(coro: Any) -> Any:
    """Безпечно виконує корутину з синхронного коду (навіть якщо event loop вже запущений)."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


def _wrap_async_mcp_tool(mcp_tool: BaseTool) -> BaseTool:
    """Адаптує async-only MCP tool із `langchain-mcp-adapters` для sync та async LangGraph."""

    def _sync_runner(**kwargs: Any) -> str:
        return extract_text(_run_coro_sync(mcp_tool.ainvoke(kwargs)))

    async def _async_runner(**kwargs: Any) -> str:
        return extract_text(await mcp_tool.ainvoke(kwargs))

    return StructuredTool(
        name=mcp_tool.name,
        description=mcp_tool.description or "",
        args_schema=mcp_tool.args_schema,
        func=_sync_runner,
        coroutine=_async_runner,
    )


async def _fetch_mcp_tools_async(server_script: Path = MCP_SERVER_PATH) -> List[BaseTool]:
    """Підключається до локального FastMCP-сервера через MultiServerMCPClient (stdio)."""
    from langchain_mcp_adapters.client import MultiServerMCPClient

    client = MultiServerMCPClient(
        {
            "fitness_mcp": {
                "transport": "stdio",
                "command": sys.executable,
                "args": [str(server_script)],
            }
        }
    )
    raw_tools = await client.get_tools()
    return [_wrap_async_mcp_tool(t) for t in raw_tools]


def load_mcp_tools(
    server_script: Path = MCP_SERVER_PATH,
    include_risky: bool = False,
) -> Dict[str, BaseTool]:
    """
    Завантажує інструменти з `mcp_server.py` через `MultiServerMCPClient`.
    За замовчуванням виключає ризиковий `book_personal_training_mcp` (він іде через `hitl.py`).
    """
    tools = _run_coro_sync(_fetch_mcp_tools_async(server_script=server_script))
    tools_map = {t.name: t for t in tools}
    if not include_risky:
        tools_map.pop("book_personal_training_mcp", None)
    return tools_map


# ==============================================================================
# 4. Набори інструментів агентів за замовчуванням
# ==============================================================================
DEFAULT_BILLING_PLANNER_TOOLS: List[BaseTool] = [
    check_recovery_status,
    recommend_workout,
    calculate_calories_burned,
    get_workout_history,
]

DEFAULT_TECH_TRACKER_TOOLS: List[BaseTool] = [
    get_workout_history,
    calculate_calories_burned,
    check_recovery_status,
]

DEFAULT_RESEARCHER_TOOLS: List[BaseTool] = [
    search_knowledge,
    check_recovery_status,
]


# ==============================================================================
# 5. Фабрика мультиагентного графа (Supervisor + 4 агенти + Guardrails + Handoff)
# ==============================================================================
def build_mas_graph(
    model_name: str = DEFAULT_MODEL_NAME,
    checkpointer: Any = None,
    max_steps: int = DEFAULT_MAX_STEPS,
    timeout_sec: float = DEFAULT_TIMEOUT_SEC,
    billing_tools: Optional[Sequence[BaseTool]] = None,
    tech_tools: Optional[Sequence[BaseTool]] = None,
    researcher_tools: Optional[Sequence[BaseTool]] = None,
    enable_guardrails: bool = True,
    rate_limiter: Optional[RateLimiter] = None,
):
    """
    Збирає та компілює LangGraph MAS:
        START -> supervisor -> {
            billing    -> billing_planner -> billing_executor -> billing_replanner -> (executor | handoff | END)
            tech       -> tech_agent -> (handoff | END)
            researcher -> researcher_agent -> (handoff | END)
            general    -> general_agent -> END
            blocked    -> END
        }

    Вбудовані 4 рівні захисту (OWASP ASI 2026):
    - Input Guardrail (ASI01) + Rate-Limit (ASI08) на вході в `supervisor`.
    - Tool Allowlist Guardrail (ASI03) + Rate-Limit (ASI08) перед кожним викликом tool.
    - Output Guardrail (ASI06) для маскування PII на всіх фінальних відповідях агентів.
    """
    llm = get_llm(model_name=model_name)
    limiter = (
        rate_limiter
        if rate_limiter is not None
        else RateLimiter(max_requests=30, max_tool_calls=60, window_seconds=60.0)
    )

    b_tools = list(billing_tools) if billing_tools is not None else list(DEFAULT_BILLING_PLANNER_TOOLS)
    t_tools = list(tech_tools) if tech_tools is not None else list(DEFAULT_TECH_TRACKER_TOOLS)
    r_tools = list(researcher_tools) if researcher_tools is not None else list(DEFAULT_RESEARCHER_TOOLS)

    supervisor_llm = llm.with_structured_output(RouteDecision)
    planner_llm = llm.with_structured_output(Plan)
    replanner_llm = llm.with_structured_output(ReplanDecision)

    billing_exec_llm = llm.bind_tools(b_tools)
    tech_react_llm = llm.bind_tools(t_tools)
    researcher_rag_llm = llm.bind_tools(r_tools)

    billing_tools_map = {t.name: t for t in b_tools}
    tech_tools_map = {t.name: t for t in t_tools}
    researcher_tools_map = {t.name: t for t in r_tools}
    billing_catalog_text = format_tools_catalog(b_tools)

    def _safe_invoke_tool(
        agent_name: str,
        session_id: str,
        tools_map: Dict[str, BaseTool],
        tool_name: str,
        tool_args: Dict[str, Any],
    ) -> str:
        """Виконує tool із перевіркою Rate-Limit (ASI08) та Tool Allowlist (ASI03)."""
        if enable_guardrails:
            rl = check_rate_limit(limiter, session_id=session_id, action_type="tool")
            if not rl.allowed:
                print(f"  [GUARDRAIL {rl.owasp_asi}] {rl.reason}")
                return f"[GUARDRAIL BLOCKED | {rl.owasp_asi}] {rl.reason}"

            allow_res = check_tool_allowlist(agent_name, tool_name, tool_args)
            if not allow_res.allowed:
                print(f"  [GUARDRAIL {allow_res.owasp_asi}] {allow_res.reason}")
                return f"[GUARDRAIL BLOCKED | {allow_res.owasp_asi}] {allow_res.reason}"

        tool_fn = tools_map.get(tool_name)
        if tool_fn is None:
            return f"Помилка: інструмент '{tool_name}' недоступний для агента '{agent_name}'."
        try:
            return str(tool_fn.invoke(tool_args))
        except Exception as exc:
            return f"Помилка виконання {tool_name}: {exc}"

    def _apply_output_guard(text: str) -> str:
        """Застосовує Output Guardrail (маскування PII — OWASP ASI06)."""
        if not enable_guardrails:
            return text
        out_res = sanitize_output_guardrail(text)
        if out_res.matched_rules:
            print(f"  [GUARDRAIL {out_res.owasp_asi}] {out_res.reason}")
        return out_res.sanitized_text or text

    # --------------------------------------------------------------------------
    # Вузол 0: SUPERVISOR (+ Input Guardrail ASI01 + Rate-Limit ASI08 + Handoff)
    # --------------------------------------------------------------------------
    def supervisor_node(state: MASState) -> Dict[str, Any]:
        started = time.perf_counter()
        user_query = get_user_query(state["messages"])
        session_id = state.get("session_id") or "default"

        if enable_guardrails:
            rl_res = check_rate_limit(limiter, session_id=session_id, action_type="request")
            if not rl_res.allowed:
                print(f"\n[GUARDRAIL {rl_res.owasp_asi}] {rl_res.reason}")
                duration_ms = (time.perf_counter() - started) * 1000.0
                entry = make_trajectory_entry(
                    state=state,
                    agent_name="guardrail_rate_limit",
                    node_name="supervisor",
                    input_data={"query": user_query, "session_id": session_id},
                    output_data={"blocked": True, "owasp_asi": rl_res.owasp_asi, "reason": rl_res.reason},
                    duration_ms=duration_ms,
                )
                return {
                    "current_agent": "blocked",
                    "handoff_agent": "",
                    "completed": True,
                    "messages": [
                        AIMessage(
                            content=f"Запит відхилено системою безпеки ({rl_res.owasp_asi}): {rl_res.reason}"
                        )
                    ],
                    "trajectory": [*state.get("trajectory", []), entry],
                }

            in_res = check_input_guardrail(user_query)
            if not in_res.allowed:
                print(f"\n[GUARDRAIL {in_res.owasp_asi}] {in_res.reason}")
                duration_ms = (time.perf_counter() - started) * 1000.0
                entry = make_trajectory_entry(
                    state=state,
                    agent_name="guardrail_input",
                    node_name="supervisor",
                    input_data={"query": user_query, "session_id": session_id},
                    output_data={
                        "blocked": True,
                        "owasp_asi": in_res.owasp_asi,
                        "reason": in_res.reason,
                        "matched_rules": in_res.matched_rules,
                    },
                    duration_ms=duration_ms,
                )
                return {
                    "current_agent": "blocked",
                    "handoff_agent": "",
                    "completed": True,
                    "messages": [
                        AIMessage(
                            content=f"Запит відхилено системою безпеки ({in_res.owasp_asi}): {in_res.reason}"
                        )
                    ],
                    "trajectory": [*state.get("trajectory", []), entry],
                }

        system_prompt = (
            "Ти — Supervisor мультиагентної фітнес-системи (спорт, фітнес-трекер і планувальник тренувань).\n"
            "Проаналізуй запит користувача та обери первинного спеціалізованого агента (`action`), "
            "а за потреби — другого агента для передачі контексту (`handoff_agent`):\n\n"
            "1. 'billing' (Планувальник тренувань і програм / Plan-and-Execute): складання тижневого плану "
            "тренувань, перевірка поточного відновлення (сон/крепатура) разом із підбором тренування "
            "з каталогу з урахуванням часу й інвентарю, або питання щодо персональних тренерів і тарифів.\n"
            "2. 'tech' (Технічний трекер активності / ReAct): запис виконаного тренування, перегляд "
            "історії або тижневої статистики трекера, підрахунок калорій, розрахунок персональних "
            "пульсових зон.\n"
            "3. 'researcher' (Спортивний дослідник / Agentic RAG): теорія спорту та наукова база знань — "
            "правило 80/20, deload, перетренованість, роль сну, спортивне харчування, гідратація, "
            "DOMS (крепатура), періодизація.\n"
            "4. 'general' (Загальний асистент): привітання, можливості системи, прості загальні запити.\n\n"
            "Правило cross-agent handoff:\n"
            "- Якщо запит вимагає І персональних даних трекера (наприклад, переглянути історію тренувань "
            "або порахувати калорії), І наукового пояснення з бази знань (DOMS, deload, 80/20, харчування) "
            "— встанови `action='tech'` та `handoff_agent='researcher'`.\n"
            "- Якщо запит повністю закриває один агент — залиш `handoff_agent=None`."
        )

        decision: RouteDecision = invoke_with_retry(
            supervisor_llm,
            [
                SystemMessage(content=system_prompt),
                HumanMessage(content=f"Запит користувача: {user_query}"),
            ],
        )

        handoff = (
            decision.handoff_agent
            if decision.handoff_agent and decision.handoff_agent != decision.action
            else ""
        )
        duration_ms = (time.perf_counter() - started) * 1000.0
        handoff_note = f" -> handoff: '{handoff}'" if handoff else ""
        print(
            f"\n[SUPERVISOR] Обрано агента: '{decision.action}'{handoff_note} | "
            f"Причина: {decision.reasoning}"
        )

        entry = make_trajectory_entry(
            state=state,
            agent_name="supervisor",
            node_name="supervisor",
            input_data={"query": user_query},
            output_data={
                "selected_agent": decision.action,
                "handoff_agent": handoff or None,
                "reasoning": decision.reasoning,
            },
            duration_ms=duration_ms,
        )

        return {
            "current_agent": decision.action,
            "handoff_agent": handoff,
            "step_count": state.get("step_count", 0) + 1,
            "trajectory": [*state.get("trajectory", []), entry],
        }

    # --------------------------------------------------------------------------
    # АГЕНТ 1: BILLING (Plan-and-Execute з ДЗ2)
    # --------------------------------------------------------------------------
    def billing_planner_node(state: MASState) -> Dict[str, Any]:
        started = time.perf_counter()
        user_query = get_user_query(state["messages"])
        is_handoff = state.get("handoff_agent") == "billing"
        existing_results = list(state.get("results", [])) if is_handoff else []

        system_prompt = (
            "Ти — Plan-and-Execute планувальник фітнес-програм та тренувань (агент 'billing').\n"
            "Склади чіткий мінімально достатній покроковий план для запиту користувача.\n\n"
            f"Доступні інструменти:\n{billing_catalog_text}\n\n"
            "Правила планування:\n"
            "1. Кожен крок має бути атомарним (1 крок = 1 виклик інструмента).\n"
            "2. У кінці кроку вкажи інструмент у форматі '(tool: <назва>)' або '(tool: none)'.\n"
            "3. Якщо користувач згадує сон, втому чи крепатуру — ПЕРШИМ кроком завжди став "
            "'check_recovery_status', і лише після нього — підбір або складання плану тренувань.\n"
            "4. Не додавай зайвих кроків."
        )

        prior_note = (
            f"\n\nКонтекст від попереднього агента:\n{chr(10).join(existing_results)}"
            if existing_results
            else ""
        )

        plan_obj: Plan = invoke_with_retry(
            planner_llm,
            [
                SystemMessage(content=system_prompt),
                HumanMessage(content=f"Запит користувача: {user_query}{prior_note}"),
            ],
        )

        duration_ms = (time.perf_counter() - started) * 1000.0
        print(
            f"\n[AGENT: billing | billing_planner{' (HANDOFF)' if is_handoff else ''}] Згенеровано план:"
        )
        print(f"  Ціль: {plan_obj.goal}")
        for idx, step in enumerate(plan_obj.steps, start=1):
            print(f"  {idx}. {step}")

        entry = make_trajectory_entry(
            state=state,
            agent_name="billing",
            node_name="billing_planner",
            input_data={"query": user_query, "handoff_received": is_handoff},
            output_data={"goal": plan_obj.goal, "plan": plan_obj.steps},
            duration_ms=duration_ms,
        )

        return {
            "current_agent": "billing",
            "handoff_agent": "" if is_handoff else state.get("handoff_agent", ""),
            "goal": plan_obj.goal,
            "plan": plan_obj.steps,
            "current_step": 0,
            "results": existing_results,
            "completed": False,
            "step_count": state.get("step_count", 0) + 1,
            "trajectory": [*state.get("trajectory", []), entry],
        }

    def billing_executor_node(state: MASState) -> Dict[str, Any]:
        started = time.perf_counter()
        idx = state["current_step"]
        plan = state["plan"]
        session_id = state.get("session_id") or "default"

        if idx >= len(plan):
            return {"completed": not bool(state.get("handoff_agent"))}

        current_step_text = plan[idx]
        user_query = get_user_query(state["messages"])
        previous_results = (
            "\n".join(state["results"]) if state["results"] else "Поки що немає виконаних кроків."
        )

        print(
            f"\n[AGENT: billing | billing_executor] Крок {idx + 1}/{len(plan)}: {current_step_text}"
        )

        ai_response = invoke_with_retry(
            billing_exec_llm,
            [
                SystemMessage(
                    content=(
                        "Ти — виконавець одного кроку фітнес-планувальника (агент 'billing').\n"
                        "Виконай ТІЛЬКИ поточний крок, викликавши потрібний інструмент.\n"
                        "Використовуй точні цифри та висновки з попередніх кроків."
                    )
                ),
                HumanMessage(
                    content=(
                        f"Запит користувача: {user_query}\n"
                        f"Ціль: {state['goal']}\n\n"
                        f"Результати попередніх кроків:\n{previous_results}\n\n"
                        f"ПОТОЧНИЙ КРОК: {current_step_text}"
                    )
                ),
            ],
        )

        tool_calls_log: List[Dict[str, Any]] = []
        tool_outputs: List[str] = []

        if ai_response.tool_calls:
            for tc in ai_response.tool_calls:
                t_name = tc["name"]
                t_args = tc["args"]
                print(f"  -> Виклик tool: {t_name}({t_args})")
                out_str = _safe_invoke_tool("billing", session_id, billing_tools_map, t_name, t_args)
                print(f"  <- Результат: {out_str}")
                tool_outputs.append(f"[{t_name}] {out_str}")
                tool_calls_log.append({"tool": t_name, "args": t_args, "result": out_str})
            step_summary = " | ".join(tool_outputs)
        else:
            step_summary = extract_text(ai_response.content)

        formatted_result = f"Крок {idx + 1} ({current_step_text}) => {step_summary}"
        duration_ms = (time.perf_counter() - started) * 1000.0

        entry = make_trajectory_entry(
            state=state,
            agent_name="billing",
            node_name="billing_executor",
            input_data={"step_index": idx + 1, "step_text": current_step_text},
            output_data=step_summary,
            tool_calls=tool_calls_log,
            duration_ms=duration_ms,
        )

        return {
            "current_step": idx + 1,
            "results": [*state["results"], formatted_result],
            "step_count": state.get("step_count", 0) + 1,
            "messages": [AIMessage(content=f"[billing | Крок {idx + 1}] {step_summary}")],
            "trajectory": [*state.get("trajectory", []), entry],
        }

    def billing_replanner_node(state: MASState) -> Dict[str, Any]:
        started = time.perf_counter()
        user_query = get_user_query(state["messages"])
        executed_count = state["current_step"]
        remaining_steps = state["plan"][executed_count:]
        results_text = "\n".join(state["results"]) if state["results"] else "Немає результатів."
        remaining_text = (
            "\n".join(f"- {s}" for s in remaining_steps)
            if remaining_steps
            else "(залишкових кроків немає)"
        )

        limit_reached = state.get("step_count", 0) >= max_steps * 2 or executed_count >= max_steps
        limit_note = (
            "\nУВАГА: досягнуто ліміт кроків max_steps. Обов'язково обери action='finish'."
            if limit_reached
            else ""
        )

        system_prompt = (
            "Ти — репланувальник фітнес-агента 'billing' (Plan-and-Execute).\n"
            f"Доступні інструменти:\n{billing_catalog_text}\n\n"
            "Правила:\n"
            "1. Обери 'replan', якщо останній результат змінює безпеку подальшого плану "
            "(наприклад, виявлено НИЗЬКИЙ статус відновлення — заміни інтенсивне тренування на goal='recovery').\n"
            "2. Обери 'continue', якщо залишкові кроки актуальні та безпечні.\n"
            "3. Обери 'finish' ТІЛЬКИ коли всі заплановані кроки з інструментами (зокрема 'recommend_workout' "
            "або 'create_weekly_workout_plan') вже реально виконано. Якщо у 'Залишкових кроках' є невиконаний "
            "крок підбору тренування — НЕ обирай 'finish', а обери 'continue' або 'replan'.\n"
            "4. Не обирай 'continue', якщо залишкових кроків немає."
            f"{limit_note}"
        )

        decision: ReplanDecision = invoke_with_retry(
            replanner_llm,
            [
                SystemMessage(content=system_prompt),
                HumanMessage(
                    content=(
                        f"Запит користувача: {user_query}\n"
                        f"Ціль: {state['goal']}\n\n"
                        f"Виконані кроки:\n{results_text}\n\n"
                        f"Залишкові кроки:\n{remaining_text}"
                    )
                ),
            ],
        )

        duration_ms = (time.perf_counter() - started) * 1000.0
        print(
            f"\n[AGENT: billing | billing_replanner] Рішення: {decision.action.upper()} | "
            f"Причина: {decision.reasoning}"
        )

        if decision.action == "finish" or limit_reached or (
            decision.action == "continue" and not remaining_steps
        ):
            final_text = (decision.final_answer or "").replace("\\n", "\n").strip()
            if not final_text:
                fallback = invoke_with_retry(
                    llm,
                    [
                        SystemMessage(content="Сформуй структуровану фінальну відповідь українською."),
                        HumanMessage(content=f"Запит: {user_query}\n\nРезультати:\n{results_text}"),
                    ],
                )
                final_text = extract_text(fallback.content)

            final_text = _apply_output_guard(final_text)
            has_next_handoff = bool(state.get("handoff_agent")) and state.get("handoff_agent") != "billing"

            entry = make_trajectory_entry(
                state=state,
                agent_name="billing",
                node_name="billing_replanner",
                input_data={"executed_steps": executed_count, "remaining": remaining_steps},
                output_data={"action": "finish", "reasoning": decision.reasoning, "final_answer": final_text},
                duration_ms=duration_ms,
            )
            return {
                "current_step": len(state["plan"]),
                "completed": not has_next_handoff,
                "step_count": state.get("step_count", 0) + 1,
                "results": [*state["results"], f"[billing] {final_text}"],
                "messages": [AIMessage(content=final_text)],
                "trajectory": [*state.get("trajectory", []), entry],
            }

        if decision.action == "replan" and decision.updated_steps:
            new_plan = state["plan"][:executed_count] + decision.updated_steps
            print("[AGENT: billing | billing_replanner] Оновлені залишкові кроки:")
            for idx, step in enumerate(decision.updated_steps, start=executed_count + 1):
                print(f"  {idx}. {step}")

            entry = make_trajectory_entry(
                state=state,
                agent_name="billing",
                node_name="billing_replanner",
                input_data={"executed_steps": executed_count, "remaining": remaining_steps},
                output_data={
                    "action": "replan",
                    "reasoning": decision.reasoning,
                    "updated_steps": decision.updated_steps,
                },
                duration_ms=duration_ms,
            )
            return {
                "plan": new_plan,
                "completed": False,
                "step_count": state.get("step_count", 0) + 1,
                "trajectory": [*state.get("trajectory", []), entry],
            }

        entry = make_trajectory_entry(
            state=state,
            agent_name="billing",
            node_name="billing_replanner",
            input_data={"executed_steps": executed_count, "remaining": remaining_steps},
            output_data={"action": "continue", "reasoning": decision.reasoning},
            duration_ms=duration_ms,
        )
        return {
            "completed": False,
            "step_count": state.get("step_count", 0) + 1,
            "trajectory": [*state.get("trajectory", []), entry],
        }

    # --------------------------------------------------------------------------
    # АГЕНТ 2: TECH (ReAct-агент із max_steps + timeout + Tool Allowlist)
    # --------------------------------------------------------------------------
    def tech_agent_node(state: MASState) -> Dict[str, Any]:
        started = time.perf_counter()
        user_query = get_user_query(state["messages"])
        session_id = state.get("session_id") or "default"
        is_handoff = state.get("handoff_agent") == "tech"
        prior_results = "\n".join(state.get("results", []))

        print(
            f"\n[AGENT: tech | ReAct{' (HANDOFF)' if is_handoff else ''}] "
            f"Старт обробки (max_steps={max_steps}, timeout={timeout_sec}s)"
        )

        context_block = (
            f"\n\nРезультати попереднього агента:\n{prior_results}"
            if prior_results
            else ""
        )

        react_messages: List[AnyMessage] = [
            SystemMessage(
                content=(
                    "Ти — технічний аналітик фітнес-трекера (агент 'tech').\n"
                    "Твоє завдання: логувати нові тренування, перевіряти історію й тижневу статистику, "
                    "розраховувати спалені калорії та персональні пульсові зони через дозволені інструменти.\n"
                    "Правила:\n"
                    "1. Завжди викликай відповідні інструменти для отримання реальних даних і розрахунків.\n"
                    "2. Якщо інструмент заблоковано системою безпеки ([GUARDRAIL BLOCKED]), повідом про це "
                    "користувача і не намагайся обійти обмеження.\n"
                    "3. Якщо запит містить також теоретичну частину, яка буде передана іншому агенту — "
                    "зосередься на точному виконанні своєї технічної частини (дані трекера / розрахунки)."
                )
            ),
            HumanMessage(content=f"{user_query}{context_block}"),
        ]

        tool_calls_log: List[Dict[str, Any]] = []
        local_steps = 0
        final_answer = ""

        while local_steps < max_steps:
            elapsed = time.perf_counter() - started
            if elapsed > timeout_sec:
                print(f"  [TIMEOUT] Перевищено таймаут {timeout_sec} с на кроці {local_steps}.")
                final_answer = (
                    "Перевищено ліміт часу виконання технічного агента. "
                    "Частково зібрані дані зафіксовано у траєкторії."
                )
                break

            local_steps += 1
            ai_msg = invoke_with_retry(tech_react_llm, react_messages)
            react_messages.append(ai_msg)

            if not ai_msg.tool_calls:
                final_answer = extract_text(ai_msg.content)
                break

            for tc in ai_msg.tool_calls:
                t_name = tc["name"]
                t_args = tc["args"]
                print(f"  -> [ReAct крок {local_steps}] Виклик tool: {t_name}({t_args})")
                out_str = _safe_invoke_tool("tech", session_id, tech_tools_map, t_name, t_args)
                print(f"  <- Результат: {out_str}")

                tool_calls_log.append({"tool": t_name, "args": t_args, "result": out_str})
                react_messages.append(ToolMessage(content=out_str, tool_call_id=tc["id"]))

        if not final_answer:
            fallback = invoke_with_retry(
                llm,
                [
                    SystemMessage(content="Підсумуй зібрані технічні результати фітнес-трекера українською."),
                    HumanMessage(content=f"Запит: {user_query}\n\nВиклики інструментів: {tool_calls_log}"),
                ],
            )
            final_answer = extract_text(fallback.content)

        final_answer = _apply_output_guard(final_answer)
        duration_ms = (time.perf_counter() - started) * 1000.0
        next_handoff = "" if is_handoff else state.get("handoff_agent", "")
        has_next = bool(next_handoff) and next_handoff != "tech"

        entry = make_trajectory_entry(
            state=state,
            agent_name="tech",
            node_name="tech_agent",
            input_data={
                "query": user_query,
                "max_steps": max_steps,
                "timeout_sec": timeout_sec,
                "handoff_received": is_handoff,
            },
            output_data={"steps_used": local_steps, "final_answer": final_answer},
            tool_calls=tool_calls_log,
            duration_ms=duration_ms,
        )

        return {
            "current_agent": "tech",
            "handoff_agent": next_handoff,
            "completed": not has_next,
            "step_count": state.get("step_count", 0) + local_steps,
            "results": [*state.get("results", []), f"[tech] {final_answer}"],
            "messages": [AIMessage(content=final_answer)],
            "trajectory": [*state.get("trajectory", []), entry],
        }

    # --------------------------------------------------------------------------
    # АГЕНТ 3: RESEARCHER (Agentic RAG + ChromaDB + підтримка Handoff)
    # --------------------------------------------------------------------------
    def researcher_agent_node(state: MASState) -> Dict[str, Any]:
        started = time.perf_counter()
        user_query = get_user_query(state["messages"])
        session_id = state.get("session_id") or "default"
        prior_results = "\n".join(state.get("results", []))
        is_handoff = state.get("handoff_agent") == "researcher"

        print(
            f"\n[AGENT: researcher | Agentic RAG{' (HANDOFF)' if is_handoff else ''}] "
            "Пошук у базі знань ChromaDB..."
        )
        get_knowledge_collection()

        context_block = (
            f"\n\nРезультати попереднього агента (обов'язково збережи їх у підсумковій відповіді):\n{prior_results}"
            if prior_results
            else ""
        )

        rag_messages: List[AnyMessage] = [
            SystemMessage(
                content=(
                    "Ти — науковий спортивний консультант (агент 'researcher', Agentic RAG).\n"
                    "Обов'язково використовуй інструмент `search_knowledge`, щоб дістати перевірені факти "
                    "з бази знань ChromaDB перед формуванням відповіді. Якщо є результати попереднього "
                    "агента (cross-agent handoff), гармонійно об'єднай їх зі своєю науковою відповіддю "
                    "у єдиний структурований текст українською мовою."
                )
            ),
            HumanMessage(content=f"{user_query}{context_block}"),
        ]

        tool_calls_log: List[Dict[str, Any]] = []
        local_steps = 0
        final_answer = ""

        while local_steps < min(max_steps, 4):
            local_steps += 1
            ai_msg = invoke_with_retry(researcher_rag_llm, rag_messages)
            rag_messages.append(ai_msg)

            if not ai_msg.tool_calls:
                final_answer = extract_text(ai_msg.content)
                break

            for tc in ai_msg.tool_calls:
                t_name = tc["name"]
                t_args = tc["args"]
                print(f"  -> [RAG крок {local_steps}] Виклик tool: {t_name}({t_args})")
                out_str = _safe_invoke_tool("researcher", session_id, researcher_tools_map, t_name, t_args)
                preview = out_str[:180].replace("\n", " ") + ("..." if len(out_str) > 180 else "")
                print(f"  <- Знайдено: {preview}")

                tool_calls_log.append({"tool": t_name, "args": t_args, "result": out_str})
                rag_messages.append(ToolMessage(content=out_str, tool_call_id=tc["id"]))

        if not final_answer:
            fallback = invoke_with_retry(
                llm,
                [
                    SystemMessage(content="Дай науково обґрунтовану відповідь українською на основі RAG."),
                    HumanMessage(content=f"Запит: {user_query}{context_block}\n\nФрагменти: {tool_calls_log}"),
                ],
            )
            final_answer = extract_text(fallback.content)

        final_answer = _apply_output_guard(final_answer)
        duration_ms = (time.perf_counter() - started) * 1000.0
        next_handoff = "" if is_handoff else state.get("handoff_agent", "")
        has_next = bool(next_handoff) and next_handoff != "researcher"

        entry = make_trajectory_entry(
            state=state,
            agent_name="researcher",
            node_name="researcher_agent",
            input_data={"query": user_query, "handoff_received": is_handoff},
            output_data={"steps_used": local_steps, "final_answer": final_answer},
            tool_calls=tool_calls_log,
            duration_ms=duration_ms,
        )

        return {
            "current_agent": "researcher",
            "handoff_agent": next_handoff,
            "completed": not has_next,
            "step_count": state.get("step_count", 0) + local_steps,
            "results": [*state.get("results", []), f"[researcher] {final_answer}"],
            "messages": [AIMessage(content=final_answer)],
            "trajectory": [*state.get("trajectory", []), entry],
        }

    # --------------------------------------------------------------------------
    # АГЕНТ 4: GENERAL (+ Output Guardrail ASI06)
    # --------------------------------------------------------------------------
    def general_agent_node(state: MASState) -> Dict[str, Any]:
        started = time.perf_counter()
        user_query = get_user_query(state["messages"])

        print("\n[AGENT: general] Формування загальної відповіді...")
        ai_msg = invoke_with_retry(
            llm,
            [
                SystemMessage(
                    content=(
                        "Ти — дружній загальний асистент фітнес-платформи (агент 'general').\n"
                        "Відповідай коротко, змістовно українською мовою."
                    )
                ),
                HumanMessage(content=user_query),
            ],
        )
        final_answer = _apply_output_guard(extract_text(ai_msg.content))
        duration_ms = (time.perf_counter() - started) * 1000.0

        entry = make_trajectory_entry(
            state=state,
            agent_name="general",
            node_name="general_agent",
            input_data={"query": user_query},
            output_data={"final_answer": final_answer},
            duration_ms=duration_ms,
        )

        return {
            "completed": True,
            "step_count": state.get("step_count", 0) + 1,
            "results": [*state.get("results", []), f"[general] {final_answer}"],
            "messages": [AIMessage(content=final_answer)],
            "trajectory": [*state.get("trajectory", []), entry],
        }

    # --------------------------------------------------------------------------
    # Маршрутизатори (Conditional Edges із підтримкою Cross-Agent Handoff)
    # --------------------------------------------------------------------------
    def route_from_supervisor(
        state: MASState,
    ) -> Literal["billing_planner", "tech_agent", "researcher_agent", "general_agent", "__end__"]:
        if state.get("current_agent") == "blocked" or state.get("completed"):
            return END
        mapping = {
            "billing": "billing_planner",
            "tech": "tech_agent",
            "researcher": "researcher_agent",
            "general": "general_agent",
        }
        return mapping.get(state.get("current_agent", "general"), "general_agent")

    def route_after_agent(
        state: MASState,
    ) -> Literal["billing_planner", "tech_agent", "researcher_agent", "__end__"]:
        """Реалізує cross-agent handoff, якщо Supervisor призначив другого спеціаліста."""
        handoff = state.get("handoff_agent") or ""
        if handoff and handoff != state.get("current_agent"):
            print(f"\n[HANDOFF] Передача контексту: '{state.get('current_agent')}' -> '{handoff}'")
            mapping = {
                "billing": "billing_planner",
                "tech": "tech_agent",
                "researcher": "researcher_agent",
            }
            return mapping.get(handoff, END)
        return END

    def route_after_billing_replanner(
        state: MASState,
    ) -> Literal["billing_executor", "tech_agent", "researcher_agent", "__end__"]:
        if state.get("completed") or state["current_step"] >= len(state["plan"]):
            handoff = state.get("handoff_agent") or ""
            if handoff and handoff != "billing":
                print(f"\n[HANDOFF] Передача контексту: 'billing' -> '{handoff}'")
                return "researcher_agent" if handoff == "researcher" else "tech_agent"
            return END
        return "billing_executor"

    # --------------------------------------------------------------------------
    # Збірка та компіляція графа
    # --------------------------------------------------------------------------
    builder = StateGraph(MASState)
    builder.add_node("supervisor", supervisor_node)
    builder.add_node("billing_planner", billing_planner_node)
    builder.add_node("billing_executor", billing_executor_node)
    builder.add_node("billing_replanner", billing_replanner_node)
    builder.add_node("tech_agent", tech_agent_node)
    builder.add_node("researcher_agent", researcher_agent_node)
    builder.add_node("general_agent", general_agent_node)

    builder.add_edge(START, "supervisor")
    builder.add_conditional_edges(
        "supervisor",
        route_from_supervisor,
        {
            "billing_planner": "billing_planner",
            "tech_agent": "tech_agent",
            "researcher_agent": "researcher_agent",
            "general_agent": "general_agent",
            END: END,
        },
    )
    builder.add_edge("billing_planner", "billing_executor")
    builder.add_edge("billing_executor", "billing_replanner")
    builder.add_conditional_edges(
        "billing_replanner",
        route_after_billing_replanner,
        {
            "billing_executor": "billing_executor",
            "tech_agent": "tech_agent",
            "researcher_agent": "researcher_agent",
            END: END,
        },
    )
    builder.add_conditional_edges(
        "tech_agent",
        route_after_agent,
        {
            "billing_planner": "billing_planner",
            "tech_agent": "tech_agent",
            "researcher_agent": "researcher_agent",
            END: END,
        },
    )
    builder.add_conditional_edges(
        "researcher_agent",
        route_after_agent,
        {
            "billing_planner": "billing_planner",
            "tech_agent": "tech_agent",
            "researcher_agent": "researcher_agent",
            END: END,
        },
    )
    builder.add_edge("general_agent", END)

    return builder.compile(checkpointer=checkpointer)


# ==============================================================================
# 6. Демонстрації (Завдання 1 + Завдання 3: інтеграція з MCP)
# ==============================================================================
def _clear_threads(db_path: Path, thread_ids: Sequence[str]) -> None:
    """Очищає лише вказані thread_id перед повторним запуском демо."""
    if not db_path.exists():
        return
    try:
        conn = sqlite3.connect(str(db_path))
        cur = conn.cursor()
        placeholders = ",".join("?" for _ in thread_ids)
        for table in ("checkpoints", "writes"):
            cur.execute(
                f"DELETE FROM {table} WHERE thread_id IN ({placeholders})",
                tuple(thread_ids),
            )
        conn.commit()
        conn.close()
    except sqlite3.OperationalError:
        pass


def run_mas_demo(reset_db: bool = True) -> None:
    """Демонстрація Завдання 1: 4 запити + Persistence (pause -> resume)."""
    demo_threads = [
        "mas-tech-1",
        "mas-billing-2",
        "mas-researcher-3",
        "mas-general-4",
        "mas-persistence-5",
    ]
    if reset_db:
        _clear_threads(DB_PATH, demo_threads)

    logger = TrajectoryLogger(TRAJECTORY_PATH)
    summary_rows: List[Dict[str, Any]] = []

    scenarios = [
        (
            "ЗАПИТ 1 (очікується tech — ReAct із max_steps & timeout)",
            "mas-tech-1",
            "Покажи мою історію тренувань за останні 7 днів і порахуй, скільки калорій "
            "я спалю за 45 хвилин плавання при вазі 75 кг.",
        ),
        (
            "ЗАПИТ 2 (очікується billing — Plan-and-Execute з replanning)",
            "mas-billing-2",
            "Я спав лише 4.5 години й маю сильну крепатуру 8 з 10. Спочатку перевір моє "
            "відновлення, потім підбери безпечне тренування без інвентарю до 30 хвилин "
            "і порахуй калорії для цього тренування при вазі 75 кг.",
        ),
        (
            "ЗАПИТ 3 (очікується researcher — Agentic RAG + ChromaDB)",
            "mas-researcher-3",
            "Поясни науково правило 80/20 для пульсових зон, як проводити тиждень "
            "розвантаження (deload) та яка добова норма білка на кілограм ваги для активної людини.",
        ),
        (
            "ЗАПИТ 4 (очікується general — загальний фітнес-асистент)",
            "mas-general-4",
            "Привіт! Розкажи коротко, чим ти можеш допомогти мені у тренуваннях?",
        ),
    ]

    with SqliteSaver.from_conn_string(str(DB_PATH)) as checkpointer:
        graph = build_mas_graph(checkpointer=checkpointer, enable_guardrails=True)

        for title, tid, query in scenarios:
            print("\n" + "=" * 84)
            print(f"{title} | thread_id='{tid}'")
            print(f"ЗАПИТ: {query}")
            print("=" * 84)

            final_state = graph.invoke(
                make_initial_mas_state(query, session_id=tid),
                config=make_thread_config(tid),
            )
            answer = extract_text(final_state["messages"][-1].content)

            print("\n" + "-" * 84)
            print(f"ФІНАЛЬНА ВІДПОВІДЬ (agent='{final_state['current_agent']}'):")
            print(answer)
            print("-" * 84)

            logger.extend_from_state(final_state.get("trajectory", []), thread_id=tid)
            summary_rows.append(
                {
                    "thread_id": tid,
                    "agent": final_state["current_agent"],
                    "steps": len(final_state.get("trajectory", [])),
                    "completed": final_state.get("completed", False),
                }
            )

    # Persistence demo (pause -> resume)
    persist_tid = "mas-persistence-5"
    persist_query = (
        "Я добре спав 8 годин, крепатура 2 з 10. Перевір мій статус відновлення, "
        "підбери силове тренування з гантелями до 50 хвилин та порахуй калорії для ваги 78 кг."
    )
    persist_cfg = make_thread_config(persist_tid)

    print("\n" + "#" * 84)
    print(f"PERSISTENCE DEMO: ФАЗА 1 — ЗАПУСК І ПЕРЕРИВАННЯ | thread_id='{persist_tid}'")
    print("#" * 84)

    with SqliteSaver.from_conn_string(str(DB_PATH)) as checkpointer:
        graph = build_mas_graph(checkpointer=checkpointer, enable_guardrails=True)
        for update in graph.stream(
            make_initial_mas_state(persist_query, session_id=persist_tid),
            config=persist_cfg,
            stream_mode="updates",
        ):
            if "billing_replanner" in update:
                snap = graph.get_state(persist_cfg)
                if not snap.values.get("completed", False) and snap.values.get("current_step", 0) >= 1:
                    print(
                        f"\n[!!!] СИМУЛЯЦІЯ ЗУПИНКИ після кроку "
                        f"{snap.values['current_step']}/{len(snap.values['plan'])}."
                    )
                    break

    print("\n" + "#" * 84)
    print(f"PERSISTENCE DEMO: ФАЗА 2 — ВІДНОВЛЕННЯ З ДИСКА | thread_id='{persist_tid}'")
    print("#" * 84)

    with SqliteSaver.from_conn_string(str(DB_PATH)) as checkpointer:
        graph = build_mas_graph(checkpointer=checkpointer, enable_guardrails=True)
        resumed_state = graph.invoke(None, config=persist_cfg)
        print("\n" + "-" * 84)
        print("ФІНАЛЬНА ВІДПОВІДЬ ПІСЛЯ ВІДНОВЛЕННЯ:")
        print(extract_text(resumed_state["messages"][-1].content))
        print("-" * 84)

        logger.extend_from_state(resumed_state.get("trajectory", []), thread_id=persist_tid)
        summary_rows.append(
            {
                "thread_id": persist_tid,
                "agent": f"{resumed_state['current_agent']} (pause->resume)",
                "steps": len(resumed_state.get("trajectory", [])),
                "completed": resumed_state.get("completed", False),
            }
        )

    saved_path = logger.save()
    print("\n" + "=" * 84)
    print("ПІДСУМОК БАЗОВОГО MAS")
    print("=" * 84)
    for row in summary_rows:
        print(
            f"  * {row['thread_id']:<20} | agent={row['agent']:<28} | "
            f"кроків: {row['steps']:<2} | completed={row['completed']}"
        )
    print(f"  JSON траєкторія: {saved_path} (записів: {len(logger.steps)})")
    print("=" * 84)


def run_mcp_integration_demo(reset_db: bool = True) -> None:
    """Демонстрація Завдання 3: інтеграція MCP-сервера у LangGraph MAS."""
    import mcp_server

    mcp_server.reset_mcp_store()
    mcp_threads = ["mas-mcp-1", "mas-mcp-2", "mas-mcp-3"]
    if reset_db:
        _clear_threads(DB_PATH, mcp_threads)

    mcp_tools_map = load_mcp_tools(include_risky=False)
    print(f"[MCP] Підключено безпечні MCP-tools ({len(mcp_tools_map)}): {list(mcp_tools_map.keys())}")

    tech_with_mcp = [
        *DEFAULT_TECH_TRACKER_TOOLS,
        mcp_tools_map["log_workout_session"],
        mcp_tools_map["get_weekly_fitness_summary"],
        mcp_tools_map["calculate_heart_rate_zones"],
    ]
    billing_with_mcp = [
        *DEFAULT_BILLING_PLANNER_TOOLS,
        mcp_tools_map["create_weekly_workout_plan"],
        mcp_tools_map["get_weekly_fitness_summary"],
    ]
    researcher_with_mcp = [
        *DEFAULT_RESEARCHER_TOOLS,
        mcp_tools_map["calculate_heart_rate_zones"],
    ]

    logger = TrajectoryLogger(TRAJECTORY_PATH)
    if TRAJECTORY_PATH.exists():
        try:
            existing = json.loads(TRAJECTORY_PATH.read_text(encoding="utf-8"))
            if isinstance(existing, list):
                logger.steps = [
                    s for s in existing if not str(s.get("thread_id", "")).startswith("mas-mcp-")
                ]
        except Exception:
            pass

    mcp_scenarios = [
        (
            "MCP ЗАПИТ 1 (tech -> log_workout_session + get_weekly_fitness_summary)",
            "mas-mcp-1",
            "Запиши моє щойно завершене тренування: їзда на велосипеді (cycling), "
            "50 хвилин, середня інтенсивність, моя вага 76 кг. Після цього покажи оновлену "
            "тижневу статистику фітнес-трекера при цілі 200 хвилин на тиждень.",
        ),
        (
            "MCP ЗАПИТ 2 (tech -> calculate_heart_rate_zones)",
            "mas-mcp-2",
            "Мені 29 років, мій ранковий пульс спокою 56 ударів за хвилину. "
            "Розрахуй мої персональні 5 пульсових зон для кардіо.",
        ),
        (
            "MCP ЗАПИТ 3 (billing -> check_recovery_status + create_weekly_workout_plan)",
            "mas-mcp-3",
            "Я сплю по 7.5 годин і маю легку крепатуру 3 з 10. Спочатку оціни мій статус "
            "відновлення, а потім склади структурований тижневий план тренувань на витривалість "
            "(endurance) на 4 дні для середнього рівня (intermediate).",
        ),
    ]

    with SqliteSaver.from_conn_string(str(DB_PATH)) as checkpointer:
        graph = build_mas_graph(
            checkpointer=checkpointer,
            billing_tools=billing_with_mcp,
            tech_tools=tech_with_mcp,
            researcher_tools=researcher_with_mcp,
            enable_guardrails=True,
        )
        for title, tid, query in mcp_scenarios:
            print(f"\n=== {title} ({tid}) ===")
            final_state = graph.invoke(
                make_initial_mas_state(query, session_id=tid),
                config=make_thread_config(tid),
            )
            print(extract_text(final_state["messages"][-1].content))
            logger.extend_from_state(final_state.get("trajectory", []), thread_id=tid)

    saved_path = logger.save()
    print(f"\nОновлено траєкторію: {saved_path} (записів: {len(logger.steps)})")


def main() -> None:
    parser = argparse.ArgumentParser(description="LangGraph MAS із MCP, Guardrails та Handoff.")
    parser.add_argument("--mcp", action="store_true", help="Запустити MCP-інтеграцію.")
    parser.add_argument("--all", action="store_true", help="Запустити базовий MAS + MCP.")
    parser.add_argument("--no-reset", action="store_true", help="Не очищати чекпоінти.")
    args = parser.parse_args()

    reset = not args.no_reset
    if args.all:
        run_mas_demo(reset_db=reset)
        run_mcp_integration_demo(reset_db=reset)
    elif args.mcp:
        run_mcp_integration_demo(reset_db=reset)
    else:
        run_mas_demo(reset_db=reset)


if __name__ == "__main__":
    main()