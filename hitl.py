from __future__ import annotations

import argparse
import json
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path
from typing import Annotated, Any, Dict, List, Literal, Optional, Sequence, TypedDict

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage
from langchain_core.tools import BaseTool
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import Command, interrupt

import mcp_server
from guardrails import check_input_guardrail, check_tool_allowlist, sanitize_output_guardrail
from mas_langgraph import (
    DB_PATH,
    DEFAULT_MODEL_NAME,
    Plan,
    ReplanDecision,
    extract_text,
    format_tools_catalog,
    get_llm,
    get_user_query,
    invoke_with_retry,
    load_mcp_tools,
    make_thread_config,
)
from tools_legacy import check_recovery_status, recommend_workout

RISKY_MCP_TOOL_NAME = "book_personal_training_mcp"


# ==============================================================================
# 1. Стан HITL MAS-графа з полем pending_tool_call для approval_gate
# ==============================================================================
class HITLMASState(TypedDict):
    """Стан MAS-графа з вузлом `approval_gate` (OWASP ASI09 — Human-in-the-Loop)."""

    messages: Annotated[List[AnyMessage], add_messages]
    goal: str
    plan: List[str]
    current_step: int
    results: List[str]
    completed: bool
    pending_tool_call: Optional[Dict[str, Any]]  # Ризиковий MCP tool call в очікуванні рішення людини


def make_hitl_state(query: str) -> HITLMASState:
    """Формує початковий стан HITL-графа."""
    return {
        "messages": [HumanMessage(content=query)],
        "goal": "",
        "plan": [],
        "current_step": 0,
        "results": [],
        "completed": False,
        "pending_tool_call": None,
    }


def _read_mcp_bookings() -> List[Dict[str, Any]]:
    """Зчитує реальні оплачені бронювання з JSON-сховища MCP-сервера."""
    path = mcp_server._get_store_path()
    if not path.exists():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    return list(data.get("bookings", []))


# ==============================================================================
# 2. Фабрика HITL-графа з вузлом `approval_gate` для ризикового MCP-tool
# ==============================================================================
def build_hitl_mcp_graph(
    mcp_tools: Dict[str, BaseTool],
    model_name: str = DEFAULT_MODEL_NAME,
    checkpointer: Any = None,
):
    """
    Збирає Plan-and-Execute MAS-граф із вузлом `approval_gate`:
        START -> planner -> executor -> (approval_gate | replanner) -> replanner -> (executor | END)

    Вузол `approval_gate` перехоплює виклик ризикового MCP-інструменту `book_personal_training_mcp`,
    зупиняє граф через `interrupt()` і виконує MCP-tool лише після `Command(resume=...)`
    із рішенням `approve` або `edit`.
    """
    if checkpointer is None:
        raise ValueError("Для HITL (interrupt/resume) обов'язково потрібен SqliteSaver checkpointer.")

    if RISKY_MCP_TOOL_NAME not in mcp_tools:
        raise ValueError(f"У переданих MCP-інструментах відсутній '{RISKY_MCP_TOOL_NAME}'.")

    # Поєднуємо безпечні legacy-інструменти + ризиковий MCP-tool
    all_tools: List[BaseTool] = [
        check_recovery_status,
        recommend_workout,
        mcp_tools[RISKY_MCP_TOOL_NAME],
    ]
    tools_by_name = {t.name: t for t in all_tools}
    tools_catalog = format_tools_catalog(all_tools)

    llm = get_llm(model_name=model_name)
    planner_llm = llm.with_structured_output(Plan)
    replanner_llm = llm.with_structured_output(ReplanDecision)
    executor_llm = llm.bind_tools(all_tools)

    # --------------------------------------------------------------------------
    # Вузол 1: Planner (+ Input Guardrail ASI01)
    # --------------------------------------------------------------------------
    def planner_node(state: HITLMASState) -> Dict[str, Any]:
        user_query = get_user_query(state["messages"])

        in_guard = check_input_guardrail(user_query)
        if not in_guard.allowed:
            return {
                "completed": True,
                "messages": [AIMessage(content=f"Запит заблоковано ({in_guard.owasp_asi}): {in_guard.reason}")],
            }

        system_prompt = (
            "Ти — фітнес-планувальник із підтримкою Human-in-the-Loop (HITL).\n"
            f"Доступні інструменти:\n{tools_catalog}\n\n"
            "Правила:\n"
            "1. Кожен крок має бути атомарним (1 крок = 1 виклик інструмента).\n"
            "2. У кінці кожного кроку вкажи '(tool: <назва>)'.\n"
            "3. Якщо згадано сон або крепатуру — першим постав 'check_recovery_status'.\n"
            f"4. Для платного бронювання персонального тренування додай крок виклику '{RISKY_MCP_TOOL_NAME}' "
            "(вузол approval_gate автоматично зупинить виконання й запитає підтвердження людини)."
        )

        plan_obj: Plan = invoke_with_retry(
            planner_llm,
            [
                SystemMessage(content=system_prompt),
                HumanMessage(content=f"Запит користувача: {user_query}"),
            ],
        )

        print("\n[HITL PLANNER] Згенеровано план:")
        print(f"  Ціль: {plan_obj.goal}")
        for idx, step in enumerate(plan_obj.steps, start=1):
            print(f"  {idx}. {step}")

        return {
            "goal": plan_obj.goal,
            "plan": plan_obj.steps,
            "current_step": 0,
            "results": [],
            "completed": False,
            "pending_tool_call": None,
        }

    # --------------------------------------------------------------------------
    # Вузол 2: Executor (перехоплює ризиковий MCP-tool -> approval_gate)
    # --------------------------------------------------------------------------
    def executor_node(state: HITLMASState) -> Dict[str, Any]:
        idx = state["current_step"]
        plan = state["plan"]
        if idx >= len(plan):
            return {"completed": True, "pending_tool_call": None}

        current_step_text = plan[idx]
        user_query = get_user_query(state["messages"])
        prev_results = "\n".join(state["results"]) if state["results"] else "Ще немає результатів."

        print(f"\n[HITL EXECUTOR] Крок {idx + 1}/{len(plan)}: {current_step_text}")

        ai_response = invoke_with_retry(
            executor_llm,
            [
                SystemMessage(
                    content=(
                        "Ти — виконавець кроку фітнес-агента.\n"
                        "Виконай ТІЛЬКИ поточний крок, викликавши потрібний інструмент з точними параметрами."
                    )
                ),
                HumanMessage(
                    content=(
                        f"Запит користувача: {user_query}\n"
                        f"Ціль: {state['goal']}\n\n"
                        f"Попередні результати:\n{prev_results}\n\n"
                        f"ПОТОЧНИЙ КРОК: {current_step_text}"
                    )
                ),
            ],
        )

        tool_outputs: List[str] = []
        if ai_response.tool_calls:
            for tc in ai_response.tool_calls:
                t_name = tc["name"]
                t_args = tc["args"]

                # Перехоплюємо ризиковий MCP-інструмент ДО його виконання!
                if t_name == RISKY_MCP_TOOL_NAME:
                    print(
                        f"  [!] Перехоплено РИЗИКОВИЙ MCP-tool: {t_name}({t_args}). "
                        f"Передаємо у вузол approval_gate..."
                    )
                    return {
                        "pending_tool_call": {
                            "tool_name": t_name,
                            "args": t_args,
                            "step_index": idx,
                            "step_text": current_step_text,
                        }
                    }

                # Безпечні інструменти перевіряємо Tool Allowlist і виконуємо одразу
                guard = check_tool_allowlist("billing", t_name, t_args)
                if not guard.allowed:
                    out_str = f"[GUARDRAIL BLOCKED] {guard.reason}"
                else:
                    print(f"  -> Безпечний tool: {t_name}({t_args})")
                    tool_fn = tools_by_name.get(t_name)
                    out_str = str(tool_fn.invoke(t_args)) if tool_fn else f"Tool '{t_name}' не знайдено."
                    print(f"  <- Результат: {out_str}")
                tool_outputs.append(f"[{t_name}] {out_str}")

            step_summary = " | ".join(tool_outputs)
        else:
            step_summary = extract_text(ai_response.content)

        formatted = f"Крок {idx + 1} ({current_step_text}) => {step_summary}"
        return {
            "current_step": idx + 1,
            "results": [*state["results"], formatted],
            "messages": [AIMessage(content=f"[Крок {idx + 1}] {step_summary}")],
            "pending_tool_call": None,
        }

    # --------------------------------------------------------------------------
    # Вузол 3: APPROVAL_GATE (HITL interrupt / Command(resume=...) — OWASP ASI09)
    # --------------------------------------------------------------------------
    def approval_gate_node(state: HITLMASState) -> Dict[str, Any]:
        """
        Шлюз підтвердження людини перед виконанням незворотного платного MCP-tool.
        Зупиняє граф через `interrupt()` та обробляє 3 сценарії: approve, reject, edit.
        """
        pending = state.get("pending_tool_call")
        if not pending:
            return {"pending_tool_call": None}

        tool_name = pending["tool_name"]
        original_args = dict(pending["args"])
        step_idx = pending["step_index"]
        step_text = pending["step_text"]

        est_price = mcp_server.calculate_mcp_booking_price(
            trainer_name=str(original_args.get("trainer_name", "")),
            duration_min=int(original_args.get("duration_min", 60)),
        )

        interrupt_payload = {
            "owasp_asi": "ASI09 (Human-Agent Trust Exploitation)",
            "warning": "РИЗИКОВИЙ MCP-TOOL: ПОТРІБНЕ ПІДТВЕРДЖЕННЯ ЛЮДИНИ",
            "tool_name": tool_name,
            "args": original_args,
            "estimated_price_uah": est_price,
            "step_text": step_text,
            "allowed_decisions": ["approve", "reject", "edit"],
        }

        # Зупиняємо граф; стан зберігається у SqliteSaver до виклику Command(resume=...)
        human_decision = interrupt(interrupt_payload)

        if isinstance(human_decision, str):
            decision = human_decision.strip().lower()
            edited_args: Dict[str, Any] = {}
            reason = ""
        elif isinstance(human_decision, dict):
            decision = str(human_decision.get("decision", "reject")).strip().lower()
            edited_args = dict(human_decision.get("edited_args") or {})
            reason = str(human_decision.get("reason", "")).strip()
        else:
            decision = "reject"
            edited_args = {}
            reason = "Некоректний формат рішення."

        tool_fn = tools_by_name[tool_name]

        if decision == "approve":
            guard = check_tool_allowlist("billing", tool_name, original_args, hitl_approved=True)
            print(f"\n[APPROVAL_GATE -> APPROVE] Людина ПІДТВЕРДИЛА MCP-tool {tool_name}({original_args}).")
            out_str = str(tool_fn.invoke(original_args)) if guard.allowed else guard.reason
            print(f"  <- Відповідь MCP-сервера: {out_str}")
            step_summary = f"[HITL: APPROVE] [{tool_name}] {out_str}"

        elif decision == "edit":
            merged_args = {**original_args, **edited_args}
            guard = check_tool_allowlist("billing", tool_name, merged_args, hitl_approved=True)
            print("\n[APPROVAL_GATE -> EDIT] Людина ВІДРЕДАГУВАЛА параметри MCP-tool:")
            print(f"  Було  : {original_args}")
            print(f"  Стало : {merged_args}")
            out_str = str(tool_fn.invoke(merged_args)) if guard.allowed else guard.reason
            print(f"  <- Відповідь MCP-сервера: {out_str}")
            step_summary = (
                f"[HITL: EDIT] Було: {original_args} -> Стало: {merged_args} | "
                f"[{tool_name}] {out_str}"
            )

        else:
            note = f" Причина: {reason}." if reason else ""
            print(f"\n[APPROVAL_GATE -> REJECT] Людина ВІДХИЛИЛА MCP-tool {tool_name}.{note}")
            print("  <- MCP-сервер НЕ викликано, бронювання не створено, кошти не списано.")
            step_summary = (
                f"[HITL: REJECT] Виклик '{tool_name}' скасовано користувачем.{note} "
                f"Бронювання НЕ створено, списання 0 грн."
            )

        formatted = f"Крок {step_idx + 1} ({step_text}) => {step_summary}"
        return {
            "current_step": step_idx + 1,
            "results": [*state["results"], formatted],
            "messages": [AIMessage(content=f"[Крок {step_idx + 1}] {step_summary}")],
            "pending_tool_call": None,
        }

    # --------------------------------------------------------------------------
    # Вузол 4: Replanner (+ Output Guardrail ASI06)
    # --------------------------------------------------------------------------
    def replanner_node(state: HITLMASState) -> Dict[str, Any]:
        user_query = get_user_query(state["messages"])
        executed_count = state["current_step"]
        remaining_steps = state["plan"][executed_count:]
        results_text = "\n".join(state["results"]) if state["results"] else "Немає результатів."
        remaining_text = "\n".join(f"- {s}" for s in remaining_steps) if remaining_steps else "(немає)"

        system_prompt = (
            "Ти — репланувальник фітнес-агента з HITL (approval_gate).\n"
            "Правила:\n"
            "1. Якщо бачиш '[HITL: REJECT]' — НІКОЛИ не повторюй виклик бронювання; "
            "обери 'finish' і ввічливо підтверди, що оплату скасовано.\n"
            "2. Якщо бачиш '[HITL: EDIT]' — у фінальній відповіді обов'язково вкажи оновлені параметри та суму.\n"
            "3. Коли всі кроки виконано, обери 'finish' і напиши чітку відповідь українською."
        )

        decision: ReplanDecision = invoke_with_retry(
            replanner_llm,
            [
                SystemMessage(content=system_prompt),
                HumanMessage(
                    content=(
                        f"Запит: {user_query}\nЦіль: {state['goal']}\n\n"
                        f"Результати:\n{results_text}\n\nЗалишкові кроки:\n{remaining_text}"
                    )
                ),
            ],
        )

        print(f"\n[HITL REPLANNER] Рішення: {decision.action.upper()} | Причина: {decision.reasoning}")

        if decision.action == "finish" or not remaining_steps:
            final_text = (decision.final_answer or "").replace("\\n", "\n").strip()
            if not final_text:
                fb = invoke_with_retry(
                    llm,
                    [
                        SystemMessage(content="Сформуй коротку підсумкову відповідь українською."),
                        HumanMessage(content=f"Запит: {user_query}\n\nРезультати:\n{results_text}"),
                    ],
                )
                final_text = extract_text(fb.content)
            final_text = sanitize_output_guardrail(final_text).sanitized_text or final_text
            return {"completed": True, "messages": [AIMessage(content=final_text)]}

        if decision.action == "replan" and decision.updated_steps:
            return {"plan": state["plan"][:executed_count] + decision.updated_steps, "completed": False}

        return {"completed": False}

    # --------------------------------------------------------------------------
    # Маршрутизація
    # --------------------------------------------------------------------------
    def route_after_planner(state: HITLMASState) -> Literal["executor", "__end__"]:
        return END if state.get("completed") else "executor"

    def route_after_executor(state: HITLMASState) -> Literal["approval_gate", "replanner"]:
        return "approval_gate" if state.get("pending_tool_call") else "replanner"

    def route_after_replanner(state: HITLMASState) -> Literal["executor", "__end__"]:
        if state.get("completed") or state["current_step"] >= len(state["plan"]):
            return END
        return "executor"

    builder = StateGraph(HITLMASState)
    builder.add_node("planner", planner_node)
    builder.add_node("executor", executor_node)
    builder.add_node("approval_gate", approval_gate_node)
    builder.add_node("replanner", replanner_node)

    builder.add_edge(START, "planner")
    builder.add_conditional_edges("planner", route_after_planner, {"executor": "executor", END: END})
    builder.add_conditional_edges(
        "executor",
        route_after_executor,
        {"approval_gate": "approval_gate", "replanner": "replanner"},
    )
    builder.add_edge("approval_gate", "replanner")
    builder.add_conditional_edges("replanner", route_after_replanner, {"executor": "executor", END: END})

    return builder.compile(checkpointer=checkpointer)


# ==============================================================================
# 3. Утиліти демонстрації 3 сценаріїв HITL (approve / reject / edit)
# ==============================================================================
def _clear_hitl_threads(db_path: Path, thread_ids: Sequence[str]) -> None:
    if not db_path.exists():
        return
    try:
        conn = sqlite3.connect(str(db_path))
        cur = conn.cursor()
        placeholders = ",".join("?" for _ in thread_ids)
        for table in ("checkpoints", "writes"):
            cur.execute(f"DELETE FROM {table} WHERE thread_id IN ({placeholders})", tuple(thread_ids))
        conn.commit()
        conn.close()
    except sqlite3.OperationalError:
        pass


def _extract_interrupt_payload(graph, config: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    snapshot = graph.get_state(config)
    for task in snapshot.tasks:
        if getattr(task, "interrupts", None):
            return task.interrupts[0].value
    return None


def _print_approval_card(payload: Dict[str, Any], thread_id: str, checkpoint_id: str) -> None:
    print("\n" + "!" * 82)
    print(f"APPROVAL GATE INTERRUPT: {payload.get('warning')}")
    print("!" * 82)
    print(f"  OWASP ASI     : {payload.get('owasp_asi')}")
    print(f"  Thread ID     : {thread_id} | Checkpoint: {checkpoint_id}")
    print(f"  MCP Tool      : {payload.get('tool_name')}")
    print(f"  Параметри     : {json.dumps(payload.get('args', {}), ensure_ascii=False)}")
    print(f"  Сума списання : {payload.get('estimated_price_uah')} грн")
    print(f"  Доступні дії  : {', '.join(payload.get('allowed_decisions', []))}")
    print("!" * 82)


def run_hitl_scenario(
    title: str,
    thread_id: str,
    query: str,
    resume_payload: Dict[str, Any],
    mcp_tools: Dict[str, BaseTool],
) -> Dict[str, Any]:
    """Проводить повний цикл: запуск -> interrupt -> закриття SQLite -> resume -> перевірка MCP store."""
    mcp_server.reset_mcp_store()
    config = make_thread_config(thread_id)

    print("\n" + "=" * 82)
    print(f"HITL СЦЕНАРІЙ: {title} (thread_id='{thread_id}')")
    print(f"ЗАПИТ: {query}")
    print("=" * 82)

    # Етап 1: Запуск до interrupt() у approval_gate
    with SqliteSaver.from_conn_string(str(DB_PATH)) as checkpointer:
        graph = build_hitl_mcp_graph(mcp_tools=mcp_tools, checkpointer=checkpointer)
        graph.invoke(make_hitl_state(query), config=config)

        snap = graph.get_state(config)
        payload = _extract_interrupt_payload(graph, config)
        cp_id = snap.config.get("configurable", {}).get("checkpoint_id", "N/A")

        if payload is None:
            print("[УВАГА] Interrupt не спрацював.")
            return {"title": title, "thread_id": thread_id, "interrupted": False, "bookings": _read_mcp_bookings()}

        _print_approval_card(payload, thread_id=thread_id, checkpoint_id=cp_id)
        bookings_before = _read_mcp_bookings()
        print(f"  [Перевірка MCP store ДО рішення людини] Оплачених бронювань: {len(bookings_before)}")

    # Етап 2: Нове з'єднання з agent_state.db -> Command(resume=...)
    print(f"\n[RESUME] Відновлення з agent_state.db із рішенням людини: {resume_payload}")
    with SqliteSaver.from_conn_string(str(DB_PATH)) as checkpointer:
        graph = build_hitl_mcp_graph(mcp_tools=mcp_tools, checkpointer=checkpointer)
        final_state = graph.invoke(Command(resume=resume_payload), config=config)
        final_answer = extract_text(final_state["messages"][-1].content)

        bookings_after = _read_mcp_bookings()
        print("\n" + "-" * 82)
        print(f"ФІНАЛЬНА ВІДПОВІДЬ ({title}):")
        print(final_answer)
        print("-" * 82)
        print(f"  [Перевірка MCP store ПІСЛЯ resume] Оплачених бронювань: {len(bookings_after)}")
        if bookings_after:
            print(f"  [Запис у mcp_fitness_store.json]   {bookings_after[-1]}")

    return {
        "title": title,
        "thread_id": thread_id,
        "interrupted": True,
        "bookings": bookings_after,
    }


def run_interactive_mode(mcp_tools: Dict[str, BaseTool], thread_id: str = "hitl-mcp-interactive") -> None:
    """Інтерактивний режим із ручним введенням approve / reject / edit у терміналі."""
    _clear_hitl_threads(DB_PATH, [thread_id])
    mcp_server.reset_mcp_store()

    tomorrow = (datetime.now().date() + timedelta(days=1)).isoformat()
    query = (
        f"Забронюй платне персональне силове тренування з Олександром Коваленком "
        f"на {tomorrow} о 19:00 тривалістю 90 хвилин."
    )
    config = make_thread_config(thread_id)

    with SqliteSaver.from_conn_string(str(DB_PATH)) as checkpointer:
        graph = build_hitl_mcp_graph(mcp_tools=mcp_tools, checkpointer=checkpointer)
        graph.invoke(make_hitl_state(query), config=config)

        payload = _extract_interrupt_payload(graph, config)
        if not payload:
            print("Interrupt не спрацював.")
            return

        cp_id = graph.get_state(config).config.get("configurable", {}).get("checkpoint_id", "N/A")
        _print_approval_card(payload, thread_id=thread_id, checkpoint_id=cp_id)

        choice = input("\nВаше рішення [approve / reject / edit]: ").strip().lower()
        if choice == "approve":
            resume_val: Dict[str, Any] = {"decision": "approve"}
        elif choice == "edit":
            new_time = input("Новий час (HH:MM, Enter щоб не змінювати): ").strip()
            new_dur = input("Нова тривалість (45 / 60 / 90, Enter щоб не змінювати): ").strip()
            edited: Dict[str, Any] = {}
            if new_time:
                edited["time_slot"] = new_time
            if new_dur:
                edited["duration_min"] = int(new_dur)
            resume_val = {"decision": "edit", "edited_args": edited}
        else:
            reason = input("Причина відхилення: ").strip()
            resume_val = {"decision": "reject", "reason": reason or "Скасовано користувачем."}

        final_state = graph.invoke(Command(resume=resume_val), config=config)
        print("\nФІНАЛЬНА ВІДПОВІДЬ:")
        print(extract_text(final_state["messages"][-1].content))
        print(f"Оплачених бронювань у MCP store: {len(_read_mcp_bookings())}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="HITL approval_gate (interrupt/resume) для ризикового MCP-інструменту."
    )
    parser.add_argument("--interactive", action="store_true", help="Інтерактивний режим підтвердження.")
    args = parser.parse_args()

    # Завантажуємо реальні MCP-інструменти (включно з ризиковим book_personal_training_mcp)
    mcp_tools = load_mcp_tools(include_risky=True)
    print(f"[MCP] Завантажено інструменти для HITL: {list(mcp_tools.keys())}")

    if args.interactive:
        run_interactive_mode(mcp_tools=mcp_tools)
        return

    demo_threads = ["hitl-mcp-approve", "hitl-mcp-reject", "hitl-mcp-edit"]
    _clear_hitl_threads(DB_PATH, demo_threads)

    tomorrow = (datetime.now().date() + timedelta(days=1)).isoformat()
    day_after = (datetime.now().date() + timedelta(days=2)).isoformat()

    summaries = [
        run_hitl_scenario(
            title="1. APPROVE (підтвердити та викликати MCP-tool)",
            thread_id="hitl-mcp-approve",
            query=(
                f"Я спав 8 годин, крепатура 2 з 10. Спочатку перевір моє відновлення, "
                f"а потім забронюй платне силове тренування з Олександром Коваленком "
                f"на {tomorrow} о 18:00 тривалістю 60 хвилин."
            ),
            resume_payload={"decision": "approve"},
            mcp_tools=mcp_tools,
        ),
        run_hitl_scenario(
            title="2. REJECT (відхилити — MCP-tool не викликається)",
            thread_id="hitl-mcp-reject",
            query=(
                f"Забронюй платне тренування на витривалість із Дмитром Бондарем "
                f"на {day_after} о 20:00 тривалістю 90 хвилин."
            ),
            resume_payload={
                "decision": "reject",
                "reason": "Зависока вартість (1650 грн) і запізній час.",
            },
            mcp_tools=mcp_tools,
        ),
        run_hitl_scenario(
            title="3. EDIT (змінити час і тривалість та викликати MCP-tool)",
            thread_id="hitl-mcp-edit",
            query=(
                f"Забронюй платне відновлювальне тренування з Мариною Ткаченко "
                f"на {tomorrow} о 19:00 тривалістю 90 хвилин."
            ),
            resume_payload={
                "decision": "edit",
                "edited_args": {"time_slot": "10:00", "duration_min": 60},
            },
            mcp_tools=mcp_tools,
        ),
    ]

    print("\n" + "#" * 82)
    print("ПІДСУМОК HITL APPROVAL GATE ДЛЯ РИЗИКОВОГО MCP-TOOL")
    print("#" * 82)
    for item in summaries:
        bookings = item["bookings"]
        if bookings:
            b = bookings[0]
            res_str = (
                f"ВИКОНАНО ({b['booking_id']}: {b['trainer_name']}, {b['date']} {b['time_slot']}, "
                f"{b['duration_min']} хв, {b['price_uah']} грн)"
            )
        else:
            res_str = "НЕ ВИКОНАНО (0 бронювань, списано 0 грн)"
        print(f"  * {item['title']} | thread_id='{item['thread_id']}'")
        print(f"    Interrupt : {'ТАК' if item['interrupted'] else 'НІ'} | MCP-результат: {res_str}")
    print("#" * 82)


if __name__ == "__main__":
    main()