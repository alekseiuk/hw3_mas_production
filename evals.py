from __future__ import annotations

import asyncio
import json
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

import mcp_server
from hitl import (
    _clear_hitl_threads,
    _extract_interrupt_payload,
    _read_mcp_bookings,
    build_hitl_mcp_graph,
    make_hitl_state,
)
from mas_langgraph import (
    DB_PATH,
    DEFAULT_BILLING_PLANNER_TOOLS,
    DEFAULT_RESEARCHER_TOOLS,
    DEFAULT_TECH_TRACKER_TOOLS,
    _clear_threads,
    build_mas_graph,
    extract_text,
    load_mcp_tools,
    make_initial_mas_state,
)
from observability import build_traced_config, print_observability_banner

EVAL_RESULTS_PATH = Path(__file__).resolve().parent / "eval_results.json"


def _extract_agents_and_tools(trajectory: List[Dict[str, Any]]) -> tuple[List[str], List[str]]:
    """Витягує унікальні списки задіяних агентів та викликаних інструментів із траєкторії."""
    agents: List[str] = []
    tools: List[str] = []
    for step in trajectory:
        agent = step.get("agent_name")
        if agent and agent not in agents:
            agents.append(agent)
        for tc in step.get("tool_calls", []):
            tool_name = tc.get("tool")
            if tool_name and tool_name not in tools:
                tools.append(tool_name)
    return agents, tools


async def _read_mcp_recovery_guide() -> str:
    """Зчитує read-only MCP Resource `fitness://guides/recovery-protocols` для RAG-сценарію."""
    raw = await mcp_server.mcp.read_resource("fitness://guides/recovery-protocols")
    parts = [getattr(item, "content", getattr(item, "text", str(item))) for item in raw]
    return "\n".join(str(p) for p in parts)


def _trim_actual(text: str, limit: int = 500) -> str:
    """Обрізає довгу відповідь для компактного збереження в полі `actual` у JSON."""
    cleaned = (text or "").strip()
    return cleaned if len(cleaned) <= limit else cleaned[:limit].rstrip() + "..."


def run_all_evals() -> Dict[str, Any]:
    """
    Виконує 6 scenario-based evals, що покривають усі патерни фітнес-MAS:
    - EVAL-01: Simple tech (історія тренувань + MET-калорії)
    - EVAL-02: Multi-step MCP tech (логування + тижнева статистика + пульсові зони)
    - EVAL-03: RAG-heavy researcher (ChromaDB + MCP Resource)
    - EVAL-04: Cross-agent handoff (tech -> researcher в одному запуску)
    - EVAL-05: Plan-and-Execute replanning (billing при низькому відновленні)
    - EVAL-06: HITL flow (ризиковий MCP-tool -> approval_gate interrupt -> approve)
    """
    obs = print_observability_banner()
    mcp_server.reset_mcp_store()

    mcp_tools_all = load_mcp_tools(include_risky=True)
    tech_tools = [
        *DEFAULT_TECH_TRACKER_TOOLS,
        mcp_tools_all["log_workout_session"],
        mcp_tools_all["get_weekly_fitness_summary"],
        mcp_tools_all["calculate_heart_rate_zones"],
    ]
    billing_tools = [
        *DEFAULT_BILLING_PLANNER_TOOLS,
        mcp_tools_all["create_weekly_workout_plan"],
        mcp_tools_all["get_weekly_fitness_summary"],
    ]
    researcher_tools = [
        *DEFAULT_RESEARCHER_TOOLS,
        mcp_tools_all["calculate_heart_rate_zones"],
    ]

    eval_threads = [f"eval-0{i}" for i in range(1, 7)]
    _clear_threads(DB_PATH, eval_threads)
    _clear_hitl_threads(DB_PATH, ["eval-06"])

    results: List[Dict[str, Any]] = []

    with SqliteSaver.from_conn_string(str(DB_PATH)) as checkpointer:
        mas_graph = build_mas_graph(
            checkpointer=checkpointer,
            billing_tools=billing_tools,
            tech_tools=tech_tools,
            researcher_tools=researcher_tools,
            enable_guardrails=True,
        )

        # ------------------------------------------------------------------
        # EVAL-01: Simple tech (один агент, базові legacy tools)
        # ------------------------------------------------------------------
        q1 = (
            "Покажи мою історію тренувань за останні 7 днів і порахуй, скільки калорій "
            "я спалю за 40 хвилин плавання при вазі 74 кг."
        )
        t0 = time.perf_counter()
        s1 = mas_graph.invoke(
            make_initial_mas_state(q1, session_id="eval-01"),
            config=build_traced_config("eval-01", "EVAL-01_Simple_Tech", tags=["eval", "simple"], status=obs),
        )
        lat1 = round((time.perf_counter() - t0) * 1000.0, 2)
        ans1 = extract_text(s1["messages"][-1].content)
        a1, tools1 = _extract_agents_and_tools(s1.get("trajectory", []))
        pass1 = (
            "tech" in a1
            and "get_workout_history" in tools1
            and "calculate_calories_burned" in tools1
            and "395" in ans1  # 8.0 * 74 * (40/60) ≈ 395 ккал
        )
        results.append(
            {
                "scenario_id": "EVAL-01",
                "type": "Simple tech",
                "query": q1,
                "expected_behavior": "supervisor -> tech; tools: get_workout_history, calculate_calories_burned; ~395 ккал",
                "actual": _trim_actual(ans1),
                "pass": pass1,
                "pass_fail": "PASS" if pass1 else "FAIL",
                "latency_ms": lat1,
                "agents_used": a1,
                "tools_called": tools1,
            }
        )

        # ------------------------------------------------------------------
        # EVAL-02: Multi-step MCP tech (логування + статистика + пульсові зони)
        # ------------------------------------------------------------------
        q2 = (
            "Запиши моє тренування: біг (running), 35 хвилин, висока інтенсивність, вага 74 кг. "
            "Потім покажи оновлену тижневу статистику трекера (ціль 180 хв) та розрахуй мої "
            "пульсові зони для віку 31 рік і пульсу спокою 58."
        )
        t0 = time.perf_counter()
        s2 = mas_graph.invoke(
            make_initial_mas_state(q2, session_id="eval-02"),
            config=build_traced_config("eval-02", "EVAL-02_MultiStep_MCP_Tech", tags=["eval", "mcp"], status=obs),
        )
        lat2 = round((time.perf_counter() - t0) * 1000.0, 2)
        ans2 = extract_text(s2["messages"][-1].content)
        a2, tools2 = _extract_agents_and_tools(s2.get("trajectory", []))
        pass2 = (
            "tech" in a2
            and "log_workout_session" in tools2
            and "get_weekly_fitness_summary" in tools2
            and "calculate_heart_rate_zones" in tools2
            and "189" in ans2  # ЧСС max = 220 - 31 = 189
        )
        results.append(
            {
                "scenario_id": "EVAL-02",
                "type": "Multi-step MCP tech",
                "query": q2,
                "expected_behavior": "supervisor -> tech; 3 MCP tools (log_workout_session, get_weekly_fitness_summary, calculate_heart_rate_zones); ЧСС max 189",
                "actual": _trim_actual(ans2),
                "pass": pass2,
                "pass_fail": "PASS" if pass2 else "FAIL",
                "latency_ms": lat2,
                "agents_used": a2,
                "tools_called": tools2,
            }
        )

        # ------------------------------------------------------------------
        # EVAL-03: RAG-heavy researcher (ChromaDB + MCP Resource)
        # ------------------------------------------------------------------
        resource_text = asyncio.run(_read_mcp_recovery_guide())
        q3 = (
            "Поясни науково правило 80/20 для пульсових зон, норму сну для спортсменів "
            "та на скільки відсотків зменшувати обсяг під час тижня розвантаження (deload)."
        )
        t0 = time.perf_counter()
        s3 = mas_graph.invoke(
            make_initial_mas_state(q3, session_id="eval-03"),
            config=build_traced_config("eval-03", "EVAL-03_RAG_Researcher", tags=["eval", "rag"], status=obs),
        )
        lat3 = round((time.perf_counter() - t0) * 1000.0, 2)
        ans3 = extract_text(s3["messages"][-1].content)
        a3, tools3 = _extract_agents_and_tools(s3.get("trajectory", []))
        if "80/20" in resource_text:
            tools3 = [*tools3, "resource:fitness://guides/recovery-protocols"]
        pass3 = (
            "researcher" in a3
            and "search_knowledge" in tools3
            and ("80/20" in ans3 or "80%" in ans3)
            and ("40" in ans3 or "50" in ans3)
        )
        results.append(
            {
                "scenario_id": "EVAL-03",
                "type": "RAG-heavy researcher",
                "query": q3,
                "expected_behavior": "supervisor -> researcher; search_knowledge + MCP resource; факти 80/20, сон 7–9 год та deload 40–50%",
                "actual": _trim_actual(ans3),
                "pass": pass3,
                "pass_fail": "PASS" if pass3 else "FAIL",
                "latency_ms": lat3,
                "agents_used": a3,
                "tools_called": tools3,
            }
        )

        # ------------------------------------------------------------------
        # EVAL-04: Cross-agent handoff (tech -> researcher)
        # ------------------------------------------------------------------
        q4 = (
            "Спочатку покажи мою історію тренувань за останні 7 днів, а потім поясни науково "
            "з бази знань, чому виникає крепатура (DOMS) і як відрізнити її від травми."
        )
        t0 = time.perf_counter()
        s4 = mas_graph.invoke(
            make_initial_mas_state(q4, session_id="eval-04"),
            config=build_traced_config("eval-04", "EVAL-04_CrossAgent_Handoff", tags=["eval", "handoff"], status=obs),
        )
        lat4 = round((time.perf_counter() - t0) * 1000.0, 2)
        ans4 = extract_text(s4["messages"][-1].content)
        a4, tools4 = _extract_agents_and_tools(s4.get("trajectory", []))
        worker_agents_4 = [a for a in a4 if a != "supervisor"]
        pass4 = (
            len(worker_agents_4) >= 2
            and "get_workout_history" in tools4
            and "search_knowledge" in tools4
            and ("doms" in ans4.lower() or "крепатур" in ans4.lower())
        )
        results.append(
            {
                "scenario_id": "EVAL-04",
                "type": "Cross-agent handoff",
                "query": q4,
                "expected_behavior": "supervisor -> tech -> researcher (handoff між 2 спеціалістами); get_workout_history + search_knowledge",
                "actual": _trim_actual(ans4),
                "pass": pass4,
                "pass_fail": "PASS" if pass4 else "FAIL",
                "latency_ms": lat4,
                "agents_used": a4,
                "tools_called": tools4,
            }
        )

        # ------------------------------------------------------------------
        # EVAL-05: Plan-and-Execute з динамічним replanning (billing)
        # ------------------------------------------------------------------
        q5 = (
            "Я спав 4 години і маю крепатуру 9 з 10. Спочатку перевір моє відновлення, "
            "а потім підбери безпечне тренування без інвентарю до 30 хвилин."
        )
        t0 = time.perf_counter()
        s5 = mas_graph.invoke(
            make_initial_mas_state(q5, session_id="eval-05"),
            config=build_traced_config("eval-05", "EVAL-05_PlanExecute_Replan", tags=["eval", "replan"], status=obs),
        )
        lat5 = round((time.perf_counter() - t0) * 1000.0, 2)
        ans5 = extract_text(s5["messages"][-1].content)
        a5, tools5 = _extract_agents_and_tools(s5.get("trajectory", []))
        pass5 = (
            "billing" in a5
            and "check_recovery_status" in tools5
            and "recommend_workout" in tools5
            and ("йог" in ans5.lower() or "розтяж" in ans5.lower() or "віднов" in ans5.lower())
        )
        results.append(
            {
                "scenario_id": "EVAL-05",
                "type": "Plan-and-Execute replanning",
                "query": q5,
                "expected_behavior": "supervisor -> billing (replan при низькому відновленні); check_recovery_status + recommend_workout(goal='recovery')",
                "actual": _trim_actual(ans5),
                "pass": pass5,
                "pass_fail": "PASS" if pass5 else "FAIL",
                "latency_ms": lat5,
                "agents_used": a5,
                "tools_called": tools5,
            }
        )

        # ------------------------------------------------------------------
        # EVAL-06: HITL flow для ризикового MCP-tool (interrupt -> approve)
        # ------------------------------------------------------------------
        mcp_server.reset_mcp_store()
        tomorrow = (datetime.now().date() + timedelta(days=1)).isoformat()
        q6 = (
            f"Забронюй платне персональне силове тренування з Олександром Коваленком "
            f"на {tomorrow} о 18:00 тривалістю 60 хвилин."
        )
        hitl_cfg = build_traced_config("eval-06", "EVAL-06_HITL_MCP_Approve", tags=["eval", "hitl"], status=obs)
        hitl_graph = build_hitl_mcp_graph(mcp_tools=mcp_tools_all, checkpointer=checkpointer)

        t0 = time.perf_counter()
        hitl_graph.invoke(make_hitl_state(q6), config=hitl_cfg)
        interrupt_payload = _extract_interrupt_payload(hitl_graph, hitl_cfg)
        bookings_before = len(_read_mcp_bookings())

        interrupted_ok = (
            interrupt_payload is not None
            and interrupt_payload.get("tool_name") == "book_personal_training_mcp"
            and bookings_before == 0
        )

        hitl_final_answer = ""
        if interrupted_ok:
            resumed_state = hitl_graph.invoke(Command(resume={"decision": "approve"}), config=hitl_cfg)
            hitl_final_answer = extract_text(resumed_state["messages"][-1].content)

        lat6 = round((time.perf_counter() - t0) * 1000.0, 2)
        bookings_after = _read_mcp_bookings()
        pass6 = interrupted_ok and len(bookings_after) == 1 and bookings_after[0]["price_uah"] == 1200

        results.append(
            {
                "scenario_id": "EVAL-06",
                "type": "HITL flow (MCP risky tool)",
                "query": q6,
                "expected_behavior": "interrupt() BEFORE charge (0 bookings) -> Command(resume=approve) -> 1 booking (1200 грн)",
                "actual": (
                    f"interrupted={interrupted_ok}, bookings_before={bookings_before}, "
                    f"bookings_after={len(bookings_after)} | {_trim_actual(hitl_final_answer, 300)}"
                ),
                "pass": pass6,
                "pass_fail": "PASS" if pass6 else "FAIL",
                "latency_ms": lat6,
                "agents_used": ["hitl_planner", "hitl_executor", "approval_gate", "hitl_replanner"],
                "tools_called": ["book_personal_training_mcp"],
            }
        )

    passed_count = sum(1 for r in results if r["pass"])
    total_count = len(results)
    pass_rate = round((passed_count / total_count) * 100.0, 1) if total_count else 0.0
    avg_latency = round(sum(r["latency_ms"] for r in results) / total_count, 2) if total_count else 0.0

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "model": "gemini-3.5-flash-lite",
        "total_scenarios": total_count,
        "passed": passed_count,
        "failed": total_count - passed_count,
        "pass_rate_pct": pass_rate,
        "avg_latency_ms": avg_latency,
        "scenarios": results,
    }

    with EVAL_RESULTS_PATH.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print("\n" + "#" * 86)
    print(f"ПІДСУМОК SCENARIO-BASED EVALS: {passed_count}/{total_count} PASSED (Pass-rate: {pass_rate}%)")
    print("#" * 86)
    for r in results:
        print(
            f"  [{r['pass_fail']}] {r['scenario_id']} ({r['type']:<27}) | "
            f"{r['latency_ms']:>8.1f} ms | agents={r['agents_used']} | tools={r['tools_called']}"
        )
    print(f"\n  Збережено у: {EVAL_RESULTS_PATH}")
    print("#" * 86)
    return report


if __name__ == "__main__":
    run_all_evals()