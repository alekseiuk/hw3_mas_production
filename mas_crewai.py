from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Type

# Вимикаємо телеметрію CrewAI для чистого логування
os.environ.setdefault("CREWAI_DISABLE_TELEMETRY", "true")
os.environ.setdefault("OTEL_SDK_DISABLED", "true")

from crewai import Agent, Crew, LLM, Process, Task
from crewai.tools import BaseTool as CrewBaseTool
from dotenv import load_dotenv
from langchain_core.callbacks import BaseCallbackHandler
from pydantic import BaseModel

import mcp_server
from guardrails import check_input_guardrail, sanitize_output_guardrail
from tools_legacy import (
    CaloriesInput,
    RecommendWorkoutInput,
    RecoveryInput,
    SearchKnowledgeInput,
    WorkoutHistoryInput,
    calculate_calories_burned,
    check_recovery_status,
    get_knowledge_collection,
    get_workout_history,
    recommend_workout,
    search_knowledge,
)

# Імпорт нативного MCPServerStdio для параметра `mcps=[...]` у CrewAI
try:
    from crewai.mcp import MCPServerStdio
    from crewai.mcp.filters import create_static_tool_filter

    HAS_CREWAI_NATIVE_MCP = True
except ImportError:
    MCPServerStdio = None  # type: ignore
    create_static_tool_filter = None  # type: ignore
    HAS_CREWAI_NATIVE_MCP = False

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
MCP_SERVER_PATH = BASE_DIR / "mcp_server.py"
COMPARISON_RESULTS_PATH = BASE_DIR / "comparison_results.json"
DEFAULT_MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")


# ==============================================================================
# 1. Налаштування Gemini LLM для CrewAI
# ==============================================================================
def get_crewai_llm(model_name: str = DEFAULT_MODEL_NAME) -> LLM:
    """Створює інстанс Gemini LLM (`gemini/gemini-3.5-flash-lite`) для CrewAI."""
    api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "Не знайдено API-ключ Gemini. Додайте GOOGLE_API_KEY або GEMINI_API_KEY у .env."
        )
    full_model = model_name if model_name.startswith("gemini/") else f"gemini/{model_name}"
    return LLM(model=full_model, api_key=api_key)


# ==============================================================================
# 2. Перевикористання Pydantic-схем із ДЗ1/ДЗ2 (`tools_legacy.py`) у CrewAI BaseTool
# ==============================================================================
class WorkoutHistoryCrewTool(CrewBaseTool):
    name: str = "get_workout_history"
    description: str = (
        "Повертає історію тренувань користувача за останні N днів (1..90). "
        "Використовуй для аналізу недавньої активності та підрахунку спалених калорій."
    )
    args_schema: Type[BaseModel] = WorkoutHistoryInput

    def _run(self, days: int = 7) -> str:
        return str(get_workout_history.invoke({"days": days}))


class CaloriesBurnedCrewTool(CrewBaseTool):
    name: str = "calculate_calories_burned"
    description: str = (
        "Розраховує орієнтовні спалені калорії за формулою MET "
        "(running, cycling, swimming, strength, yoga, walking)."
    )
    args_schema: Type[BaseModel] = CaloriesInput

    def _run(self, activity: str, duration_min: int, weight_kg: float) -> str:
        return str(
            calculate_calories_burned.invoke(
                {
                    "activity": activity,
                    "duration_min": duration_min,
                    "weight_kg": weight_kg,
                }
            )
        )


class RecoveryStatusCrewTool(CrewBaseTool):
    name: str = "check_recovery_status"
    description: str = (
        "Оцінює рівень відновлення організму на основі годин сну (0..16) та крепатури (1..10). "
        "Повертає допустиму інтенсивність (recovery / low / medium / high)."
    )
    args_schema: Type[BaseModel] = RecoveryInput

    def _run(self, sleep_hours: float, muscle_soreness: int) -> str:
        return str(
            check_recovery_status.invoke(
                {"sleep_hours": sleep_hours, "muscle_soreness": muscle_soreness}
            )
        )


class RecommendWorkoutCrewTool(CrewBaseTool):
    name: str = "recommend_workout"
    description: str = (
        "Підбирає тренування з каталогу за ціллю (strength/endurance/fat_loss/recovery), "
        "доступним часом (15..120 хв) та інвентарем (none/dumbbells/gym/pool)."
    )
    args_schema: Type[BaseModel] = RecommendWorkoutInput

    def _run(self, goal: str, available_minutes: int, equipment: str = "none") -> str:
        return str(
            recommend_workout.invoke(
                {
                    "goal": goal,
                    "available_minutes": available_minutes,
                    "equipment": equipment,
                }
            )
        )


class SearchKnowledgeCrewTool(CrewBaseTool):
    name: str = "search_knowledge"
    description: str = (
        "Шукає наукову й методичну інформацію в persistent-базі знань ChromaDB (RAG): "
        "пульсові зони, правило 80/20, deload, сон, прогресивне перевантаження, білки, DOMS."
    )
    args_schema: Type[BaseModel] = SearchKnowledgeInput

    def _run(self, query: str) -> str:
        return str(search_knowledge.invoke({"query": query}))


# ==============================================================================
# 3. Нативне підключення локального MCP-сервера через `MCPServerStdio` (`mcps=...`)
# ==============================================================================
def build_mcp_stdio_config(allowed_tools: List[str]) -> Optional[Any]:
    """
    Конфігурує підключення до `mcp_server.py` через CrewAI `MCPServerStdio`
    з білим списком дозволених інструментів (принцип найменших привілеїв OWASP ASI03).
    """
    if not HAS_CREWAI_NATIVE_MCP or MCPServerStdio is None:
        return None

    kwargs: Dict[str, Any] = {
        "command": sys.executable,
        "args": [str(MCP_SERVER_PATH)],
        "cache_tools_list": True,
    }
    if create_static_tool_filter is not None:
        kwargs["tool_filter"] = create_static_tool_filter(allowed_tool_names=allowed_tools)

    try:
        return MCPServerStdio(**kwargs)
    except TypeError:
        # Сумісність із версіями CrewAI без параметра cache_tools_list або tool_filter
        return MCPServerStdio(command=sys.executable, args=[str(MCP_SERVER_PATH)])


# ==============================================================================
# 4. Побудова тих самих 4 агентів, що у `mas_langgraph.py`
# ==============================================================================
def build_crewai_agents(llm: LLM) -> List[Agent]:
    """
    Створює 4 спеціалізованих агентів із тими самими ролями та обов'язками,
    що й у LangGraph (`tech`, `billing`, `researcher`, `general`).
    """
    tech_mcp = build_mcp_stdio_config(
        ["log_workout_session", "get_weekly_fitness_summary", "calculate_heart_rate_zones"]
    )
    billing_mcp = build_mcp_stdio_config(
        ["create_weekly_workout_plan", "get_weekly_fitness_summary"]
    )
    researcher_mcp = build_mcp_stdio_config(["calculate_heart_rate_zones"])

    tech_agent = Agent(
        role="Технічний аналітик фітнес-трекера (tech)",
        goal=(
            "Перевіряти історію тренувань, записувати нові сесії у трекер, рахувати калорії, "
            "тижневу статистику та персональні пульсові зони."
        ),
        backstory=(
            "Ти — точний аналітик даних фітнес-трекера. Ти завжди викликаєш відповідні інструменти "
            "(як локальні Pydantic tools, так і MCP-сервер) і ніколи не вигадуєш цифри."
        ),
        tools=[
            WorkoutHistoryCrewTool(),
            CaloriesBurnedCrewTool(),
            RecoveryStatusCrewTool(),
        ],
        mcps=[tech_mcp] if tech_mcp is not None else [],
        llm=llm,
        allow_delegation=False,
        verbose=True,
    )

    billing_planner_agent = Agent(
        role="Планувальник тренувань і програм (billing)",
        goal=(
            "Оцінювати відновлення атлета (сон/крепатура), підбирати безпечні тренування "
            "з каталогу та складати структуровані тижневі плани тренувань."
        ),
        backstory=(
            "Ти — сертифікований тренер-планувальник. Якщо сон < 5.5 год або крепатура >= 8/10, "
            "ти обов'язково переводиш план на відновлювальний режим (goal='recovery') через recommend_workout."
        ),
        tools=[
            RecoveryStatusCrewTool(),
            RecommendWorkoutCrewTool(),
            CaloriesBurnedCrewTool(),
            WorkoutHistoryCrewTool(),
        ],
        mcps=[billing_mcp] if billing_mcp is not None else [],
        llm=llm,
        allow_delegation=False,
        verbose=True,
    )

    researcher_agent = Agent(
        role="Науковий спортивний дослідник (researcher)",
        goal=(
            "Шукати перевірені факти у базі знань ChromaDB та надавати науково обґрунтовані "
            "відповіді щодо пульсових зон 80/20, deload, сну, DOMS і спортивного харчування."
        ),
        backstory=(
            "Ти — спортивний фізіолог (Agentic RAG). Перед відповіддю ти завжди звертаєшся "
            "до інструмента `search_knowledge`, щоб спиратися на наукову базу знань."
        ),
        tools=[
            SearchKnowledgeCrewTool(),
            RecoveryStatusCrewTool(),
        ],
        mcps=[researcher_mcp] if researcher_mcp is not None else [],
        llm=llm,
        allow_delegation=False,
        verbose=True,
    )

    general_agent = Agent(
        role="Загальний фітнес-асистент (general)",
        goal="Відповідати на привітання, пояснювати можливості платформи та загальні питання.",
        backstory="Ти — ввічливий і лаконічний помічник фітнес-платформи.",
        tools=[],
        llm=llm,
        allow_delegation=False,
        verbose=True,
    )

    return [tech_agent, billing_planner_agent, researcher_agent, general_agent]


def _extract_crewai_tokens(crew_output: Any) -> Dict[str, int]:
    """Дістає реальну статистику токенів із результату `crew.kickoff()`."""
    usage = getattr(crew_output, "token_usage", None)
    if usage is None:
        return {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    if isinstance(usage, dict):
        p = int(usage.get("prompt_tokens", 0))
        c = int(usage.get("completion_tokens", 0))
        t = int(usage.get("total_tokens", p + c))
        return {"prompt_tokens": p, "completion_tokens": c, "total_tokens": t}
    p = int(getattr(usage, "prompt_tokens", 0) or 0)
    c = int(getattr(usage, "completion_tokens", 0) or 0)
    t = int(getattr(usage, "total_tokens", p + c) or (p + c))
    return {"prompt_tokens": p, "completion_tokens": c, "total_tokens": t}


def run_crewai_query(query: str, agents: List[Agent], llm: LLM) -> Dict[str, Any]:
    """Запускає один запит через ієрархічний CrewAI (`Process.hierarchical`) із guardrails."""
    started = time.perf_counter()

    in_guard = check_input_guardrail(query)
    if not in_guard.allowed:
        return {
            "query": query,
            "blocked": True,
            "answer": f"Запит заблоковано ({in_guard.owasp_asi}): {in_guard.reason}",
            "latency_ms": round((time.perf_counter() - started) * 1000.0, 2),
            "tokens": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        }

    task = Task(
        description=(
            "Опрацюй запит користувача українською мовою, делегувавши роботу відповідному "
            "спеціалісту (tech / billing / researcher / general) та обов'язково викликавши "
            "необхідні інструменти:\n\n"
            f"ЗАПИТ КОРИСТУВАЧА: {query}"
        ),
        expected_output=(
            "Повна, структурована відповідь українською мовою з точними даними, цифрами "
            "з інструментів або науковими протоколами з бази знань."
        ),
    )

    crew = Crew(
        agents=agents,
        tasks=[task],
        process=Process.hierarchical,
        manager_llm=llm,
        verbose=True,
    )

    crew_output = crew.kickoff()
    raw_text = str(crew_output)
    out_guard = sanitize_output_guardrail(raw_text)
    final_answer = out_guard.sanitized_text or raw_text

    latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
    tokens = _extract_crewai_tokens(crew_output)

    return {
        "query": query,
        "blocked": False,
        "answer": final_answer,
        "latency_ms": latency_ms,
        "tokens": tokens,
    }


# ==============================================================================
# 5. Callback для точного підрахунку токенів у LangGraph (для чесного порівняння)
# ==============================================================================
class LangGraphTokenCounter(BaseCallbackHandler):
    """Збирає реальні input/output/total токени Gemini під час виконання LangGraph."""

    def __init__(self) -> None:
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.total_tokens = 0

    def on_llm_end(self, response: Any, **kwargs: Any) -> None:
        for gen_list in getattr(response, "generations", []):
            for gen in gen_list:
                msg = getattr(gen, "message", None)
                meta = getattr(msg, "usage_metadata", None) if msg is not None else None
                if isinstance(meta, dict):
                    inp = int(meta.get("input_tokens", 0) or 0)
                    out = int(meta.get("output_tokens", 0) or 0)
                    tot = int(meta.get("total_tokens", inp + out) or (inp + out))
                    self.prompt_tokens += inp
                    self.completion_tokens += out
                    self.total_tokens += tot

    def as_dict(self) -> Dict[str, int]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
        }


def _count_loc(filepath: Path) -> Dict[str, int]:
    """Рахує загальну кількість рядків і непорожніх рядків коду (без коментарів) у файлі."""
    lines = filepath.read_text(encoding="utf-8").splitlines()
    code_lines = [
        ln for ln in lines if ln.strip() and not ln.strip().startswith("#")
    ]
    return {"total_lines": len(lines), "code_lines": len(code_lines)}


# ==============================================================================
# 6. Одинакові 4 запити для порівняння LangGraph vs CrewAI
# ==============================================================================
BENCHMARK_QUERIES: List[Dict[str, str]] = [
    {
        "id": "CMP-01",
        "type": "Tech + MCP (логування + статистика)",
        "query": (
            "Запиши моє щойно завершене тренування у трекер: cycling, 45 хвилин, "
            "середня інтенсивність, вага 75 кг. Потім покажи оновлену тижневу статистику "
            "фітнес-трекера при цілі 180 хвилин."
        ),
    },
    {
        "id": "CMP-02",
        "type": "Billing/Planner (відновлення + підбір)",
        "query": (
            "Я спав лише 4.5 години і маю сильну крепатуру 8 з 10. Спочатку перевір моє "
            "відновлення, а потім підбери безпечне тренування без інвентарю до 30 хвилин "
            "і порахуй калорії для цього тренування при вазі 75 кг."
        ),
    },
    {
        "id": "CMP-03",
        "type": "Researcher (Agentic RAG ChromaDB)",
        "query": (
            "Поясни науково за базою знань правило 80/20 для пульсових зон, "
            "протокол тижня розвантаження (deload) та добову норму білка на кг ваги."
        ),
    },
    {
        "id": "CMP-04",
        "type": "Tech + MCP (пульсові зони Карвонена)",
        "query": (
            "Мені 29 років, ранковий пульс спокою 56 ударів за хвилину. "
            "Розрахуй мої персональні 5 пульсових зон для кардіо."
        ),
    },
]


def run_comparison_benchmark(pause_sec: float = 4.0) -> Dict[str, Any]:
    """
    Запускає ОДНАКОВІ 4 запити у LangGraph та CrewAI, вимірює реальні
    метрики (LOC, latency_ms, токени) і зберігає результат у `comparison_results.json`.
    """
    from mas_langgraph import (
        DEFAULT_BILLING_PLANNER_TOOLS,
        DEFAULT_RESEARCHER_TOOLS,
        DEFAULT_TECH_TRACKER_TOOLS,
        build_mas_graph,
        extract_text,
        load_mcp_tools,
        make_initial_mas_state,
    )

    print("=" * 88)
    print("ПОРІВНЯЛЬНИЙ БЕНЧМАРК: LANGGRAPH vs CREWAI НА ОДНАКОВИХ 4 ЗАПИТАХ")
    print(f"CrewAI Native MCP (MCPServerStdio): {'ТАК' if HAS_CREWAI_NATIVE_MCP else 'НІ'}")
    print("=" * 88)

    get_knowledge_collection()

    # 1. Підготовка LangGraph MAS із MCP-інструментами
    mcp_map = load_mcp_tools(include_risky=False)
    lg_graph = build_mas_graph(
        billing_tools=[
            *DEFAULT_BILLING_PLANNER_TOOLS,
            mcp_map["create_weekly_workout_plan"],
            mcp_map["get_weekly_fitness_summary"],
        ],
        tech_tools=[
            *DEFAULT_TECH_TRACKER_TOOLS,
            mcp_map["log_workout_session"],
            mcp_map["get_weekly_fitness_summary"],
            mcp_map["calculate_heart_rate_zones"],
        ],
        researcher_tools=[
            *DEFAULT_RESEARCHER_TOOLS,
            mcp_map["calculate_heart_rate_zones"],
        ],
        enable_guardrails=True,
    )

    # 2. Підготовка CrewAI MAS із нативним MCPServerStdio
    crew_llm = get_crewai_llm()
    crew_agents = build_crewai_agents(crew_llm)

    lg_runs: List[Dict[str, Any]] = []
    crew_runs: List[Dict[str, Any]] = []

    # --- Прогін LangGraph ---
    print("\n" + "#" * 88)
    print("ФАЗА A: ЗАПУСК 4 ЗАПИТІВ У LANGGRAPH")
    print("#" * 88)
    for item in BENCHMARK_QUERIES:
        mcp_server.reset_mcp_store()
        token_cb = LangGraphTokenCounter()
        t0 = time.perf_counter()
        state = lg_graph.invoke(
            make_initial_mas_state(item["query"], session_id=f"lg-{item['id']}"),
            config={"callbacks": [token_cb]},
        )
        lat_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        ans = extract_text(state["messages"][-1].content)
        lg_runs.append(
            {
                "id": item["id"],
                "type": item["type"],
                "latency_ms": lat_ms,
                "tokens": token_cb.as_dict(),
                "answer_chars": len(ans),
            }
        )
        print(
            f"  [LangGraph | {item['id']}] {lat_ms:>8.1f} ms | tokens={token_cb.as_dict()['total_tokens']}"
        )
        time.sleep(pause_sec)

    # --- Прогін CrewAI ---
    print("\n" + "#" * 88)
    print("ФАЗА B: ЗАПУСК ТИХ САМИХ 4 ЗАПИТІВ У CREWAI (Process.hierarchical + MCPServerStdio)")
    print("#" * 88)
    for item in BENCHMARK_QUERIES:
        mcp_server.reset_mcp_store()
        res = run_crewai_query(item["query"], agents=crew_agents, llm=crew_llm)
        crew_runs.append(
            {
                "id": item["id"],
                "type": item["type"],
                "latency_ms": res["latency_ms"],
                "tokens": res["tokens"],
                "answer_chars": len(res["answer"]),
            }
        )
        print(
            f"  [CrewAI    | {item['id']}] {res['latency_ms']:>8.1f} ms | tokens={res['tokens']['total_tokens']}"
        )
        time.sleep(pause_sec)

    # Агреговані метрики
    lg_loc = _count_loc(BASE_DIR / "mas_langgraph.py")
    crew_loc = _count_loc(BASE_DIR / "mas_crewai.py")

    lg_avg_lat = round(sum(r["latency_ms"] for r in lg_runs) / len(lg_runs), 2)
    crew_avg_lat = round(sum(r["latency_ms"] for r in crew_runs) / len(crew_runs), 2)

    lg_total_tok = sum(r["tokens"]["total_tokens"] for r in lg_runs)
    crew_total_tok = sum(r["tokens"]["total_tokens"] for r in crew_runs)

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "model": DEFAULT_MODEL_NAME,
        "crewai_native_mcp": HAS_CREWAI_NATIVE_MCP,
        "loc": {
            "langgraph": lg_loc,
            "crewai": crew_loc,
        },
        "summary": {
            "langgraph_avg_latency_ms": lg_avg_lat,
            "crewai_avg_latency_ms": crew_avg_lat,
            "langgraph_total_tokens_4q": lg_total_tok,
            "crewai_total_tokens_4q": crew_total_tok,
            "langgraph_avg_tokens": round(lg_total_tok / len(lg_runs), 1),
            "crewai_avg_tokens": round(crew_total_tok / len(crew_runs), 1),
        },
        "per_query": [
            {
                "id": q["id"],
                "type": q["type"],
                "langgraph": lg_r,
                "crewai": cr_r,
            }
            for q, lg_r, cr_r in zip(BENCHMARK_QUERIES, lg_runs, crew_runs)
        ],
    }

    with COMPARISON_RESULTS_PATH.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 88)
    print("ПІДСУМКОВА ПОРІВНЯЛЬНА ТАБЛИЦЯ (LANGGRAPH vs CREWAI)")
    print("=" * 88)
    print(f"  LOC (total / code)       : LangGraph = {lg_loc['total_lines']} / {lg_loc['code_lines']} | CrewAI = {crew_loc['total_lines']} / {crew_loc['code_lines']}")
    print(f"  Середня затримка (4 q)   : LangGraph = {lg_avg_lat} ms | CrewAI = {crew_avg_lat} ms")
    print(f"  Сумарно токенів (4 q)    : LangGraph = {lg_total_tok} | CrewAI = {crew_total_tok}")
    print(f"  Середньо токенів / запит : LangGraph = {report['summary']['langgraph_avg_tokens']} | CrewAI = {report['summary']['crewai_avg_tokens']}")
    print("-" * 88)
    for row in report["per_query"]:
        print(
            f"  {row['id']} ({row['type']:<38}) | "
            f"LG: {row['langgraph']['latency_ms']:>7.1f} ms ({row['langgraph']['tokens']['total_tokens']:>5} tok) | "
            f"CrewAI: {row['crewai']['latency_ms']:>7.1f} ms ({row['crewai']['tokens']['total_tokens']:>5} tok)"
        )
    print(f"\n  Збережено у: {COMPARISON_RESULTS_PATH}")
    print("=" * 88)
    return report


def run_crewai_demo_only() -> None:
    """Запускає демонстрацію CrewAI MAS (Process.hierarchical + MCPServerStdio) на 4 запитах."""
    print("=" * 84)
    print("ДЕМО CREWAI MAS (4 АГЕНТИ + PYDANTIC TOOLS + MCPServerStdio)")
    print(f"Native CrewAI MCPServerStdio: {'УВІМКНЕНО' if HAS_CREWAI_NATIVE_MCP else 'НЕЗНАЙДЕНО'}")
    print("=" * 84)

    get_knowledge_collection()
    llm = get_crewai_llm()
    agents = build_crewai_agents(llm)

    for item in BENCHMARK_QUERIES:
        mcp_server.reset_mcp_store()
        print(f"\n=== {item['id']} | {item['type']} ===")
        print(f"ЗАПИТ: {item['query']}")
        res = run_crewai_query(item["query"], agents=agents, llm=llm)
        print("-" * 84)
        print(f"ВІДПОВІДЬ ({res['latency_ms']} ms | tokens={res['tokens']['total_tokens']}):")
        print(res["answer"])
        print("-" * 84)
        time.sleep(3.0)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Фітнес MAS на CrewAI (Process.hierarchical + MCPServerStdio) та бенчмарк із LangGraph."
    )
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Запустити обидва фреймворки (LangGraph і CrewAI) на 4 однакових запитах і зберегти метрики.",
    )
    args = parser.parse_args()

    if args.compare:
        run_comparison_benchmark()
    else:
        run_crewai_demo_only()


if __name__ == "__main__":
    main()