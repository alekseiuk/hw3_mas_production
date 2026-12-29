from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

import mcp_server
from mcp_server import mcp


# ==============================================================================
# Допоміжні утиліти для універсальної розпаковки відповідей FastMCP (1.x)
# ==============================================================================
def _extract_tool_text(result: Any) -> str:
    """
    Універсально дістає текстовий результат із відповіді `await mcp.call_tool(...)`,
    незалежно від мінорної версії MCP SDK (list[TextContent] або (content, structured)).
    """
    if isinstance(result, tuple) and len(result) >= 1:
        content_blocks = result[0]
    elif hasattr(result, "content"):
        content_blocks = result.content
    else:
        content_blocks = result

    if isinstance(content_blocks, str):
        return content_blocks

    parts = []
    for block in content_blocks:
        if hasattr(block, "text"):
            parts.append(str(block.text))
        else:
            parts.append(str(block))
    return "\n".join(parts)


def _extract_resource_text(result: Any) -> str:
    """Універсально дістає текст із відповіді `await mcp.read_resource(...)`."""
    if isinstance(result, str):
        return result
    parts = []
    for item in result:
        if hasattr(item, "content"):
            parts.append(str(item.content))
        elif hasattr(item, "text"):
            parts.append(str(item.text))
        else:
            parts.append(str(item))
    return "\n".join(parts)


@pytest.fixture(autouse=True)
def isolated_mcp_store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """
    Ізолює кожен тест у власному тимчасовому JSON-сховищі, щоб тести не
    перезаписували робочий `mcp_fitness_store.json`.
    """
    test_store = tmp_path / "test_mcp_store.json"
    monkeypatch.setenv("MCP_FITNESS_STORE_PATH", str(test_store))
    mcp_server.reset_mcp_store()
    yield test_store


# ==============================================================================
# Асинхронні Unit-тести MCP-сервера (8 тестів)
# ==============================================================================
@pytest.mark.asyncio
async def test_1_list_tools_and_docstrings():
    """Перевіряє, що MCP-сервер експортує всі 5 tools із непустими описами (docstrings)."""
    tools = await mcp.list_tools()
    tool_names = {t.name for t in tools}

    expected = {
        "log_workout_session",
        "get_weekly_fitness_summary",
        "calculate_heart_rate_zones",
        "create_weekly_workout_plan",
        "book_personal_training_mcp",
    }
    assert expected.issubset(tool_names), f"Відсутні tools: {expected - tool_names}"
    assert len(tools) == 5

    for t in tools:
        assert t.description and len(t.description.strip()) > 40, (
            f"Tool '{t.name}' повинен мати детальний docstring."
        )


@pytest.mark.asyncio
async def test_2_calculate_heart_rate_zones_valid():
    """Перевіряє коректність розрахунку 5 пульсових зон за Карвоненом."""
    raw = await mcp.call_tool("calculate_heart_rate_zones", {"age": 30, "resting_hr": 60})
    text = _extract_tool_text(raw)

    assert "ЧСС max: 190" in text
    assert "Зона 1" in text
    assert "Зона 2" in text
    assert "Зона 5" in text
    assert "80/20" in text


@pytest.mark.asyncio
async def test_3_calculate_heart_rate_zones_validation_error():
    """Перевіряє коректну обробку невалідного віку без падіння сервера."""
    raw = await mcp.call_tool("calculate_heart_rate_zones", {"age": 120, "resting_hr": 60})
    text = _extract_tool_text(raw)

    assert "Помилка валідації" in text


@pytest.mark.asyncio
async def test_4_log_workout_and_weekly_summary_persistence():
    """Перевіряє запис тренування через log_workout_session і оновлення статистики."""
    before_text = _extract_tool_text(
        await mcp.call_tool("get_weekly_fitness_summary", {"days": 7, "weekly_goal_min": 200})
    )
    assert "Кількість тренувань: 4" in before_text

    log_text = _extract_tool_text(
        await mcp.call_tool(
            "log_workout_session",
            {
                "activity": "cycling",
                "duration_min": 50,
                "intensity": "medium",
                "weight_kg": 76.0,
            },
        )
    )
    assert "SES-005" in log_text
    assert "cycling" in log_text

    after_text = _extract_tool_text(
        await mcp.call_tool("get_weekly_fitness_summary", {"days": 7, "weekly_goal_min": 200})
    )
    assert "Кількість тренувань: 5" in after_text
    assert "cycling: 50 хв" in after_text


@pytest.mark.asyncio
async def test_5_create_weekly_workout_plan_and_invalid_goal():
    """Перевіряє генерацію тижневого плану та валідацію некоректної цілі."""
    plan_text = _extract_tool_text(
        await mcp.call_tool(
            "create_weekly_workout_plan",
            {"goal": "endurance", "days_per_week": 4, "fitness_level": "intermediate"},
        )
    )
    assert "Понеділок" in plan_text
    assert "Субота" in plan_text
    assert "Неділя: Повний день відпочинку" in plan_text

    err_text = _extract_tool_text(
        await mcp.call_tool(
            "create_weekly_workout_plan",
            {"goal": "teleportation", "days_per_week": 4},
        )
    )
    assert "Помилка валідації" in err_text


@pytest.mark.asyncio
async def test_6_book_personal_training_mcp_success_and_error(isolated_mcp_store: Path):
    """Перевіряє ризиковий MCP-tool бронювання (успіх + запис у сховище + невідомий тренер)."""
    ok_text = _extract_tool_text(
        await mcp.call_tool(
            "book_personal_training_mcp",
            {
                "trainer_name": "Олександр Коваленко",
                "date": "2026-12-30",
                "time_slot": "18:00",
                "duration_min": 60,
                "focus": "strength",
            },
        )
    )
    assert "MCP-BK-001" in ok_text
    assert "1200 грн" in ok_text

    # Перевіряємо, що бронювання реально збережено у JSON-сховищі
    saved = json.loads(isolated_mcp_store.read_text(encoding="utf-8"))
    assert len(saved["bookings"]) == 1
    assert saved["bookings"][0]["price_uah"] == 1200

    # Невідомий тренер -> коректне повідомлення про помилку
    err_text = _extract_tool_text(
        await mcp.call_tool(
            "book_personal_training_mcp",
            {
                "trainer_name": "Невідомий Тренер",
                "date": "2026-12-30",
                "time_slot": "18:00",
                "duration_min": 60,
                "focus": "strength",
            },
        )
    )
    assert "Помилка валідації" in err_text


@pytest.mark.asyncio
async def test_7_list_and_read_resources():
    """Перевіряє наявність 2 MCP Resources та коректне читання їх вмісту."""
    resources = await mcp.list_resources()
    uris = {str(r.uri) for r in resources}

    assert "fitness://catalog/trainers" in uris
    assert "fitness://guides/recovery-protocols" in uris
    assert len(resources) >= 2

    trainers_text = _extract_resource_text(await mcp.read_resource("fitness://catalog/trainers"))
    assert "Олександр Коваленко" in trainers_text
    assert "Марина Ткаченко" in trainers_text

    recovery_text = _extract_resource_text(await mcp.read_resource("fitness://guides/recovery-protocols"))
    assert "80/20" in recovery_text
    assert "Deload" in recovery_text


@pytest.mark.asyncio
async def test_8_list_and_get_prompts():
    """Перевіряє MCP Prompts: перелік та заповнення параметризованого шаблону."""
    prompts = await mcp.list_prompts()
    prompt_names = {p.name for p in prompts}

    assert "workout_coaching_reply" in prompt_names
    assert "weekly_progress_report" in prompt_names

    prompt_result = await mcp.get_prompt(
        "workout_coaching_reply",
        {
            "athlete_name": "Олексій",
            "goal": "підготовка до напівмарафону",
            "recovery_level": "high",
            "tone": "енергійний",
        },
    )
    assert prompt_result.messages
    rendered_text = prompt_result.messages[0].content.text
    assert "Олексій" in rendered_text
    assert "напівмарафону" in rendered_text
    assert "high" in rendered_text