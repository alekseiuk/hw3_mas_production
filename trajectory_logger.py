from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional


class TrajectoryLogger:
    """
    Розширений логер траєкторії виконання MAS (перевикористано з ДЗ1).
    Додає поле `agent_name` до кожного кроку для post-mortem аналізу мультиагентної системи.
    """

    def __init__(self, filepath: str | Path = "trajectory.json"):
        self.filepath = Path(filepath)
        self.steps: List[Dict[str, Any]] = []

    def build_entry(
        self,
        step_number: int,
        agent_name: str,
        node_name: str,
        input_data: Any,
        output_data: Any,
        tool_calls: Optional[List[Dict[str, Any]]] = None,
        duration_ms: float = 0.0,
        thread_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Формує стандартизований запис кроку траєкторії з полем `agent_name`."""
        entry: Dict[str, Any] = {
            "step_number": step_number,
            "agent_name": agent_name,
            "node_name": node_name,
            "input": input_data,
            "output": output_data,
            "tool_calls": tool_calls or [],
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "duration_ms": round(duration_ms, 2),
        }
        if thread_id is not None:
            entry["thread_id"] = thread_id
        return entry

    def log_step(
        self,
        step_number: int,
        node_name: str,
        input_data: Any,
        output_data: Any,
        tool_calls: Optional[List[Dict[str, Any]]] = None,
        duration_ms: float = 0.0,
        agent_name: str = "unknown",
        thread_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Додає новий крок у внутрішній список траєкторії та повертає створений запис."""
        entry = self.build_entry(
            step_number=step_number,
            agent_name=agent_name,
            node_name=node_name,
            input_data=input_data,
            output_data=output_data,
            tool_calls=tool_calls,
            duration_ms=duration_ms,
            thread_id=thread_id,
        )
        self.steps.append(entry)
        return entry

    def extend_from_state(self, state_trajectory: List[Dict[str, Any]], thread_id: Optional[str] = None) -> None:
        """
        Переносить записи траєкторії зі стану LangGraph (State['trajectory']) у спільний лог
        з наскрізною нумерацією `step_number`.
        """
        for item in state_trajectory:
            normalized = dict(item)
            normalized["step_number"] = len(self.steps) + 1
            if thread_id is not None and "thread_id" not in normalized:
                normalized["thread_id"] = thread_id
            if "agent_name" not in normalized:
                normalized["agent_name"] = "unknown"
            self.steps.append(normalized)

    def clear(self) -> None:
        """Очищає накопичені записи в пам'яті."""
        self.steps.clear()

    def save(self) -> Path:
        """Зберігає повну траєкторію у JSON-файл з коректним UTF-8 форматуванням."""
        with self.filepath.open("w", encoding="utf-8") as f:
            json.dump(self.steps, f, indent=2, ensure_ascii=False)
        return self.filepath