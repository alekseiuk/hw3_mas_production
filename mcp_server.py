from __future__ import annotations

import json
import os
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional

from mcp.server.fastmcp import FastMCP

# Ініціалізація MCP-сервера для домену спорту та фітнес-трекера
mcp = FastMCP("FitnessTrackerMCP")

# ==============================================================================
# 1. Доменні довідники та локальне персистентне сховище MCP-сервера
# ==============================================================================
DEFAULT_STORE_PATH = Path(__file__).resolve().parent / "mcp_fitness_store.json"

ALLOWED_ACTIVITIES_MET: Dict[str, float] = {
    "running": 9.8,
    "cycling": 7.5,
    "swimming": 8.0,
    "strength": 5.0,
    "yoga": 2.5,
    "walking": 3.5,
    "hiit": 10.5,
}

ALLOWED_INTENSITIES = {"low", "medium", "high"}
ALLOWED_GOALS = {"strength", "endurance", "fat_loss", "recovery"}
ALLOWED_LEVELS = {"beginner", "intermediate", "advanced"}

TRAINERS_DIRECTORY: Dict[str, Dict[str, Any]] = {
    "Олександр Коваленко": {
        "specialty": "strength",
        "experience_years": 9,
        "rate_per_hour_uah": 1200,
        "available_slots": ["09:00", "12:00", "18:00", "19:30"],
    },
    "Марина Ткаченко": {
        "specialty": "recovery",
        "experience_years": 7,
        "rate_per_hour_uah": 1000,
        "available_slots": ["08:30", "10:00", "16:00", "19:00"],
    },
    "Дмитро Бондар": {
        "specialty": "endurance",
        "experience_years": 8,
        "rate_per_hour_uah": 1100,
        "available_slots": ["07:30", "11:00", "17:30", "20:00"],
    },
}


def _get_store_path() -> Path:
    """Повертає шлях до JSON-сховища MCP (підтримує підміну через змінну середовища в тестах)."""
    env_path = os.getenv("MCP_FITNESS_STORE_PATH")
    return Path(env_path) if env_path else DEFAULT_STORE_PATH


def _default_store_data() -> Dict[str, Any]:
    """Базові початкові записи фітнес-трекера."""
    today = datetime.now().date()
    return {
        "sessions": [
            {
                "session_id": "SES-001",
                "date": (today - timedelta(days=1)).isoformat(),
                "activity": "running",
                "duration_min": 45,
                "intensity": "high",
                "calories": 510,
            },
            {
                "session_id": "SES-002",
                "date": (today - timedelta(days=2)).isoformat(),
                "activity": "strength",
                "duration_min": 60,
                "intensity": "high",
                "calories": 350,
            },
            {
                "session_id": "SES-003",
                "date": (today - timedelta(days=4)).isoformat(),
                "activity": "swimming",
                "duration_min": 40,
                "intensity": "medium",
                "calories": 370,
            },
            {
                "session_id": "SES-004",
                "date": (today - timedelta(days=6)).isoformat(),
                "activity": "yoga",
                "duration_min": 30,
                "intensity": "low",
                "calories": 90,
            },
        ],
        "bookings": [],
    }


def _load_store() -> Dict[str, Any]:
    """Зчитує дані фітнес-трекера зі сховища або створює дефолтний стан."""
    path = _get_store_path()
    if not path.exists():
        data = _default_store_data()
        _save_store(data)
        return data
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _save_store(data: Dict[str, Any]) -> None:
    """Зберігає оновлений стан фітнес-трекера на диск."""
    path = _get_store_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def reset_mcp_store() -> None:
    """Скидає локальне сховище MCP до початкового стану (корисно для тестів та демо)."""
    _save_store(_default_store_data())


def calculate_mcp_booking_price(trainer_name: str, duration_min: int) -> int:
    """Розраховує вартість персонального тренування в гривнях."""
    info = TRAINERS_DIRECTORY.get(trainer_name)
    hourly_rate = info["rate_per_hour_uah"] if info else 1100
    return round(hourly_rate * (duration_min / 60.0))


# ==============================================================================
# 2. MCP TOOLS (5 інструментів із детальними docstrings та обробкою помилок)
# ==============================================================================
@mcp.tool()
def log_workout_session(
    activity: str,
    duration_min: int,
    intensity: str = "medium",
    weight_kg: float = 75.0,
    date: Optional[str] = None,
) -> str:
    """
    Записує нове виконане тренування у журнал фітнес-трекера та автоматично
    розраховує орієнтовну кількість спалених калорій за коефіцієнтом MET.

    Використовуй цей інструмент, коли користувач повідомляє, що щойно завершив
    тренування, або просить додати/залогувати активність у свій трекер.

    Args:
        activity: Тип активності. Допустимі значення: 'running', 'cycling',
            'swimming', 'strength', 'yoga', 'walking', 'hiit'.
        duration_min: Тривалість тренування у хвилинах (ціле число від 5 до 300).
        intensity: Суб'єктивна інтенсивність: 'low', 'medium' або 'high'.
        weight_kg: Вага атлета у кілограмах (від 30.0 до 250.0) для точного MET-розрахунку.
        date: Дата тренування у форматі YYYY-MM-DD (якщо не вказано — береться сьогоднішня дата).

    Returns:
        Текстове підтвердження із присвоєним session_id, датою та розрахованими калоріями,
        або структуроване повідомлення про помилку валідації.
    """
    try:
        act_norm = activity.strip().lower()
        if act_norm not in ALLOWED_ACTIVITIES_MET:
            allowed = ", ".join(sorted(ALLOWED_ACTIVITIES_MET.keys()))
            return f"Помилка валідації: невідома активність '{activity}'. Доступні: {allowed}."

        if not (5 <= int(duration_min) <= 300):
            return "Помилка валідації: тривалість тренування (duration_min) має бути від 5 до 300 хв."

        int_norm = intensity.strip().lower()
        if int_norm not in ALLOWED_INTENSITIES:
            return "Помилка валідації: інтенсивність має бути 'low', 'medium' або 'high'."

        if not (30.0 <= float(weight_kg) <= 250.0):
            return "Помилка валідації: вага (weight_kg) має бути в діапазоні від 30 до 250 кг."

        if date:
            datetime.strptime(date.strip(), "%Y-%m-%d")
            session_date = date.strip()
        else:
            session_date = datetime.now().date().isoformat()

        met = ALLOWED_ACTIVITIES_MET[act_norm]
        calories = round(met * float(weight_kg) * (int(duration_min) / 60.0))

        store = _load_store()
        session_id = f"SES-{len(store['sessions']) + 1:03d}"
        record = {
            "session_id": session_id,
            "date": session_date,
            "activity": act_norm,
            "duration_min": int(duration_min),
            "intensity": int_norm,
            "calories": calories,
        }
        store["sessions"].append(record)
        _save_store(store)

        return (
            f"Тренування {session_id} успішно збережено у фітнес-трекері: "
            f"{session_date}, {act_norm}, {duration_min} хв, інтенсивність '{int_norm}', "
            f"орієнтовно ~{calories} ккал."
        )
    except ValueError as exc:
        return f"Помилка формату вхідних даних: {exc}"
    except Exception as exc:
        return f"Неочікувана помилка під час збереження тренування: {exc}"


@mcp.tool()
def get_weekly_fitness_summary(days: int = 7, weekly_goal_min: int = 180) -> str:
    """
    Формує зведену аналітику фітнес-трекера за останні N днів: кількість занять,
    загальний час активності, сумарні спалені калорії, розподіл за рівнями інтенсивності
    та відсоток виконання цільового обсягу хвилин.

    Використовуй цей інструмент, коли користувач запитує про свій тижневий прогрес,
    статистику активності, загальні витрати калорій або виконання норми тренувань.

    Args:
        days: Період аналізу в днях (ціле число від 1 до 90; за замовчуванням 7).
        weekly_goal_min: Цільовий обсяг активності у хвилинах (від 30 до 1500; за замовчуванням 180).

    Returns:
        Детальний структурований звіт зі статистикою або повідомлення про помилку.
    """
    try:
        if not (1 <= int(days) <= 90):
            return "Помилка валідації: параметр 'days' має бути від 1 до 90."
        if not (30 <= int(weekly_goal_min) <= 1500):
            return "Помилка валідації: параметр 'weekly_goal_min' має бути від 30 до 1500 хв."

        store = _load_store()
        cutoff = (datetime.now().date() - timedelta(days=int(days))).isoformat()
        recent = [s for s in store.get("sessions", []) if s["date"] >= cutoff]

        if not recent:
            return f"За останні {days} дн. у трекері не зафіксовано жодного тренування."

        total_min = sum(int(s["duration_min"]) for s in recent)
        total_kcal = sum(int(s["calories"]) for s in recent)
        intensity_counts = {"low": 0, "medium": 0, "high": 0}
        activities: Dict[str, int] = {}

        for s in recent:
            lvl = s.get("intensity", "medium")
            if lvl in intensity_counts:
                intensity_counts[lvl] += 1
            act = s.get("activity", "other")
            activities[act] = activities.get(act, 0) + int(s["duration_min"])

        goal_pct = round((total_min / float(weekly_goal_min)) * 100.0, 1)
        act_breakdown = ", ".join(f"{k}: {v} хв" for k, v in sorted(activities.items()))

        return (
            f"Зведення фітнес-трекера за останні {days} дн.:\n"
            f"- Кількість тренувань: {len(recent)}\n"
            f"- Загальна тривалість: {total_min} хв (виконання цілі {weekly_goal_min} хв: {goal_pct}%)\n"
            f"- Сумарно спалено калорій: ~{total_kcal} ккал\n"
            f"- Розподіл за інтенсивністю: low={intensity_counts['low']}, "
            f"medium={intensity_counts['medium']}, high={intensity_counts['high']}\n"
            f"- Активності: {act_breakdown}"
        )
    except Exception as exc:
        return f"Помилка формування статистики трекера: {exc}"


@mcp.tool()
def calculate_heart_rate_zones(age: int, resting_hr: int = 60) -> str:
    """
    Розраховує максимальну частоту серцевих скорочень (ЧСС max = 220 - вік) та
    5 персоналізованих пульсових зон за методом Карвонена (резерв ЧСС),
    а також додає рекомендацію поляризованого розподілу навантажень 80/20.

    Використовуй цей інструмент, коли користувач називає свій вік (і опціонально пульс спокою)
    та просить розрахувати пульсові зони для бігу, кардіо або жироспалювання.

    Args:
        age: Вік користувача у роках (ціле число від 14 до 95).
        resting_hr: Ранковий пульс спокою в уд/хв (ціле число від 35 до 110; за замовчуванням 60).

    Returns:
        Таблиця 5 пульсових зон (Зона 1–5) із межами в уд/хв та поясненням призначення кожної зони.
    """
    try:
        age_int = int(age)
        rhr_int = int(resting_hr)

        if not (14 <= age_int <= 95):
            return "Помилка валідації: вік (age) має бути в межах від 14 до 95 років."
        if not (35 <= rhr_int <= 110):
            return "Помилка валідації: пульс спокою (resting_hr) має бути від 35 до 110 уд/хв."

        max_hr = 220 - age_int
        hrr = max_hr - rhr_int  # Heart Rate Reserve (резерв ЧСС за Карвоненом)
        if hrr <= 20:
            return "Помилка валідації: занадто мала різниця між ЧСС max та пульсом спокою."

        zones_spec = [
            ("Зона 1 (Відновлення)", 0.50, 0.60, "легка розминка та активне відновлення"),
            ("Зона 2 (Аеробна база / Жироспалювання)", 0.60, 0.70, "основний фундамент витривалості (80% обсягу)"),
            ("Зона 3 (Аеробно-темпова)", 0.70, 0.80, "помірний темповий біг, контрольоване навантаження"),
            ("Зона 4 (Анаеробний поріг)", 0.80, 0.90, "підвищення ПАНО та швидкісної витривалості"),
            ("Зона 5 (Максимум VO2max)", 0.90, 1.00, "короткі високоінтенсивні інтервали"),
        ]

        lines = [
            f"Персональні пульсові зони (вік: {age_int} р., пульс спокою: {rhr_int} уд/хв):",
            f"- Орієнтовна ЧСС max: {max_hr} уд/хв | Резерв ЧСС (Карвонен): {hrr} уд/хв",
        ]
        for label, lo, hi, desc in zones_spec:
            bpm_lo = round(rhr_int + hrr * lo)
            bpm_hi = round(rhr_int + hrr * hi)
            lines.append(f"- {label}: {bpm_lo}–{bpm_hi} уд/хв ({int(lo*100)}–{int(hi*100)}%) — {desc}")

        lines.append(
            "Рекомендація 80/20: ~80% тижневого кардіо виконуйте у Зонах 1–2, "
            "і лише ~20% — у Зонах 4–5."
        )
        return "\n".join(lines)
    except Exception as exc:
        return f"Помилка розрахунку пульсових зон: {exc}"


@mcp.tool()
def create_weekly_workout_plan(
    goal: str,
    days_per_week: int = 4,
    fitness_level: str = "intermediate",
) -> str:
    """
    Генерує збалансований тижневий план тренувань із чергуванням навантажень
    та днів відновлення відповідно до цілі, кількості тренувальних днів і рівня підготовки.

    Використовуй цей інструмент, коли користувач просить скласти розклад або план
    тренувань на тиждень (мікроцикл) для схуднення, сили, витривалості чи відновлення.

    Args:
        goal: Головна ціль плану: 'strength', 'endurance', 'fat_loss' або 'recovery'.
        days_per_week: Кількість тренувальних днів на тиждень (від 2 до 6; за замовчуванням 4).
        fitness_level: Рівень підготовки атлета: 'beginner', 'intermediate' або 'advanced'.

    Returns:
        Структурований розклад за днями тижня з тривалістю та інтенсивністю кожного заняття.
    """
    try:
        goal_norm = goal.strip().lower()
        level_norm = fitness_level.strip().lower()
        days_int = int(days_per_week)

        if goal_norm not in ALLOWED_GOALS:
            return f"Помилка валідації: невідома ціль '{goal}'. Доступні: {', '.join(sorted(ALLOWED_GOALS))}."
        if not (2 <= days_int <= 6):
            return "Помилка валідації: кількість днів (days_per_week) має бути від 2 до 6."
        if level_norm not in ALLOWED_LEVELS:
            return f"Помилка валідації: невідомий рівень '{fitness_level}'. Доступні: {', '.join(sorted(ALLOWED_LEVELS))}."

        duration_bonus = {"beginner": -10, "intermediate": 0, "advanced": 15}[level_norm]

        templates: Dict[str, List[tuple[str, int, str]]] = {
            "strength": [
                ("Силова: низ тіла + кор (базові вправи)", 50, "high"),
                ("Силова: верх тіла (жим + тяга)", 50, "high"),
                ("Легке кардіо у Зоні 2 + мобільність", 35, "low"),
                ("Фулбоді (гіпертрофія та техніка)", 55, "medium"),
                ("Силова: стабілізатори + акцент на спину", 45, "medium"),
                ("Активне відновлення: йога / розтяжка", 30, "low"),
            ],
            "endurance": [
                ("Легкий аеробний біг / вело у Зоні 2", 45, "low"),
                ("Інтервальна сесія у Зоні 4 (4x4 хв)", 40, "high"),
                ("Базова силова для профілактики травм", 40, "medium"),
                ("Тривале аеробне тренування (Long Run / Ride)", 65, "low"),
                ("Відновлювальне плавання або ходьба", 35, "low"),
                ("Темпове кардіо (Зона 3)", 45, "medium"),
            ],
            "fat_loss": [
                ("Кругове функціональне тренування (Full Body)", 40, "high"),
                ("Аеробне кардіо у Зоні 2 (жироспалювання)", 45, "low"),
                ("Силова з гантелями / у залі (збереження м'язів)", 45, "medium"),
                ("Інтервальне HIIT-кардіо + заминка", 30, "high"),
                ("Швидка ходьба або плавання", 45, "low"),
                ("Мобільність + розтяжка", 30, "low"),
            ],
            "recovery": [
                ("Йога для гнучкості та зняття скутості", 30, "low"),
                ("Легка прогулянка на свіжому повітрі", 40, "low"),
                ("Розтяжка, дихання та міофасціальний реліз", 25, "low"),
                ("Спокійне плавання у комфортному темпі", 35, "low"),
                ("Суглобова гімнастика та мобільність", 30, "low"),
                ("Легке вело у Зоні 1", 30, "low"),
            ],
        }

        day_slots_map = {
            2: ["Понеділок", "Четвер"],
            3: ["Понеділок", "Середа", "П'ятниця"],
            4: ["Понеділок", "Вівторок", "Четвер", "Субота"],
            5: ["Понеділок", "Вівторок", "Середа", "П'ятниця", "Субота"],
            6: ["Понеділок", "Вівторок", "Середа", "Четвер", "П'ятниця", "Субота"],
        }

        chosen_days = day_slots_map[days_int]
        sessions = templates[goal_norm][:days_int]

        lines = [
            f"Тижневий план тренувань (ціль: '{goal_norm}', рівень: '{level_norm}', днів: {days_int}/тиждень):"
        ]
        for day_name, (title, base_min, inten) in zip(chosen_days, sessions):
            dur = max(20, base_min + duration_bonus)
            lines.append(f"- {day_name}: {title} — {dur} хв (інтенсивність: {inten})")
        lines.append("- Неділя: Повний день відпочинку та якісний сон (7–9 годин).")
        return "\n".join(lines)
    except Exception as exc:
        return f"Помилка генерації тижневого плану: {exc}"


@mcp.tool()
def book_personal_training_mcp(
    trainer_name: str,
    date: str,
    time_slot: str,
    duration_min: int = 60,
    focus: str = "strength",
) -> str:
    """
    [РИЗИКОВИЙ НЕЗВОРОТНИЙ MCP-TOOL] Бронює платне персональне тренування з обраним тренером
    у клубній системі та миттєво списує оплату з картки клієнта.

    УВАГА: Має фінансовий side effect — у продакшн-потоці викликається лише після
    підтвердження людини (Human-in-the-Loop).

    Args:
        trainer_name: Ім'я тренера з каталогу ('Олександр Коваленко', 'Марина Ткаченко', 'Дмитро Бондар').
        date: Дата тренування у форматі YYYY-MM-DD (наприклад, '2026-12-30').
        time_slot: Час початку у форматі HH:MM (наприклад, '18:00').
        duration_min: Тривалість сесії у хвилинах: допустимі значення 45, 60 або 90.
        focus: Напрям заняття: 'strength', 'endurance', 'fat_loss' або 'recovery'.

    Returns:
        Квитанція бронювання з ID та списаною сумою в грн або повідомлення про помилку валідації.
    """
    try:
        cleaned_trainer = trainer_name.strip()
        matched_trainer = None
        for known in TRAINERS_DIRECTORY:
            if cleaned_trainer.lower() == known.lower() or cleaned_trainer.lower() in known.lower():
                matched_trainer = known
                break

        if not matched_trainer:
            allowed = ", ".join(TRAINERS_DIRECTORY.keys())
            return f"Помилка валідації: тренера '{trainer_name}' не знайдено. Доступні: {allowed}."

        datetime.strptime(date.strip(), "%Y-%m-%d")
        datetime.strptime(time_slot.strip(), "%H:%M")

        dur_int = int(duration_min)
        if dur_int not in (45, 60, 90):
            return "Помилка валідації: тривалість платного тренування має бути 45, 60 або 90 хв."

        focus_norm = focus.strip().lower()
        if focus_norm not in ALLOWED_GOALS:
            return f"Помилка валідації: некоректний напрям '{focus}'."

        price_uah = calculate_mcp_booking_price(matched_trainer, dur_int)
        store = _load_store()
        booking_id = f"MCP-BK-{len(store['bookings']) + 1:03d}"

        record = {
            "booking_id": booking_id,
            "trainer_name": matched_trainer,
            "date": date.strip(),
            "time_slot": time_slot.strip(),
            "duration_min": dur_int,
            "focus": focus_norm,
            "price_uah": price_uah,
            "status": "CONFIRMED_AND_PAID",
        }
        store["bookings"].append(record)
        _save_store(store)

        return (
            f"MCP Бронювання {booking_id} ПІДТВЕРДЖЕНО ТА ОПЛАЧЕНО: тренер {matched_trainer}, "
            f"дата {date.strip()} о {time_slot.strip()}, тривалість {dur_int} хв, "
            f"напрям '{focus_norm}'. Списано з картки: {price_uah} грн."
        )
    except ValueError as exc:
        return f"Помилка формату дати або часу: {exc}"
    except Exception as exc:
        return f"Неочікувана помилка бронювання: {exc}"


# ==============================================================================
# 3. MCP RESOURCES (2 read-only довідники фітнес-домену)
# ==============================================================================
@mcp.resource("fitness://catalog/trainers")
def get_trainers_catalog_resource() -> str:
    """
    Read-only довідник персональних тренерів клубу: спеціалізації, досвід,
    тарифи за годину (грн) та доступні часові слоти.
    """
    lines = ["=== ДОВІДНИК ПЕРСОНАЛЬНИХ ТРЕНЕРІВ КЛУБУ ==="]
    for name, info in TRAINERS_DIRECTORY.items():
        slots = ", ".join(info["available_slots"])
        lines.append(
            f"- {name} | Спеціалізація: {info['specialty']} | Досвід: {info['experience_years']} р. | "
            f"Тариф: {info['rate_per_hour_uah']} грн/год | Слоти: {slots}"
        )
    return "\n".join(lines)


@mcp.resource("fitness://guides/recovery-protocols")
def get_recovery_protocols_resource() -> str:
    """
    Read-only методичний довідник із відновлення, правила 80/20, сну та deload-тижнів.
    """
    return (
        "=== ПРОТОКОЛИ ВІДНОВЛЕННЯ ТА БЕЗПЕКИ ТРЕНУВАНЬ ===\n"
        "1. Правило 80/20: 80% кардіообсягу у Зонах 1–2 (60–70% ЧСС), 20% — у Зонах 4–5.\n"
        "2. Сон: норма для атлетів 7–9 год/добу; при сні < 5.5 год або крепатурі >= 8/10 "
        "замінюйте важкі тренування на активне відновлення (йога, розтяжка, прогулянка).\n"
        "3. Deload: кожні 4–6 тижнів інтенсивних занять знижуйте тренувальний обсяг на 40–50%.\n"
        "4. Гідратація: 30–35 мл/кг базово + 400–800 мл/год під час інтенсивного навантаження.\n"
        "5. Правило 10%: не збільшуйте тижневий біговий обсяг більш ніж на 10% за тиждень."
    )


# ==============================================================================
# 4. MCP PROMPTS (2 параметризовані шаблони відповідей)
# ==============================================================================
@mcp.prompt()
def workout_coaching_reply(
    athlete_name: str,
    goal: str,
    recovery_level: str = "medium",
    tone: str = "motivating",
) -> str:
    """
    Стандартизований шаблон відповіді персонального фітнес-коуча з урахуванням
    імені атлета, його цілі, поточного рівня відновлення та бажаного тону спілкування.
    """
    return (
        f"Ти — сертифікований фітнес-коуч. Підготуй персоналізовану відповідь українською мовою "
        f"для атлета на ім'я {athlete_name}.\n"
        f"- Основна ціль: {goal}\n"
        f"- Поточний статус відновлення: {recovery_level}\n"
        f"- Тон спілкування: {tone}\n\n"
        "Структура відповіді:\n"
        "1. Коротке звернення та оцінка готовності до тренування.\n"
        "2. Конкретна рекомендація щодо сьогоднішнього заняття (інтенсивність, тривалість, пульсова зона).\n"
        "3. Практична порада з відновлення, сну або гідратації."
    )


@mcp.prompt()
def weekly_progress_report(
    athlete_name: str,
    completed_sessions: int,
    total_calories: int,
) -> str:
    """
    Шаблон тижневого звіту прогресу атлета на основі даних фітнес-трекера.
    """
    return (
        f"Сформуй структурований тижневий звіт прогресу для атлета {athlete_name} українською мовою.\n"
        f"- Завершено тренувань за тиждень: {completed_sessions}\n"
        f"- Сумарно спалено калорій: {total_calories} ккал\n\n"
        "Включи у звіт: оцінку стабільності навантажень, один ключовий успіх тижня та "
        "конкретний фокус на наступний мікроцикл."
    )


if __name__ == "__main__":
    mcp.run(transport="stdio")