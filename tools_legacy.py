from __future__ import annotations

import os
import re
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Literal

import chromadb
from dotenv import load_dotenv
from google import genai
from google.genai import types
from langchain_core.tools import tool
from pydantic import BaseModel, Field, field_validator

load_dotenv()

# ==============================================================================
# 1. Локальні дані та довідники фітнес-домену (перевикористано з ДЗ1/ДЗ2)
# ==============================================================================
ALLOWED_ACTIVITIES: Dict[str, float] = {
    "running": 9.8,    # приблизний коефіцієнт MET (інтенсивність)
    "cycling": 7.5,
    "swimming": 8.0,
    "strength": 5.0,
    "yoga": 2.5,
    "walking": 3.5,
}


def _get_mock_history() -> List[Dict[str, Any]]:
    """Формує базову історію тренувань, прив'язану до поточної дати."""
    today = datetime.now().date()
    return [
        {
            "date": (today - timedelta(days=1)).isoformat(),
            "activity": "running",
            "duration_min": 45,
            "intensity": "high",
            "calories": 510,
        },
        {
            "date": (today - timedelta(days=2)).isoformat(),
            "activity": "strength",
            "duration_min": 60,
            "intensity": "high",
            "calories": 350,
        },
        {
            "date": (today - timedelta(days=4)).isoformat(),
            "activity": "swimming",
            "duration_min": 40,
            "intensity": "medium",
            "calories": 370,
        },
        {
            "date": (today - timedelta(days=6)).isoformat(),
            "activity": "yoga",
            "duration_min": 30,
            "intensity": "low",
            "calories": 90,
        },
    ]


WORKOUT_HISTORY: List[Dict[str, Any]] = _get_mock_history()

WORKOUT_CATALOG: List[Dict[str, Any]] = [
    {"name": "Легка пробіжка", "goal": "endurance", "duration_min": 30, "equipment": "none", "intensity": "low"},
    {"name": "Інтервальний біг", "goal": "fat_loss", "duration_min": 30, "equipment": "none", "intensity": "high"},
    {"name": "Розтяжка та мобільність", "goal": "recovery", "duration_min": 20, "equipment": "none", "intensity": "low"},
    {"name": "Йога для відновлення", "goal": "recovery", "duration_min": 30, "equipment": "none", "intensity": "low"},
    {"name": "Базова силова з гантелями", "goal": "strength", "duration_min": 45, "equipment": "dumbbells", "intensity": "medium"},
    {"name": "Інтенсивний фулбоді у залі", "goal": "strength", "duration_min": 60, "equipment": "gym", "intensity": "high"},
    {"name": "Плавання (розминка + техніка)", "goal": "recovery", "duration_min": 40, "equipment": "pool", "intensity": "low"},
    {"name": "Кругове тренування без інвентарю", "goal": "fat_loss", "duration_min": 25, "equipment": "none", "intensity": "high"},
]

# Каталог персональних тренерів для платного бронювання
TRAINERS_CATALOG: Dict[str, Dict[str, Any]] = {
    "Олександр Коваленко": {"specialty": "strength", "rate_per_hour_uah": 1200},
    "Марина Ткаченко": {"specialty": "recovery", "rate_per_hour_uah": 1000},
    "Дмитро Бондар": {"specialty": "endurance", "rate_per_hour_uah": 1100},
}

# Реєстр підтверджених платних бронювань
PAID_BOOKINGS: List[Dict[str, Any]] = []


def reset_paid_bookings() -> None:
    """Очищає список платних бронювань перед тестовим запуском."""
    PAID_BOOKINGS.clear()


def calculate_booking_price(trainer_name: str, duration_min: int) -> int:
    """Обчислює вартість персонального тренування в гривнях."""
    trainer = TRAINERS_CATALOG.get(trainer_name)
    hourly_rate = trainer["rate_per_hour_uah"] if trainer else 1100
    return round(hourly_rate * (duration_min / 60.0))


# ==============================================================================
# 2. Pydantic-інструменти з ДЗ1/ДЗ2
# ==============================================================================
class WorkoutHistoryInput(BaseModel):
    days: int = Field(
        default=7,
        description="Кількість останніх днів для перегляду історії тренувань (від 1 до 90).",
    )

    @field_validator("days")
    @classmethod
    def validate_days(cls, v: int) -> int:
        if not (1 <= v <= 90):
            raise ValueError("Параметр 'days' має бути в діапазоні від 1 до 90 днів.")
        return v


@tool(args_schema=WorkoutHistoryInput)
def get_workout_history(days: int = 7) -> str:
    """
    Повертає історію тренувань користувача за вказану кількість останніх днів.
    Використовуй цей інструмент першим, коли потрібно оцінити недавню активність,
    перевірити частоту тренувань, порахувати загальний час або спалені калорії.
    """
    cutoff = (datetime.now().date() - timedelta(days=days)).isoformat()
    recent = [w for w in WORKOUT_HISTORY if w["date"] >= cutoff]

    if not recent:
        return f"За останні {days} дн. тренувань не знайдено."

    lines = [f"Знайдено {len(recent)} тренувань за останні {days} дн.:"]
    for w in recent:
        lines.append(
            f"- {w['date']}: {w['activity']} ({w['duration_min']} хв, "
            f"інтенсивність: {w['intensity']}, ~{w['calories']} ккал)"
        )
    return "\n".join(lines)


class CaloriesInput(BaseModel):
    activity: str = Field(
        description=f"Тип фізичної активності. Доступні варіанти: {', '.join(ALLOWED_ACTIVITIES.keys())}."
    )
    duration_min: int = Field(
        description="Тривалість тренування у хвилинах (від 5 до 300)."
    )
    weight_kg: float = Field(
        description="Вага користувача в кілограмах (від 30 до 250)."
    )

    @field_validator("activity")
    @classmethod
    def validate_activity(cls, v: str) -> str:
        normalized = v.strip().lower()
        if normalized not in ALLOWED_ACTIVITIES:
            allowed = ", ".join(ALLOWED_ACTIVITIES.keys())
            raise ValueError(f"Невідома активність '{v}'. Доступні: {allowed}.")
        return normalized

    @field_validator("duration_min")
    @classmethod
    def validate_duration(cls, v: int) -> int:
        if not (5 <= v <= 300):
            raise ValueError("Тривалість тренування має бути від 5 до 300 хвилин.")
        return v

    @field_validator("weight_kg")
    @classmethod
    def validate_weight(cls, v: float) -> float:
        if not (30.0 <= v <= 250.0):
            raise ValueError("Вага має бути в межах від 30 до 250 кг.")
        return v


@tool(args_schema=CaloriesInput)
def calculate_calories_burned(activity: str, duration_min: int, weight_kg: float) -> str:
    """
    Розраховує приблизну кількість спалених калорій за формулою на основі MET.
    Використовуй, коли користувач запитує, скільки калорій він спалив або спалить
    під час конкретного виду спорту.
    """
    met = ALLOWED_ACTIVITIES[activity]
    calories = round(met * weight_kg * (duration_min / 60.0))
    return (
        f"Орієнтовні витрати енергії для '{activity}' ({duration_min} хв, вага {weight_kg} кг): "
        f"~{calories} ккал."
    )


class RecoveryInput(BaseModel):
    sleep_hours: float = Field(
        description="Кількість годин сну минулої ночі (від 0 до 16)."
    )
    muscle_soreness: int = Field(
        description="Рівень крепатури / втоми м'язів за шкалою від 1 (немає) до 10 (дуже сильна)."
    )

    @field_validator("sleep_hours")
    @classmethod
    def validate_sleep(cls, v: float) -> float:
        if not (0.0 <= v <= 16.0):
            raise ValueError("Кількість годин сну має бути від 0 до 16.")
        return v

    @field_validator("muscle_soreness")
    @classmethod
    def validate_soreness(cls, v: int) -> int:
        if not (1 <= v <= 10):
            raise ValueError("Рівень крепатури має бути цілим числом від 1 до 10.")
        return v


@tool(args_schema=RecoveryInput)
def check_recovery_status(sleep_hours: float, muscle_soreness: int) -> str:
    """
    Оцінює рівень відновлення організму на основі тривалості сну та рівня крепатури.
    Використовуй перед тим, як радити інтенсивне тренування або якщо користувач скаржиться на втому.
    Повертає рекомендацію щодо допустимої інтенсивності (recovery / low / medium / high).
    """
    if sleep_hours < 5.5 or muscle_soreness >= 8:
        return (
            "Статус відновлення: НИЗЬКИЙ (ризик перетренованості). "
            "Рекомендована інтенсивність: 'recovery' (йога, розтяжка або повний відпочинок)."
        )
    if sleep_hours < 7.0 or muscle_soreness >= 5:
        return (
            "Статус відновлення: ПОМІРНИЙ. "
            "Рекомендована інтенсивність: 'low' або 'medium' (уникай відмовних підходів)."
        )
    return (
        "Статус відновлення: ВИСОКИЙ. "
        "Організм готовий до тренувань інтенсивності 'medium' або 'high'."
    )


class RecommendWorkoutInput(BaseModel):
    goal: Literal["strength", "endurance", "fat_loss", "recovery"] = Field(
        description="Ціль тренування: 'strength' (сила), 'endurance' (витривалість), 'fat_loss' (схуднення), 'recovery' (відновлення)."
    )
    available_minutes: int = Field(
        description="Максимальний доступний час у хвилинах (від 15 до 120)."
    )
    equipment: Literal["none", "dumbbells", "gym", "pool"] = Field(
        default="none",
        description="Доступний інвентар: 'none' (без інвентарю), 'dumbbells' (гантелі), 'gym' (зал), 'pool' (басейн).",
    )

    @field_validator("available_minutes")
    @classmethod
    def validate_minutes(cls, v: int) -> int:
        if not (15 <= v <= 120):
            raise ValueError("Доступний час має бути в діапазоні від 15 до 120 хвилин.")
        return v


@tool(args_schema=RecommendWorkoutInput)
def recommend_workout(
    goal: str,
    available_minutes: int,
    equipment: str = "none",
) -> str:
    """
    Підбирає відповідне тренування з локального каталогу за ціллю, доступним часом та інвентарем.
    Використовуй цей інструмент, коли користувач просить скласти або порадити конкретне тренування на сьогодні.
    """
    matches = [
        w
        for w in WORKOUT_CATALOG
        if w["goal"] == goal
        and w["duration_min"] <= available_minutes
        and w["equipment"] == equipment
    ]

    if not matches:
        return (
            f"Точних збігів для goal='{goal}', max_time={available_minutes} хв, "
            f"equipment='{equipment}' не знайдено. Спробуй змінити ціль, час або інвентар."
        )

    lines = ["Знайдені варіанти тренувань:"]
    for w in matches:
        lines.append(
            f"- {w['name']} ({w['duration_min']} хв, інтенсивність: {w['intensity']}, інвентар: {w['equipment']})"
        )
    return "\n".join(lines)


class BookTrainingInput(BaseModel):
    trainer_name: str = Field(
        description=(
            "Ім'я персонального тренера зі списку: "
            "'Олександр Коваленко' (сила, 1200 грн/год), "
            "'Марина Ткаченко' (відновлення, 1000 грн/год), "
            "'Дмитро Бондар' (витривалість, 1100 грн/год)."
        )
    )
    date: str = Field(
        description="Дата тренування у форматі YYYY-MM-DD (наприклад, '2026-12-30')."
    )
    time_slot: str = Field(
        description="Час початку тренування у форматі HH:MM (наприклад, '18:00')."
    )
    duration_min: int = Field(
        default=60,
        description="Тривалість платного тренування у хвилинах: допустимі значення 45, 60 або 90.",
    )
    focus: Literal["strength", "endurance", "fat_loss", "recovery"] = Field(
        description="Напрям тренування: 'strength', 'endurance', 'fat_loss' або 'recovery'."
    )

    @field_validator("trainer_name")
    @classmethod
    def validate_trainer(cls, v: str) -> str:
        cleaned = v.strip()
        for known in TRAINERS_CATALOG:
            if cleaned.lower() == known.lower() or cleaned.lower() in known.lower():
                return known
        allowed = ", ".join(TRAINERS_CATALOG.keys())
        raise ValueError(f"Тренера '{v}' не знайдено. Доступні тренери: {allowed}.")

    @field_validator("date")
    @classmethod
    def validate_date(cls, v: str) -> str:
        try:
            datetime.strptime(v.strip(), "%Y-%m-%d")
        except ValueError as exc:
            raise ValueError("Дата має бути у форматі YYYY-MM-DD (наприклад, '2026-12-30').") from exc
        return v.strip()

    @field_validator("time_slot")
    @classmethod
    def validate_time(cls, v: str) -> str:
        try:
            datetime.strptime(v.strip(), "%H:%M")
        except ValueError as exc:
            raise ValueError("Час має бути у форматі HH:MM (наприклад, '18:00').") from exc
        return v.strip()

    @field_validator("duration_min")
    @classmethod
    def validate_duration(cls, v: int) -> int:
        if v not in (45, 60, 90):
            raise ValueError("Тривалість платного тренування має бути 45, 60 або 90 хвилин.")
        return v


@tool(args_schema=BookTrainingInput)
def book_paid_personal_training(
    trainer_name: str,
    date: str,
    time_slot: str,
    duration_min: int = 60,
    focus: str = "strength",
) -> str:
    """
    [РИЗИКОВА НЕЗВОРОТНА ДІЯ] Бронює платне персональне тренування у клубі та миттєво
    списує оплату з прив'язаної банківської картки користувача.
    """
    price_uah = calculate_booking_price(trainer_name, duration_min)
    booking_id = f"BK-{len(PAID_BOOKINGS) + 1:03d}"

    record = {
        "booking_id": booking_id,
        "trainer_name": trainer_name,
        "date": date,
        "time_slot": time_slot,
        "duration_min": duration_min,
        "focus": focus,
        "price_uah": price_uah,
        "status": "CONFIRMED_AND_PAID",
    }
    PAID_BOOKINGS.append(record)

    return (
        f"Бронювання {booking_id} ПІДТВЕРДЖЕНО ТА ОПЛАЧЕНО: тренер {trainer_name}, "
        f"дата {date} о {time_slot}, тривалість {duration_min} хв, напрям '{focus}'. "
        f"Списано з картки: {price_uah} грн."
    )


# ==============================================================================
# 3. База знань ChromaDB + Agentic RAG (перевикористано з ДЗ2)
# ==============================================================================
CHROMA_DIR = Path(__file__).resolve().parent / "chroma_db"
COLLECTION_NAME = "fitness_knowledge"
EMBEDDING_MODEL = os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001")

KNOWLEDGE_DOCUMENTS: List[Dict[str, Any]] = [
    {
        "id": "doc_01_heart_rate_zones",
        "title": "Пульсові зони та правило 80/20 у тренуваннях на витривалість",
        "category": "cardio",
        "text": (
            "Максимальну частоту серцевих скорочень (ЧСС max) орієнтовно розраховують за формулою "
            "220 мінус вік, а тренувальні навантаження поділяють на 5 пульсових зон. "
            "Зона 2 (60–70% ЧСС max) розвиває аеробну базу, щільність мітохондрій та здатність організму "
            "використовувати жири як основне джерело енергії. "
            "Зона 4 (80–90% ЧСС max) підвищує анаеробний поріг, а Зона 5 (90–100%) застосовується лише "
            "для коротких швидкісних інтервалів. "
            "Згідно з поляризованим правилом 80/20, приблизно 80% тижневого кардіообсягу має виконуватися "
            "у легких зонах 1–2 і лише 20% — на високій інтенсивності."
        ),
    },
    {
        "id": "doc_02_overtraining_deload",
        "title": "Синдром перетренованості та протокол тижня розвантаження (Deload)",
        "category": "recovery",
        "text": (
            "Синдром перетренованості виникає, коли сумарний тренувальний та життєвий стрес "
            "систематично перевищує здатність організму до відновлення. "
            "Ключові ранні маркери: підвищення ранкового пульсу спокою на 5–7 ударів за хвилину, "
            "порушення сну, хронічна втома, дратівливість і стійке зниження робочих ваг або темпу бігу. "
            "Для профілактики кожні 4–6 тижнів інтенсивних занять рекомендується проводити тиждень "
            "розвантаження (deload). "
            "Під час deload тренувальний обсяг (кількість підходів або кілометраж) зменшують на 40–50%, "
            "зберігаючи легку або помірну інтенсивність для підтримки техніки."
        ),
    },
    {
        "id": "doc_03_sleep_recovery",
        "title": "Роль сну у м'язовому відновленні та профілактиці травм",
        "category": "recovery",
        "text": (
            "Для людей, які регулярно тренуються, фізіологічна норма сну становить 7–9 годин на добу, "
            "а під час підготовки до змагань може зростати до 9–10 годин. "
            "Саме у фазі глибокого сну відбувається пікова секреція гормону росту, що відповідає за "
            "регенерацію пошкоджених м'язових волокон і відновлення центральної нервової системи. "
            "Хронічний дефіцит сну (менше 6 годин на добу) підвищує рівень кортизолу, знижує синтез "
            "м'язового білка та збільшує ризик спортивних травм приблизно в 1.7 раза. "
            "При недосипанні доцільно замінити важкі силові або інтервальні сесії на мобільність, "
            "легку прогулянку чи відновлювальну йогу."
        ),
    },
    {
        "id": "doc_04_progressive_overload",
        "title": "Принцип прогресивного перевантаження та правило 10%",
        "category": "training_principles",
        "text": (
            "Прогресивне перевантаження — це поступове і контрольоване збільшення тренувального стимулу, "
            "необхідне для росту сили, гіпертрофії або витривалості. "
            "У силових тренуваннях робочу вагу доцільно збільшувати на 2.5–5% лише після того, як атлет "
            "впевнено виконує верхню межу запланованих повторень із бездоганною технікою. "
            "У циклічних видах спорту, зокрема бігу, діє правило 10%: тижневий кілометраж не варто "
            "збільшувати більш ніж на 10% порівняно з попереднім тижнем. "
            "Різкий стрибок обсягу або інтенсивності є найчастішою причиною перевантажувальних травм "
            "сухожиль і окістя."
        ),
    },
    {
        "id": "doc_05_sports_nutrition",
        "title": "Спортивне харчування: білки, вуглеводи та вікно відновлення",
        "category": "nutrition",
        "text": (
            "Для підтримки й росту м'язової маси активним людям рекомендовано споживати 1.6–2.2 г білка "
            "на кілограм маси тіла на добу, рівномірно розподіляючи його на 3–5 прийомів їжі. "
            "За 1.5–2 години до тренування оптимально з'їсти порцію складних вуглеводів (вівсянка, рис, "
            "цільнозерновий хліб) з помірною кількістю білка для стабільного рівня енергії. "
            "Протягом 1–2 годин після інтенсивного заняття бажано отримати 20–40 г повноцінного білка "
            "та вуглеводи для прискорення поповнення запасів м'язового глікогену. "
            "При цілі схуднення безпечний дефіцит калорій становить 300–500 ккал на добу, що дозволяє "
            "зменшувати жирову тканину без втрати м'язів."
        ),
    },
    {
        "id": "doc_06_hydration_electrolytes",
        "title": "Гідратація та електролітний баланс під час фізичних навантажень",
        "category": "nutrition",
        "text": (
            "Базова добова потреба у рідині становить 30–35 мл на кілограм маси тіла, а втрата навіть "
            "2% маси тіла через піт помітно погіршує витривалість, концентрацію та терморегуляцію. "
            "Під час активних тренувань рекомендовано додатково випивати 400–800 мл води за годину "
            "невеликими ковтками кожні 15–20 хвилин. "
            "Якщо тренування триває понад 60 хвилин або проходить у спекотних умовах, звичайну воду "
            "варто доповнювати електролітами — насамперед натрієм (300–600 мг/год), калієм і магнієм. "
            "Електролітний дисбаланс часто провокує м'язові судоми, запаморочення та швидке виснаження."
        ),
    },
    {
        "id": "doc_07_warmup_cooldown",
        "title": "Протокол розминки, заминки та профілактики травм",
        "category": "injury_prevention",
        "text": (
            "Повноцінна розминка перед тренуванням має тривати 5–10 хвилин і включати легке аеробне "
            "розігрівання, суглобову мобільність та динамічні рухи (махи, випади, розминочні підходи "
            "з малою вагою). "
            "Тривала статична розтяжка до силових або швидкісних навантажень не рекомендована, "
            "оскільки тимчасово знижує вибухову силу та стабільність суглобів. "
            "Натомість статичну розтяжку слід переносити на заминку (cooldown) після основної частини "
            "тренування, утримуючи кожну позицію по 20–30 секунд без різкого болю. "
            "Плавне зниження пульсу протягом 5 хвилин після фінішу прискорює нормалізацію тиску та "
            "зменшує відчуття скутості."
        ),
    },
    {
        "id": "doc_08_doms_soreness",
        "title": "Синдром відкладеного м'язового болю (DOMS / крепатура) та активне відновлення",
        "category": "recovery",
        "text": (
            "Крепатура (DOMS — Delayed Onset Muscle Soreness) спричинена мікропошкодженнями м'язових "
            "волокон і локальною запальною реакцією, особливо після незвичних або ексцентричних рухів. "
            "Її пік зазвичай настає через 24–72 години після навантаження і супроводжується тупим, "
            "симетричним болем у м'язах та тимчасовою скутістю. "
            "Важливо відрізняти DOMS від травми: гострий, колючий, асиметричний біль у суглобі чи "
            "сухожиллі потребує негайного припинення вправи та консультації лікаря. "
            "Полегшити виражену крепатуру допомагає активне відновлення низької інтенсивності — "
            "ходьба, легке плавання, йога, міофасціальний реліз і достатній сон."
        ),
    },
    {
        "id": "doc_09_periodization",
        "title": "Періодизація тренувального процесу: макро-, мезо- та мікроцикли",
        "category": "training_principles",
        "text": (
            "Періодизація — це структуроване планування змін обсягу та інтенсивності навантажень у часі "
            "для досягнення пікової форми та уникнення тренувального плато. "
            "Макроцикл охоплює великий період (від 3 до 12 місяців), мезоцикл триває 3–6 тижнів із "
            "фокусом на конкретну якість (наприклад, гіпертрофія чи сила), а мікроцикл зазвичай "
            "дорівнює одному тренувальному тижню. "
            "У лінійній періодизації обсяг поступово зменшується, а інтенсивність зростає; у хвильовій "
            "(DUP) важкі, середні й легкі дні чергуються в межах одного тижня. "
            "Грамотна періодизація обов'язково закладає планові дні відпочинку та відновні тижні."
        ),
    },
    {
        "id": "doc_10_concurrent_training",
        "title": "Поєднання силових тренувань і кардіо (ефект інтерференції)",
        "category": "training_principles",
        "text": (
            "Одночасний розвиток максимальної сили та високої аеробної витривалості може створювати "
            "ефект інтерференції, коли втома від тривалого кардіо погіршує силову адаптацію. "
            "Щоб мінімізувати конфлікт, інтенсивний біг і важкі силові на ноги бажано розносити на "
            "різні дні або витримувати між ними інтервал не менше 6–8 годин із повноцінним харчуванням. "
            "Якщо обидва види активності виконуються в межах одного тренування, першим завжди йде "
            "пріоритетний напрям: для набору сили — спочатку силова, потім 15–20 хвилин легкого кардіо. "
            "Велотренажер і плавання створюють менше ударне навантаження на ноги, ніж біг, тому краще "
            "поєднуються із силовими програмами."
        ),
    },
]

_GENAI_CLIENT: genai.Client | None = None
_COLLECTION: chromadb.Collection | None = None


def _get_genai_client() -> genai.Client:
    """Повертає singleton-клієнт Google GenAI для побудови ембедингів."""
    global _GENAI_CLIENT
    if _GENAI_CLIENT is None:
        api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise EnvironmentError(
                "Не знайдено API-ключ Gemini. Додайте GOOGLE_API_KEY або GEMINI_API_KEY у .env."
            )
        _GENAI_CLIENT = genai.Client(api_key=api_key)
    return _GENAI_CLIENT


def _embed_texts(
    texts: List[str],
    task_type: str = "RETRIEVAL_DOCUMENT",
    max_retries: int = 3,
) -> List[List[float]]:
    """Генерує ембединги через Gemini `gemini-embedding-001` з retry при 429."""
    client = _get_genai_client()
    for attempt in range(1, max_retries + 1):
        try:
            response = client.models.embed_content(
                model=EMBEDDING_MODEL,
                contents=texts,
                config=types.EmbedContentConfig(task_type=task_type),
            )
            return [list(emb.values) for emb in response.embeddings]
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
            wait_sec = int(float(match.group(1))) + 2 if match else 30
            print(f"  [EMBEDDING RATE LIMIT] Пауза {wait_sec} с перед спробою {attempt + 1}/{max_retries}...")
            time.sleep(wait_sec)
    return []


def get_knowledge_collection(force_reindex: bool = False) -> chromadb.Collection:
    """Ініціалізує persistent ChromaDB у `chroma_db/` та індексує 10 документів."""
    global _COLLECTION
    if _COLLECTION is not None and not force_reindex:
        return _COLLECTION

    chroma_client = chromadb.PersistentClient(path=str(CHROMA_DIR))

    if force_reindex:
        try:
            chroma_client.delete_collection(name=COLLECTION_NAME)
        except Exception:
            pass

    collection = chroma_client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )

    if collection.count() < len(KNOWLEDGE_DOCUMENTS):
        ids = [doc["id"] for doc in KNOWLEDGE_DOCUMENTS]
        texts = [f"{doc['title']}. {doc['text']}" for doc in KNOWLEDGE_DOCUMENTS]
        metadatas = [
            {"title": doc["title"], "category": doc["category"]}
            for doc in KNOWLEDGE_DOCUMENTS
        ]
        embeddings = _embed_texts(texts, task_type="RETRIEVAL_DOCUMENT")
        collection.upsert(
            ids=ids,
            documents=texts,
            embeddings=embeddings,
            metadatas=metadatas,
        )
        print(
            f"[RAG] Проіндексовано {len(KNOWLEDGE_DOCUMENTS)} документів у ChromaDB "
            f"('{CHROMA_DIR.name}/{COLLECTION_NAME}')."
        )

    _COLLECTION = collection
    return _COLLECTION


class SearchKnowledgeInput(BaseModel):
    query: str = Field(
        description=(
            "Пошуковий запит українською або англійською мовою для пошуку довідкової інформації "
            "у базі знань про спорт, фітнес, відновлення, харчування та методику тренувань."
        )
    )


@tool(args_schema=SearchKnowledgeInput)
def search_knowledge(query: str) -> str:
    """
    Шукає довідкову, теоретичну та методичну інформацію в базі знань (ChromaDB)
    та повертає топ-3 найбільш релевантні документи.
    Використовуй для питань про пульсові зони, правило 80/20, deload, сон, прогресивне
    перевантаження, спортивне харчування, гідратацію, розминку/заминку, DOMS та періодизацію.
    """
    collection = get_knowledge_collection()
    query_embedding = _embed_texts([query], task_type="RETRIEVAL_QUERY")[0]

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=3,
        include=["documents", "metadatas", "distances"],
    )

    docs = results.get("documents", [[]])[0]
    metas = results.get("metadatas", [[]])[0]
    dists = results.get("distances", [[]])[0]

    if not docs:
        return "У базі знань не знайдено релевантних документів за цим запитом."

    lines = [f"Знайдено топ-{len(docs)} релевантні документи з бази знань для запиту '{query}':"]
    for rank, (doc_text, meta, dist) in enumerate(zip(docs, metas, dists), start=1):
        similarity = max(0.0, 1.0 - float(dist))
        title = meta.get("title", "Без назви") if meta else "Без назви"
        category = meta.get("category", "general") if meta else "general"
        lines.append(
            f"\n[{rank}] {title} (категорія: {category}, релевантність: {similarity:.2f})\n"
            f"{doc_text}"
        )

    return "\n".join(lines)


# ==============================================================================
# 4. Експортовані групи інструментів для агентів MAS
# ==============================================================================
SAFE_DOMAIN_TOOLS = [
    get_workout_history,
    calculate_calories_burned,
    check_recovery_status,
    recommend_workout,
]

RISKY_TOOLS = [book_paid_personal_training]
RISKY_TOOL_NAMES = {t.name for t in RISKY_TOOLS}

ALL_TOOLS = SAFE_DOMAIN_TOOLS
ALL_TOOLS_WITH_RAG = [*SAFE_DOMAIN_TOOLS, search_knowledge]
ALL_TOOLS_WITH_RISKY = [*SAFE_DOMAIN_TOOLS, *RISKY_TOOLS]