import asyncio
import html
import io
import json
import logging
import os
import re
from collections import defaultdict
from typing import Any, Awaitable, Callable

import pandas as pd
from aiogram import BaseMiddleware, Bot, Dispatcher, F, Router
from aiogram.exceptions import TelegramBadRequest
from aiogram.filters import Command, CommandStart
from aiogram.fsm.context import FSMContext
from aiogram.fsm.state import State, StatesGroup
from aiogram.types import (
    BufferedInputFile,
    CallbackQuery,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    Message,
    TelegramObject,
)
from google import genai
from google.genai import types

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

BOT_TOKEN = os.getenv("BOT_TOKEN", "").strip()
ADMIN_ID_RAW = os.getenv("ADMIN_ID", "").strip()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip()
STATE_FILE = "sessions_state.json"

gemini_client = genai.Client(api_key=GEMINI_API_KEY) if GEMINI_API_KEY else None

MODE_TITLES = {
    "reviews": "Отзывы и рейтинг",
    "sites": "Создание сайтов",
    "bots": "Разработка ботов",
}


class FlowState(StatesGroup):
    waiting_parser_file = State()
    waiting_clarification = State()
    waiting_check_file = State()


class OwnerOnlyMiddleware(BaseMiddleware):
    def __init__(self, allowed_id: int) -> None:
        self.allowed_id = allowed_id

    async def __call__(
        self,
        handler: Callable[[TelegramObject, dict[str, Any]], Awaitable[Any]],
        event: TelegramObject,
        data: dict[str, Any],
    ) -> Any:
        user = getattr(event, "from_user", None)
        if not user or user.id != self.allowed_id:
            logger.warning(
                "Отклонён доступ от чужого аккаунта: user_id=%s",
                user.id if user else "unknown",
            )
            if isinstance(event, CallbackQuery):
                await event.answer()
            return None
        return await handler(event, data)


router = Router()


# --- Хранилище сессий и памяти решений ---

def load_all_sessions() -> dict[str, Any]:
    if not os.path.exists(STATE_FILE):
        return {}
    try:
        with open(STATE_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def save_all_sessions(data: dict[str, Any]) -> None:
    tmp_file = f"{STATE_FILE}.tmp"
    with open(tmp_file, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(tmp_file, STATE_FILE)


def get_user_session(user_id: int) -> dict[str, Any]:
    data = load_all_sessions()
    uid = str(user_id)
    if uid not in data:
        data[uid] = {
            "mode": "reviews",
            "rating_max": 4.6,
            "max_days": 7.0,
            "pending_usernames": [],
            "draft_rows": [],
            "ai_findings": {},
            "saved_drop_names": [],
            "saved_keep_names": [],
        }
        save_all_sessions(data)
    return data[uid]


def update_user_session(user_id: int, patch: dict[str, Any]) -> dict[str, Any]:
    data = load_all_sessions()
    uid = str(user_id)
    current = get_user_session(user_id)
    current.update(patch)
    data[uid] = current
    save_all_sessions(data)
    return current


# --- Утилиты очистки и парсинга полей ---

def normalize_name(name: Any) -> str:
    s = str(name or "").lower().replace("ё", "е")
    s = re.sub(r"\b(ооо|ип|ао|зао|пао)\b", " ", s)
    s = re.sub(r"[^a-zа-я0-9]+", " ", s).strip()
    return re.sub(r"\s+", " ", s)


def clean_phone_plus7(raw: Any) -> str | None:
    if raw is None or (isinstance(raw, float) and pd.isna(raw)):
        return None
    if isinstance(raw, float) and raw.is_integer():
        raw = int(raw)
    s = re.sub(r"\(.*?\)", " ", str(raw)).strip()
    s = re.sub(r"\.0+$", "", s)
    if not s:
        return None
    digits = re.sub(r"\D", "", s)
    if len(digits) == 11 and digits[0] in ("7", "8"):
        return "+7" + digits[1:]
    if len(digits) == 10 and digits[0] in ("9", "3", "4", "8"):
        return "+7" + digits
    return None


def extract_username(raw: Any) -> str | None:
    if raw is None or (isinstance(raw, float) and pd.isna(raw)):
        return None
    s = str(raw).strip()
    if not s or "/+" in s or re.search(r"t\.me/\+?\d+", s):
        return None
    m = re.search(r"(?:https?://)?(?:t\.me|telegram\.me|telegram\.dog)/([A-Za-z0-9_]{3,})", s)
    if m:
        return m.group(1).lstrip("@")
    if s.startswith("@") and re.fullmatch(r"@[A-Za-z0-9_]{3,}", s):
        return s[1:]
    return None


def is_bot_telegram(row: dict[str, Any]) -> bool:
    for col in ("Telegram 1", "Telegram 2"):
        raw = row.get(col)
        if raw is None or (isinstance(raw, float) and pd.isna(raw)):
            continue
        u = extract_username(raw)
        if u:
            ul = u.lower()
            if ul.endswith("bot") or re.search(r"(?:^|_)bot(?:$|_)", ul):
                return True
        else:
            val = str(raw).strip().lower().split("?", 1)[0].rstrip("/")
            if re.search(r"(?:^|[^a-z0-9_])bot(?:$|[^a-z0-9_])", val) or val.endswith("_bot") or val.endswith("bot"):
                return True
    return False


def has_any_contact(row: dict[str, Any]) -> bool:
    cols = [
        "Телефон 1", "Телефон 2", "Телефон 3",
        "ВКонтакте", "WhatsApp 1", "WhatsApp 2",
        "Viber 1", "Viber 2", "Telegram 1", "Telegram 2",
        "YouTube", "Twitter",
    ]
    return any(str(row.get(c) or "").strip() for c in cols)


def matches_sites_rule(row: dict[str, Any]) -> bool:
    sites = [str(row.get(c) or "").strip() for c in ("Веб-сайт 1", "Веб-сайт 2", "Веб-сайт 3")]
    sites = [s for s in sites if s]
    if not sites:
        return True
    return any("yandex" in s.lower() or "ya.cc" in s.lower() for s in sites)


def read_uploaded_table(file_bytes: bytes, filename: str) -> pd.DataFrame:
    if filename.lower().endswith((".xlsx", ".xls")):
        df = pd.read_excel(io.BytesIO(file_bytes))
    else:
        df = None
        for enc in ("utf-8-sig", "utf-8", "cp1251"):
            try:
                df = pd.read_csv(io.BytesIO(file_bytes), sep=None, engine="python", encoding=enc)
                break
            except UnicodeDecodeError:
                continue
        if df is None:
            raise ValueError("Не удалось определить кодировку CSV-файла (пробовал UTF-8 и Windows-1251).")
    df.columns = [str(c).lstrip("\ufeff").strip() for c in df.columns]
    df = df.where(pd.notna(df), None)
    return df


def df_to_xlsx_bytes(
    rows: list[dict[str, Any]],
    columns: list[str],
    sheet_name: str = "Result",
) -> bytes:
    out = io.BytesIO()
    df = pd.DataFrame(rows, columns=columns) if rows else pd.DataFrame(columns=columns)
    with pd.ExcelWriter(out, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name=sheet_name[:31])
    return out.getvalue()


def parse_json_safe(raw_text: str) -> dict[str, Any]:
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_text.strip(), flags=re.IGNORECASE)
    return json.loads(cleaned)


def build_safe_html_report(
    header: str,
    comment: str,
    blocks: list[tuple[str, list[str]]],
    footer: str,
    max_len: int = 3900,
) -> str:
    lines = [header]
    if comment:
        lines.append(f"<i>{html.escape(comment)}</i>")
    lines.append("")

    cur_len = sum(len(x) + 1 for x in lines) + len(footer) + 16
    for title, items in blocks:
        if not items:
            continue
        prefix = f"• <b>{html.escape(title)}:</b> "
        chosen: list[str] = []
        running = len(prefix)
        for idx, item in enumerate(items):
            sep = "; " if chosen else ""
            if cur_len + running + len(sep) + len(item) > max_len:
                left = len(items) - idx
                chosen.append(f"… ещё {left}")
                break
            chosen.append(item)
            running += len(sep) + len(item)
        if chosen:
            line = prefix + "; ".join(chosen)
            lines.append(line)
            cur_len += len(line) + 1

    lines.append("")
    lines.append(footer)
    return "\n".join(lines)


# --- Контекстный анализ базы через Gemini ---

MODE_INSTRUCTIONS = {
    "reviews": """
УСЛУГА: Управление репутацией, написание положительных отзывов и поднятие рейтинга на картах (2ГИС, Яндекс.Карты и др.).
КТО НЕ ПОДХОДИТ (obvious_drop):
- Федеральные и крупные региональные сети (Бургер Кинг, Додо Пицца, Rostic's, Пятёрочка, Магнит, Суши-Маркет, Жизньмарт и аналогичные крупные сети в любой нише — автосервисы, цветы, клиники, салоны): маркетинг централизован, ЛПР на местах отзывы не покупают.
- Государственные и муниципальные учреждения (школы, поликлиники, администрации, МФЦ).
- Маркетплейсы, агрегаторы, банки, федеральные службы доставки.
ЧТО ВЫНЕСТИ В СПОРНЫЕ (questionable):
- Локальные городские мини-сети на 2–5 филиалов (возможно, собственник один и захочет поднять рейтинг на точках).
- Франшизные точки, где решения может принимать местный ИП.
- Компании с экстремально большим числом отзывов (> 800–1000), где точечные отзывы слабо влияют на рейтинг.
""",
    "sites": """
УСЛУГА: Разработка коммерческих сайтов и лендингов для бизнеса.
КТО НЕ ПОДХОДИТ (obvious_drop):
- Федеральные и крупные региональные сети в любой нише (даже если в карточке 2ГИС не указан сайт или стоит ссылка на Яндекс — у крупных брендов корпоративный сайт точно есть).
- Государственные и муниципальные организации.
- Крупные агрегаторы и маркетплейсы.
ЧТО ВЫНЕСТИ В СПОРНЫЕ (questionable):
- Локальные сети на 2–5 точек, у которых нет сайта или указана только страница Яндекс.Бизнеса (хорошие кандидаты, стоит уточнить у пользователя).
- Нестандартные организации в выгрузке (оптовые базы, склады, закрытые клубы), которым сайт может быть не нужен.
""",
    "bots": """
УСЛУГА: Разработка чат-ботов (Telegram, VK, MAX) для приёма заказов, записи клиентов, доставки и автоматизации.
КТО НЕ ПОДХОДИТ (obvious_drop):
- Крупные агрегаторы доставки и маркетплейсы (Яндекс.Еда, Delivery Club, Купер, Самокат, Wildberries, Ozon и т.п.).
- Федеральные сети с собственными мобильными приложениями и IT-отделами (Бургер Кинг, Додо, Rostic's, Пятёрочка и т.д.).
- Компании, у которых по описанию или ссылкам уже виден собственный бот/приложение.
- Государственные учреждения.
ЧТО ВЫНЕСТИ В СПОРНЫЕ (questionable):
- Локальные сети на 2–5 точек (кафе, доставки, цветочные, автосервисы, салоны) — им чат-бот отлично подходит, но стоит уточнить у пользователя.
- Компании, у которых в поле Telegram указан канал или группа (не бот).
- Нецелевые рубрики, случайно попавшие в парсинг (продуктовые ларьки без доставки, оптовики).
""",
}


async def analyze_with_gemini(
    rows: list[dict[str, Any]],
    mode: str,
    saved_drop_names: list[str],
    saved_keep_names: list[str],
) -> dict[str, Any]:
    grouped: dict[str, dict[str, Any]] = {}
    phone_to_names: dict[str, set[str]] = defaultdict(set)
    drop_set = set(saved_drop_names)
    keep_set = set(saved_keep_names)

    for r in rows:
        raw_name = str(r.get("Наименование") or "").strip()
        if not raw_name:
            continue
        n_name = normalize_name(raw_name)
        if not n_name or n_name in drop_set:
            continue

        rating_val = None
        try:
            if r.get("Рейтинг") is not None:
                rating_val = float(r.get("Рейтинг"))
        except (TypeError, ValueError):
            pass

        rev_val = None
        try:
            if r.get("Количество отзывов") is not None:
                rev_val = int(float(r.get("Количество отзывов")))
        except (TypeError, ValueError):
            pass

        if n_name not in grouped:
            grouped[n_name] = {
                "norm_name": n_name,
                "display_name": raw_name,
                "branches": 0,
                "desc": str(r.get("Описание") or "")[:90],
                "rubric": str(r.get("Рубрики") or "")[:90],
                "site": str(r.get("Веб-сайт 1") or "")[:80],
                "tg": str(r.get("Telegram 1") or "")[:60],
                "min_rating": rating_val,
                "max_reviews": rev_val,
                "already_approved": n_name in keep_set,
            }
        g = grouped[n_name]
        g["branches"] += 1
        if rating_val is not None and (g["min_rating"] is None or rating_val < g["min_rating"]):
            g["min_rating"] = rating_val
        if rev_val is not None and (g["max_reviews"] is None or rev_val > g["max_reviews"]):
            g["max_reviews"] = rev_val

        for pc in ("Телефон 1", "Телефон 2", "Телефон 3"):
            p = clean_phone_plus7(r.get(pc))
            if p:
                phone_to_names[p].add(raw_name)

    duplicate_phones = [
        {"phone": p, "companies": sorted(list(names))}
        for p, names in phone_to_names.items()
        if len(names) > 1
    ]

    if not gemini_client:
        return {
            "obvious_drop": [],
            "questionable": [],
            "duplicate_phones": duplicate_phones,
            "analyst_comment": "GEMINI_API_KEY не задан — сработал только поиск дублей номеров.",
        }

    # В приоритет отправляем компании с большим числом филиалов и отзывов
    items_for_ai = sorted(
        grouped.values(),
        key=lambda x: (x["branches"], x["max_reviews"] or 0),
        reverse=True,
    )[:350]
    mode_rules = MODE_INSTRUCTIONS.get(mode, MODE_INSTRUCTIONS["reviews"])

    prompt = f"""
Ты — умный аналитик B2B-базы лидов для холодной рассылки в Telegram.
Пользователь загрузил выгрузку из 2ГИС/Яндекс.Карт и выбрал направление: «{MODE_TITLES.get(mode, mode)}».

{mode_rules}

Сводка уникальных организаций из выгрузки:
{json.dumps(items_for_ai, ensure_ascii=False)}

Проанализируй нишу и каждую организацию с точки зрения продажи услуги «{MODE_TITLES.get(mode, mode)}»:
1. В `obvious_drop` добавь организации, которым точно нет смысла писать по этой услуге (крупные сети, агрегаторы, госучреждения и т.п.). Не включай сюда те, у которых `already_approved == true`.
2. В `questionable` добавь спорные случаи, где стоит спросить решение у пользователя (локальные мини-сети на 2–5 точек, франшизы, нецелевые рубрики, странные карточки).
3. В `analyst_comment` напиши 1–2 коротких предложения: какую нишу ты увидел в файле и на что обратил внимание под направление «{MODE_TITLES.get(mode, mode)}».

Используй точное значение `norm_name` из входных данных.
Верни строго JSON:
{{
  "analyst_comment": "краткий вывод аналитика",
  "obvious_drop": [{{"norm_name": "...", "display_name": "...", "reason": "почему не подходит"}}],
  "questionable": [{{"norm_name": "...", "display_name": "...", "reason": "в чём спорный момент"}}]
}}
"""

    try:
        resp = await gemini_client.aio.models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                temperature=0.1,
            ),
        )
        parsed = parse_json_safe(resp.text or "{}")
        obvious = [
            x for x in parsed.get("obvious_drop", [])
            if isinstance(x, dict) and str(x.get("norm_name") or "").strip()
        ]
        questionable = [
            x for x in parsed.get("questionable", [])
            if isinstance(x, dict) and str(x.get("norm_name") or "").strip()
        ]
        return {
            "analyst_comment": str(parsed.get("analyst_comment") or ""),
            "obvious_drop": obvious,
            "questionable": questionable,
            "duplicate_phones": duplicate_phones,
        }
    except Exception as e:
        logger.exception("Ошибка запроса к Gemini")
        return {
            "analyst_comment": f"Не удалось связаться с Gemini ({e}), продолжаем по базовым правилам.",
            "obvious_drop": [],
            "questionable": [],
            "duplicate_phones": duplicate_phones,
        }


async def interpret_user_reply_with_gemini(
    user_text: str,
    findings: dict[str, Any],
    mode: str,
) -> dict[str, Any]:
    if not gemini_client:
        return {
            "remove_norm_names": [x["norm_name"] for x in findings.get("obvious_drop", []) if x.get("norm_name")],
            "keep_norm_names": [],
            "duplicate_phone_action": "keep_first",
            "remember_choices": True,
        }

    prompt = f"""
Пользователь настраивает фильтрацию базы под услугу «{MODE_TITLES.get(mode, mode)}».
Найденные нецелевые сети, спорные моменты и дубли телефонов:
{json.dumps(findings, ensure_ascii=False)}

Ответ пользователя:
"{user_text}"

Переведи ответ пользователя в точные инструкции для скрипта и верни строго JSON:
{{
  "remove_norm_names": ["список norm_name, которые нужно ПОЛНОСТЬЮ УДАЛИТЬ"],
  "keep_norm_names": ["список norm_name из спорных/сетей, которые пользователь явно попросил ОСТАВИТЬ"],
  "duplicate_phone_action": "remove_all" | "keep_first" | "keep_all",
  "remember_choices": true
}}

Правила:
- Если пользователь пишет "убери всё / убери все сети и спорные" -> включи в remove_norm_names все norm_name из obvious_drop и questionable.
- Если пишет "убери только крупные/нецелевые, спорные оставь" -> в remove_norm_names только obvious_drop, а questionable в keep_norm_names.
- Если назвал конкретные компании ("Бургер Кинг убери, а Суши-маркет оставь") -> распредели их соответственно.
- По duplicate_phone_action: "remove_all" если просит удалить дубли номеров, "keep_first" если оставить по одному контакту на номер, "keep_all" если не трогать.
"""

    try:
        resp = await gemini_client.aio.models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                temperature=0.0,
            ),
        )
        return parse_json_safe(resp.text or "{}")
    except Exception:
        logger.exception("Ошибка разбора ответа пользователя через Gemini")
        return {
            "remove_norm_names": [x["norm_name"] for x in findings.get("obvious_drop", []) if x.get("norm_name")],
            "keep_norm_names": [],
            "duplicate_phone_action": "keep_first",
            "remember_choices": True,
        }


# --- Финальная обработка Этапа 1 и Этапа 2 ---

def finalize_parser_rows(
    rows: list[dict[str, Any]],
    mode: str,
    rating_max: float,
    remove_norm_names: set[str],
    duplicate_phone_action: str,
) -> tuple[list[dict[str, str]], list[str], dict[str, int]]:
    stats = {"total": len(rows)}

    filtered = [
        r for r in rows
        if normalize_name(r.get("Наименование")) not in remove_norm_names
    ]
    stats["after_chains"] = len(filtered)

    mode_rows = []
    for r in filtered:
        if mode == "reviews":
            try:
                rating = float(r.get("Рейтинг"))
            except (TypeError, ValueError):
                continue
            if rating > rating_max or not has_any_contact(r):
                continue
        elif mode == "sites":
            if not matches_sites_rule(r):
                continue
        elif mode == "bots":
            if is_bot_telegram(r):
                continue
        mode_rows.append(r)

    stats["after_mode"] = len(mode_rows)

    seen_branches: set[str] = set()
    deduped_branches: list[dict[str, Any]] = []
    for r in mode_rows:
        n_name = normalize_name(r.get("Наименование"))
        p1 = clean_phone_plus7(r.get("Телефон 1")) or ""
        s1 = str(r.get("Веб-сайт 1") or "").strip().lower()
        key = f"{n_name}|{p1 or s1 or n_name}"
        if key in seen_branches:
            continue
        seen_branches.add(key)
        deduped_branches.append(r)

    if duplicate_phone_action in ("remove_all", "keep_first"):
        phone_counts: dict[str, int] = defaultdict(int)
        for r in deduped_branches:
            p = clean_phone_plus7(r.get("Телефон 1"))
            if p:
                phone_counts[p] += 1

        seen_dup_phones: set[str] = set()
        clean_rows: list[dict[str, Any]] = []
        for r in deduped_branches:
            p = clean_phone_plus7(r.get("Телефон 1"))
            if p and phone_counts[p] > 1:
                if duplicate_phone_action == "remove_all":
                    continue
                if duplicate_phone_action == "keep_first":
                    if p in seen_dup_phones:
                        continue
                    seen_dup_phones.add(p)
            clean_rows.append(r)
        deduped_branches = clean_rows

    stats["after_dedup"] = len(deduped_branches)

    usernames: list[dict[str, str]] = []
    phones: list[str] = []
    seen_u: set[str] = set()
    seen_p: set[str] = set()

    for r in deduped_branches:
        company = str(r.get("Наименование") or "").strip()
        u = None
        for tc in ("Telegram 1", "Telegram 2"):
            u = extract_username(r.get(tc))
            if u:
                break

        if u:
            ul = u.lower()
            if ul not in seen_u:
                seen_u.add(ul)
                usernames.append({
                    "username": f"@{u}",
                    "company": company,
                    "phone": "",
                    "lastseen": "",
                    "source": "parser",
                })
            continue

        phone_found = None
        for pc in ("Телефон 1", "Телефон 2", "Телефон 3"):
            p = clean_phone_plus7(r.get(pc))
            if p:
                phone_found = p
                break
        if not phone_found:
            for tc in ("Telegram 1", "Telegram 2"):
                p = clean_phone_plus7(r.get(tc))
                if p:
                    phone_found = p
                    break

        if phone_found and phone_found not in seen_p:
            seen_p.add(phone_found)
            phones.append(phone_found)

    stats["usernames"] = len(usernames)
    stats["phones"] = len(phones)
    return usernames, phones, stats


def is_recent_entry(row: pd.Series, max_days: float) -> bool:
    activated = row.get("activated")
    if activated is None or pd.isna(activated) or str(activated).strip().lower() != "yes":
        return False

    lastseen_raw = row.get("lastseen")
    lastseen = "" if (lastseen_raw is None or pd.isna(lastseen_raw)) else str(lastseen_raw).strip().lower()
    if "long time ago" in lastseen or "within a month" in lastseen:
        return False
    if "online" in lastseen or "recently" in lastseen or "within a week" in lastseen:
        return True

    try:
        ad = float(row.get("activedays"))
        if not pd.isna(ad):
            return ad <= max_days
    except (TypeError, ValueError):
        pass
    return False


def process_checknumber_df(
    df_check: pd.DataFrame,
    pending_usernames: list[dict[str, str]],
    max_days: float,
) -> tuple[list[dict[str, str]], list[dict[str, Any]], dict[str, int]]:
    recent_df = df_check[df_check.apply(lambda r: is_recent_entry(r, max_days), axis=1)].copy()
    final_u = list(pending_usernames)
    seen_u = {x["username"].lstrip("@").lower() for x in final_u}

    final_p: list[dict[str, Any]] = []
    seen_p: set[str] = set()

    for _, row in recent_df.iterrows():
        n_val = row.get("number")
        if isinstance(n_val, float) and n_val.is_integer():
            n_val = int(n_val)
        raw_num = re.sub(r"\D", "", "" if (n_val is None or pd.isna(n_val)) else str(n_val))
        phone = f"+{raw_num}" if raw_num else ""

        u_val = row.get("username")
        u_raw = "" if (u_val is None or pd.isna(u_val)) else str(u_val).strip().lstrip("@")
        ls_val = row.get("lastseen")
        ls_str = "" if (ls_val is None or pd.isna(ls_val)) else str(ls_val)
        ad_val = row.get("activedays")
        ad_out = "" if (ad_val is None or pd.isna(ad_val)) else ad_val

        if u_raw:
            ul = u_raw.lower()
            if ul not in seen_u:
                seen_u.add(ul)
                final_u.append(
                    {
                        "username": f"@{u_raw}",
                        "company": "",
                        "phone": phone,
                        "lastseen": ls_str,
                        "source": "checknumber",
                    }
                )
        elif phone and phone not in seen_p:
            seen_p.add(phone)
            final_p.append(
                {
                    "phone": phone,
                    "lastseen": ls_str,
                    "activedays": ad_out,
                }
            )

    return final_u, final_p, {
        "recent_ok": len(recent_df),
        "final_u": len(final_u),
        "final_p": len(final_p),
    }


# --- Клавиатуры и хендлеры Telegram ---

def render_start_text(cfg: dict[str, Any]) -> str:
    mem_count = len(cfg.get("saved_drop_names", []))
    ai_status = "подключён" if gemini_client else "не задан GEMINI_API_KEY"
    return (
        f"Направление: {MODE_TITLES[cfg['mode']]} | Gemini: {ai_status}\n"
        f"В памяти исключённых сетей: {mem_count} (очистить: /clear_memory).\n\n"
        f"Выбери направление и загрузи выгрузку из парсера (или просто кинь файл в чат)."
    )


def main_keyboard(cfg: dict[str, Any]) -> InlineKeyboardMarkup:
    mode = cfg["mode"]
    mode_buttons = {
        "reviews": "⭐ Отзывы",
        "sites": "🌐 Сайты",
        "bots": "🤖 Боты",
    }

    if mode == "reviews":
        top_row = [
            InlineKeyboardButton(text=f"Режим: {mode_buttons[mode]}", callback_data="cycle_mode"),
            InlineKeyboardButton(text=f"📊 Рейтинг ≤ {cfg['rating_max']}", callback_data="cycle_rating"),
        ]
    else:
        top_row = [
            InlineKeyboardButton(text=f"Направление: {mode_buttons[mode]}", callback_data="cycle_mode"),
        ]

    return InlineKeyboardMarkup(
        inline_keyboard=[
            top_row,
            [InlineKeyboardButton(text="📥 1. Загрузить файл парсера", callback_data="upload_parser")],
            [InlineKeyboardButton(text="🔍 2. Загрузить отчёт CheckNumber", callback_data="upload_check")],
        ]
    )


def clarification_keyboard() -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [InlineKeyboardButton(text="🗑 Убрать всё найденное и дубли", callback_data="act:drop_all")],
            [InlineKeyboardButton(text="✂️ Убрать сети, спорное оставить", callback_data="act:drop_obvious")],
            [InlineKeyboardButton(text="✅ Не удалять, схлопнуть филиалы", callback_data="act:keep_all")],
        ]
    )


async def send_stage1_result(
    target_message: Message,
    user_id: int,
    remove_norm_names: set[str],
    keep_norm_names: set[str],
    dup_action: str,
    remember: bool = True,
) -> None:
    cfg = get_user_session(user_id)
    saved_drop = {x for x in cfg.get("saved_drop_names", []) if x}
    saved_keep = {x for x in cfg.get("saved_keep_names", []) if x}
    remove_clean = {normalize_name(x) for x in remove_norm_names if normalize_name(x)}
    keep_clean = {normalize_name(x) for x in keep_norm_names if normalize_name(x)}

    if remember:
        saved_drop = (saved_drop | remove_clean) - keep_clean
        saved_keep = (saved_keep | keep_clean) - remove_clean

    effective_remove = (saved_drop | remove_clean) - keep_clean

    usernames, phones, stats = finalize_parser_rows(
        rows=cfg.get("draft_rows", []),
        mode=cfg["mode"],
        rating_max=float(cfg["rating_max"]),
        remove_norm_names=effective_remove,
        duplicate_phone_action=dup_action,
    )
    cfg = update_user_session(
        user_id,
        {
            "pending_usernames": usernames,
            "draft_rows": [],
            "ai_findings": {},
            "saved_drop_names": sorted(list(saved_drop)),
            "saved_keep_names": sorted(list(saved_keep)),
        },
    )

    phones_xlsx = df_to_xlsx_bytes(
        [{"phone": p} for p in phones],
        columns=["phone"],
        sheet_name="phones_plus7",
    )
    await target_message.answer_document(
        BufferedInputFile(phones_xlsx, filename="phones_for_checknumber.xlsx"),
        caption=(
            f"Этап 1 готов ({MODE_TITLES[cfg['mode']]}).\n"
            f"Строк в файле: {stats['total']} → после сетей/памяти: {stats['after_chains']} → "
            f"после фильтра ветки и дублей: {stats['after_dedup']}\n"
            f"Отложено @username: {stats['usernames']}\n"
            f"Номеров +7 для CheckNumber: {stats['phones']}\n\n"
            f"Закинь этот файл на checknumber.ai и пришли результат (Этап 2)."
        ),
        reply_markup=main_keyboard(cfg),
    )


async def run_parser_pipeline(message: Message, state: FSMContext, df: pd.DataFrame) -> None:
    if "Наименование" not in df.columns:
        await message.answer(
            "Не вижу столбец «Наименование» в этом файле. "
            "Проверь, что загрузил выгрузку парсера 2ГИС (.csv или .xlsx)."
        )
        return

    cfg = get_user_session(message.from_user.id)
    mode = cfg["mode"]
    wait_msg = await message.answer(
        f"Анализирую компании через Gemini под направление «{MODE_TITLES[mode]}»..."
    )

    rows = df.to_dict(orient="records")
    findings = await analyze_with_gemini(
        rows=rows,
        mode=mode,
        saved_drop_names=cfg.get("saved_drop_names", []),
        saved_keep_names=cfg.get("saved_keep_names", []),
    )

    obvious = findings.get("obvious_drop", [])
    questionable = findings.get("questionable", [])
    dup_phones = findings.get("duplicate_phones", [])
    comment = findings.get("analyst_comment", "")

    update_user_session(
        message.from_user.id,
        {"draft_rows": rows, "ai_findings": findings},
    )

    if not obvious and not questionable and not dup_phones:
        await wait_msg.delete()
        await state.clear()
        await send_stage1_result(message, message.from_user.id, set(), set(), "keep_first")
        return

    blocks: list[tuple[str, list[str]]] = [
        (
            f"Нецелевые / крупные сети ({len(obvious)})",
            [
                f"{html.escape(str(x.get('display_name', '')))} ({html.escape(str(x.get('reason', '')))})"
                for x in obvious[:25]
            ],
        ),
        (
            f"Спорные моменты ({len(questionable)})",
            [
                f"{html.escape(str(x.get('display_name', '')))} ({html.escape(str(x.get('reason', '')))})"
                for x in questionable[:25]
            ],
        ),
        (
            f"Один номер у разных названий ({len(dup_phones)})",
            [
                f"{html.escape(d['phone'])} → {html.escape(', '.join(d['companies'][:3]))}"
                for d in dup_phones[:15]
            ],
        ),
    ]
    text_out = build_safe_html_report(
        header=f"<b>Анализ под направление «{html.escape(MODE_TITLES[mode])}»:</b>",
        comment=comment,
        blocks=blocks,
        footer="Нажми кнопку ниже или напиши текстом, что убрать, а что оставить:",
    )

    await wait_msg.edit_text(text_out, reply_markup=clarification_keyboard(), parse_mode="HTML")
    await state.set_state(FlowState.waiting_clarification)


async def run_checknumber_pipeline(message: Message, state: FSMContext, df_check: pd.DataFrame) -> None:
    cols_lower = {c.lower() for c in df_check.columns}
    if not {"number", "activated"}.issubset(cols_lower):
        await message.answer(
            "Не вижу колонки number и activated. "
            "Проверь, что загрузил отчёт с checknumber.ai (.csv или .xlsx)."
        )
        return

    cfg = get_user_session(message.from_user.id)
    final_u, final_p, stats = process_checknumber_df(
        df_check,
        pending_usernames=cfg.get("pending_usernames", []),
        max_days=float(cfg.get("max_days", 7.0)),
    )
    update_user_session(message.from_user.id, {"pending_usernames": []})
    await state.clear()

    u_xlsx = df_to_xlsx_bytes(
        final_u,
        columns=["username", "company", "phone", "lastseen", "source"],
        sheet_name="usernames",
    )
    p_xlsx = df_to_xlsx_bytes(
        final_p,
        columns=["phone", "lastseen", "activedays"],
        sheet_name="phones_recent",
    )

    await message.answer_document(
        BufferedInputFile(u_xlsx, filename="usernames_ready.xlsx"),
        caption=f"Готово! Все актуальные @username (включая отложенные): {stats['final_u']}",
    )
    await message.answer_document(
        BufferedInputFile(p_xlsx, filename="phones_ready.xlsx"),
        caption=(
            f"Готово! Номера +7 без юзернейма (активны и заходили ≤ {int(cfg.get('max_days', 7))} дн. / online / recently): "
            f"{stats['final_p']} (всего свежих в отчёте: {stats['recent_ok']})."
        ),
        reply_markup=main_keyboard(cfg),
    )


@router.message(CommandStart())
async def cmd_start(message: Message, state: FSMContext) -> None:
    await state.clear()
    cfg = get_user_session(message.from_user.id)
    await message.answer(render_start_text(cfg), reply_markup=main_keyboard(cfg))


@router.message(Command("clear_memory"))
async def cmd_clear_memory(message: Message) -> None:
    cfg = update_user_session(message.from_user.id, {"saved_drop_names": [], "saved_keep_names": []})
    await message.answer("Память сохранённых сетей и исключений очищена.", reply_markup=main_keyboard(cfg))


@router.callback_query(F.data == "cycle_mode")
async def on_cycle_mode(call: CallbackQuery) -> None:
    order = ["reviews", "sites", "bots"]
    cfg = get_user_session(call.from_user.id)
    nxt = order[(order.index(cfg["mode"]) + 1) % len(order)]
    cfg = update_user_session(call.from_user.id, {"mode": nxt})
    try:
        if call.message and call.message.text and call.message.text.startswith("Направление:"):
            await call.message.edit_text(render_start_text(cfg), reply_markup=main_keyboard(cfg))
        elif call.message:
            await call.message.edit_reply_markup(reply_markup=main_keyboard(cfg))
    except TelegramBadRequest:
        pass
    await call.answer(f"Направление: {MODE_TITLES[nxt]}")


@router.callback_query(F.data == "cycle_rating")
async def on_cycle_rating(call: CallbackQuery) -> None:
    thresholds = [4.5, 4.6, 4.7]
    cfg = get_user_session(call.from_user.id)
    cur = float(cfg.get("rating_max", 4.6))
    nxt = thresholds[(thresholds.index(cur) + 1) % len(thresholds)] if cur in thresholds else 4.6
    cfg = update_user_session(call.from_user.id, {"rating_max": nxt})
    try:
        await call.message.edit_reply_markup(reply_markup=main_keyboard(cfg))
    except TelegramBadRequest:
        pass
    await call.answer(f"Порог рейтинга: ≤ {nxt}")


@router.callback_query(F.data == "upload_parser")
async def on_upload_parser(call: CallbackQuery, state: FSMContext) -> None:
    cfg = get_user_session(call.from_user.id)
    await state.set_state(FlowState.waiting_parser_file)
    await call.message.answer(
        f"Режим: {MODE_TITLES[cfg['mode']]}. Пришли файл выгрузки из парсера (.csv или .xlsx)."
    )
    await call.answer()


@router.callback_query(F.data == "upload_check")
async def on_upload_check(call: CallbackQuery, state: FSMContext) -> None:
    await state.set_state(FlowState.waiting_check_file)
    await call.message.answer("Пришли файл отчёта из CheckNumber (.csv или .xlsx).")
    await call.answer()


async def download_and_read(message: Message) -> pd.DataFrame | None:
    try:
        buf = io.BytesIO()
        await message.bot.download(message.document, destination=buf)
        return read_uploaded_table(buf.getvalue(), message.document.file_name or "table.csv")
    except Exception as e:
        logger.exception("Ошибка чтения файла")
        await message.answer(f"Не смог прочитать файл: {e}")
        return None


@router.message(FlowState.waiting_parser_file, F.document)
async def handle_parser_file(message: Message, state: FSMContext) -> None:
    df = await download_and_read(message)
    if df is not None:
        await run_parser_pipeline(message, state, df)


@router.message(FlowState.waiting_check_file, F.document)
async def handle_check_file(message: Message, state: FSMContext) -> None:
    df_check = await download_and_read(message)
    if df_check is not None:
        await run_checknumber_pipeline(message, state, df_check)


@router.message(F.document)
async def handle_any_document(message: Message, state: FSMContext) -> None:
    """Автоматически определяет тип таблицы, если файл отправлен без нажатия кнопки."""
    df = await download_and_read(message)
    if df is None:
        return
    cols_lower = {c.lower() for c in df.columns}
    if {"number", "activated"}.issubset(cols_lower):
        await run_checknumber_pipeline(message, state, df)
    else:
        await run_parser_pipeline(message, state, df)


@router.callback_query(FlowState.waiting_clarification, F.data.startswith("act:"))
async def handle_clarification_button(call: CallbackQuery, state: FSMContext) -> None:
    action = call.data.split(":", 1)[1]
    cfg = get_user_session(call.from_user.id)
    findings = cfg.get("ai_findings", {})

    obvious_set = {x["norm_name"] for x in findings.get("obvious_drop", []) if x.get("norm_name")}
    quest_set = {x["norm_name"] for x in findings.get("questionable", []) if x.get("norm_name")}

    if action == "drop_all":
        remove_names = obvious_set | quest_set
        keep_names = set()
        dup_action = "remove_all"
    elif action == "drop_obvious":
        remove_names = obvious_set
        keep_names = quest_set
        dup_action = "keep_first"
    else:
        remove_names = set()
        keep_names = obvious_set | quest_set
        dup_action = "keep_first"

    await state.clear()
    try:
        await call.message.edit_reply_markup(reply_markup=None)
    except TelegramBadRequest:
        pass
    await call.answer("Принято, собираю файл...")
    await send_stage1_result(
        call.message,
        call.from_user.id,
        remove_norm_names=remove_names,
        keep_norm_names=keep_names,
        dup_action=dup_action,
        remember=True,
    )


@router.message(FlowState.waiting_clarification, F.text)
async def handle_clarification_text(message: Message, state: FSMContext) -> None:
    cfg = get_user_session(message.from_user.id)
    findings = cfg.get("ai_findings", {})
    await message.answer("Применяю твои правила...")
    decision = await interpret_user_reply_with_gemini(message.text, findings, mode=cfg["mode"])

    remove_names = set(decision.get("remove_norm_names", []))
    keep_names = set(decision.get("keep_norm_names", []))
    dup_action = decision.get("duplicate_phone_action", "keep_first")
    remember = bool(decision.get("remember_choices", True))

    await state.clear()
    await send_stage1_result(
        message,
        message.from_user.id,
        remove_norm_names=remove_names,
        keep_norm_names=keep_names,
        dup_action=dup_action,
        remember=remember,
    )


async def main() -> None:
    if not BOT_TOKEN:
        raise RuntimeError("Не задана переменная окружения BOT_TOKEN")
    if not ADMIN_ID_RAW or not ADMIN_ID_RAW.isdigit():
        raise RuntimeError("Не задана корректная переменная окружения ADMIN_ID (числовой Telegram ID)")
    if not GEMINI_API_KEY:
        logger.warning("GEMINI_API_KEY не задан — бот запустится без ИИ-анализа сетей.")

    admin_id = int(ADMIN_ID_RAW)
    auth = OwnerOnlyMiddleware(admin_id)

    bot = Bot(token=BOT_TOKEN)
    dp = Dispatcher()
    dp.message.outer_middleware(auth)
    dp.callback_query.outer_middleware(auth)
    dp.include_router(router)
    logger.info("Бот запущен (ADMIN_ID=%s, модель Gemini: %s)", admin_id, GEMINI_MODEL)
    await dp.start_polling(bot)


if __name__ == "__main__":
    asyncio.run(main())
