import asyncio
import gzip
import html
import io
import json
import logging
import os
import re
import time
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
    LinkPreviewOptions,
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
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
GEMINI_TIMEOUT_SEC = float(os.getenv("GEMINI_TIMEOUT_SEC", "45").strip() or "45")
GEMINI_MAX_ITEMS = int(os.getenv("GEMINI_MAX_ITEMS", "120").strip() or "120")
STATE_FILE = "sessions_state.json"

gemini_client = genai.Client(api_key=GEMINI_API_KEY) if GEMINI_API_KEY else None

MODE_TITLES = {
    "reviews": "Отзывы и рейтинг",
    "sites": "Создание сайтов",
    "bots": "Разработка ботов",
    "both": "Сайты + Отзывы",
}

PHONE_COLS = ("Телефон 1", "Телефон 2", "Телефон 3")
SITE_COLS = ("Веб-сайт 1", "Веб-сайт 2", "Веб-сайт 3")
TG_COLS = ("Telegram 1", "Telegram 2", "Telegram 3")

CONTACT_COLS = (
    "Телефон 1", "Телефон 2", "Телефон 3",
    "E-mail", "E-mail 1", "E-mail 2", "E-mail 3",
    "ВКонтакте", "ВКонтакте 1", "ВКонтакте 2", "ВКонтакте 3",
    "WhatsApp 1", "WhatsApp 2", "WhatsApp 3",
    "Viber 1", "Viber 2", "Viber 3",
    "Telegram 1", "Telegram 2", "Telegram 3",
    "Instagram 1", "Instagram 2", "Instagram 3",
    "Facebook 1", "Facebook 2", "Facebook 3",
    "YouTube", "YouTube 1", "YouTube 2", "YouTube 3",
    "Twitter", "Twitter 1", "Twitter 2", "Twitter 3",
    "Skype 1", "Skype 2", "Skype 3",
)

KEEP_COLS = (
    "Наименование",
    "Рейтинг",
    "Количество отзывов",
) + SITE_COLS + CONTACT_COLS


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


# --- Хранилище сессий и сжатых черновиков ---

def _draft_path(user_id: int) -> str:
    return f"draft_{user_id}.json.gz"


def save_draft_rows(user_id: int, rows: list[dict[str, Any]]) -> None:
    path = _draft_path(user_id)
    tmp_path = f"{path}.tmp"
    payload = json.dumps(rows, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    with gzip.open(tmp_path, "wb", compresslevel=6) as f:
        f.write(payload)
    os.replace(tmp_path, path)


def load_draft_rows(user_id: int) -> list[dict[str, Any]]:
    path = _draft_path(user_id)
    if not os.path.exists(path):
        return []
    try:
        with gzip.open(path, "rb") as f:
            return json.loads(f.read().decode("utf-8"))
    except Exception:
        logger.exception("Не удалось прочитать %s", path)
        return []


def clear_draft_rows(user_id: int) -> None:
    path = _draft_path(user_id)
    if os.path.exists(path):
        try:
            os.remove(path)
        except OSError:
            pass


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
        json.dump(data, f, ensure_ascii=False, separators=(",", ":"))
    os.replace(tmp_file, STATE_FILE)


def get_user_session(user_id: int) -> dict[str, Any]:
    data = load_all_sessions()
    uid = str(user_id)
    if uid not in data:
        data[uid] = {
            "mode": "reviews",
            "pending_mode": "reviews",
            "rating_max": 4.6,
            "max_days": 7.0,
            "pending_usernames": [],
            "phone_direction_map": {},
            "ai_findings": {},
            "saved_drop_names": [],
            "saved_keep_names": [],
        }
        save_all_sessions(data)
    elif "draft_rows" in data[uid]:
        data[uid].pop("draft_rows", None)
        save_all_sessions(data)
    return data[uid]


def update_user_session(user_id: int, patch: dict[str, Any]) -> dict[str, Any]:
    data = load_all_sessions()
    uid = str(user_id)
    current = get_user_session(user_id)
    current.update(patch)
    current.pop("draft_rows", None)
    data[uid] = current
    save_all_sessions(data)
    return current


# --- Утилиты очистки и парсинга полей ---

def normalize_name(name: Any) -> str:
    s = str(name or "").lower().replace("ё", "е")
    s = re.sub(r"\b(ооо|ип|ао|зао|пао)\b", " ", s)
    s = re.sub(r"[^a-zа-я0-9]+", " ", s).strip()
    return re.sub(r"\s+", " ", s)


def parse_float_safe(raw: Any) -> float | None:
    if raw is None or (isinstance(raw, float) and pd.isna(raw)):
        return None
    s = str(raw).strip().replace(",", ".")
    if not s:
        return None
    try:
        return float(s)
    except ValueError:
        return None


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


def normalize_checknumber_phone(raw: Any) -> str:
    p = clean_phone_plus7(raw)
    if p:
        return p
    if isinstance(raw, float) and raw.is_integer():
        raw = int(raw)
    digits = re.sub(r"\D", "", "" if (raw is None or pd.isna(raw)) else str(raw))
    return f"+{digits}" if digits else ""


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


def extract_row_phone(row: dict[str, Any]) -> str | None:
    for pc in PHONE_COLS:
        p = clean_phone_plus7(row.get(pc))
        if p:
            return p
    for tc in TG_COLS:
        p = clean_phone_plus7(row.get(tc))
        if p:
            return p
    return None


def extract_row_username(row: dict[str, Any]) -> str | None:
    for tc in TG_COLS:
        u = extract_username(row.get(tc))
        if u:
            return u
    return None


def is_bot_telegram(row: dict[str, Any]) -> bool:
    for col in TG_COLS:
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
    return any(str(row.get(c) or "").strip() for c in CONTACT_COLS)


def is_yandex_business_url(url: str) -> bool:
    """True только для страничек Яндекс.Бизнеса/Карт/Турбо, но не для UTM-меток, Дзена или yandexcloud."""
    u = url.strip().lower()
    if not u:
        return False
    base = u.split("?", 1)[0].split("#", 1)[0]
    no_scheme = re.sub(r"^https?://", "", base)
    host = no_scheme.split("/", 1)[0]
    path = "/" + no_scheme.split("/", 1)[1] if "/" in no_scheme else ""

    if host == "clients.site" or host.endswith(".clients.site"):
        return True
    if host == "turbo.site" or host.endswith(".turbo.site"):
        return True
    if host == "ya.cc" or host.endswith(".ya.cc"):
        return True
    if "business.yandex." in host or "sprav.yandex." in host:
        return True
    if re.search(r"(^|\.)yandex\.(ru|com|by|kz)$", host):
        if any(path.startswith(p) for p in ("/maps", "/sprav", "/profile", "/business")):
            return True
    return False


def matches_sites_rule(row: dict[str, Any]) -> bool:
    """True — если сайта нет вообще либо все ссылки ведут только на странички Яндекс.Бизнеса/Турбо."""
    sites = [str(row.get(c) or "").strip() for c in SITE_COLS]
    sites = [s for s in sites if s]
    if not sites:
        return True
    return all(is_yandex_business_url(s) for s in sites)


def has_real_site(row: dict[str, Any]) -> bool:
    """True — если есть хотя бы один полноценный сайт (не Яндекс.Бизнес/Турбо)."""
    return not matches_sites_rule(row)


def trim_rows_for_storage(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    trimmed: list[dict[str, Any]] = []
    for r in rows:
        item = {
            k: r[k]
            for k in KEEP_COLS
            if k in r and r[k] is not None and str(r[k]).strip() != ""
        }
        if item:
            trimmed.append(item)
    return trimmed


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


def phones_to_txt_bytes(phones: list[str]) -> bytes:
    """Один номер на строку (UTF-8, без заголовка) для загрузки на checknumber.ai."""
    return ("\n".join(phones) + ("\n" if phones else "")).encode("utf-8")


def phones_to_csv_bytes(phones: list[str]) -> bytes:
    """CSV с одним столбцом phone (UTF-8, без BOM) для загрузки на checknumber.ai."""
    return ("\n".join(["phone"] + phones) + "\n").encode("utf-8")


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
- Федеральные и крупные региональные сети (Бургер Кинг, Додо Пицца, Rostic's, Пятёрочка, Магнит, Суши-Маркет, Жизньмарт и аналогичные крупные сети в любой нише — автосервисы, детейлинги, цветы, клиники, салоны): маркетинг централизован, ЛПР на местах отзывы не покупают.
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
- Локальные сети на 2–5 точек (кафе, доставки, цветочные, автосервисы, детейлинги, салоны) — им чат-бот отлично подходит, но стоит уточнить у пользователя.
- Компании, у которых в поле Telegram указан канал или группа (не бот).
- Нецелевые рубрики, случайно попавшие в парсинг (продуктовые ларьки без доставки, оптовики).
""",
    "both": """
УСЛУГА: Комбинированный отбор сразу под два направления:
1) Создание сайтов — для организаций без сайта или только со ссылкой Яндекс.Бизнеса/Турбо.
2) Отзывы и поднятие рейтинга — для организаций, у которых уже есть полноценный сайт, но рейтинг ниже порога.
КТО НЕ ПОДХОДИТ (obvious_drop):
- Федеральные и крупные региональные сети в любой нише (в том числе крупные федеральные авто-/детейлинг-франшизы, автодилеры с десятками центров и т.п.): у них свой корпоративный сайт и централизованный маркетинг.
- Государственные и муниципальные учреждения.
- Крупные агрегаторы и маркетплейсы.
ЧТО ВЫНЕСТИ В СПОРНЫЕ (questionable):
- Локальные мини-сети и франшизные студии на 2–5 точек (стоит уточнить у пользователя).
- Нецелевые рубрики, случайно попавшие в парсинг (например, продажа автохимии/запчастей, мойки самообслуживания, склады).
- Компании с экстремально большим числом отзывов (> 800–1000) в ветке отзывов.
""",
}


def build_compact_grouping(
    rows: list[dict[str, Any]],
    saved_drop_names: list[str],
    saved_keep_names: list[str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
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

        rating_val = parse_float_safe(r.get("Рейтинг"))
        rev_f = parse_float_safe(r.get("Количество отзывов"))
        rev_val = int(rev_f) if rev_f is not None else None
        site_present = has_real_site(r)

        if n_name not in grouped:
            grouped[n_name] = {
                "norm_name": n_name,
                "display_name": raw_name,
                "branches": 0,
                "has_site": site_present,
                "min_rating": rating_val,
                "max_reviews": rev_val,
                "already_approved": n_name in keep_set,
            }
        g = grouped[n_name]
        g["branches"] += 1
        if site_present:
            g["has_site"] = True
        if rating_val is not None and (g["min_rating"] is None or rating_val < g["min_rating"]):
            g["min_rating"] = rating_val
        if rev_val is not None and (g["max_reviews"] is None or rev_val > g["max_reviews"]):
            g["max_reviews"] = rev_val

        for pc in PHONE_COLS:
            p = clean_phone_plus7(r.get(pc))
            if p:
                phone_to_names[p].add(raw_name)

    duplicate_phones = [
        {"phone": p, "companies": sorted(list(names))}
        for p, names in phone_to_names.items()
        if len(names) > 1
    ]
    items_for_ai = sorted(
        grouped.values(),
        key=lambda x: (x["branches"], x["max_reviews"] or 0),
        reverse=True,
    )[:GEMINI_MAX_ITEMS]
    return items_for_ai, duplicate_phones


async def analyze_with_gemini(
    rows: list[dict[str, Any]],
    mode: str,
    saved_drop_names: list[str],
    saved_keep_names: list[str],
) -> dict[str, Any]:
    t0 = time.perf_counter()
    items_for_ai, duplicate_phones = await asyncio.to_thread(
        build_compact_grouping,
        rows,
        saved_drop_names,
        saved_keep_names,
    )
    logger.info(
        "Сводка готова за %.2fс: %d позиций для AI, %d дублей телефонов",
        time.perf_counter() - t0,
        len(items_for_ai),
        len(duplicate_phones),
    )

    if not gemini_client:
        return {
            "obvious_drop": [],
            "questionable": [],
            "duplicate_phones": duplicate_phones,
            "analyst_comment": "GEMINI_API_KEY не задан — сработал только поиск дублей номеров.",
        }

    compact_lines = [
        (
            f"{x['norm_name']} | {x['display_name']} | фил:{x['branches']} | "
            f"сайт:{'да' if x['has_site'] else 'нет'} | отз:{x['max_reviews'] or 0}"
            f"{' | одобрено' if x['already_approved'] else ''}"
        )
        for x in items_for_ai
    ]
    mode_rules = MODE_INSTRUCTIONS.get(mode, MODE_INSTRUCTIONS["reviews"])

    prompt = f"""
Ты — аналитик B2B-базы лидов из 2ГИС/Яндекс.Карт. Направление: «{MODE_TITLES.get(mode, mode)}».
{mode_rules}
ВАЖНО: общие названия вроде «Автомойка», «Автосервис», «Студия детейлинга», «Детейлинг-центр», «Детейлинг-студия», «СТО», «Гараж», «Шиномонтажная мастерская» — это НЕ единая сеть, а разные мелкие бизнесы с одинаковым заголовком. НЕ добавляй их в obvious_drop и questionable!

Топ-{len(compact_lines)} повторяющихся организаций (формат: norm_name | название | филиалов | есть_сайт | макс_отзывов):
{chr(10).join(compact_lines)}

Верни строго короткий JSON (до 20 самых важных пунктов в каждом списке, используй точный norm_name до первой |):
{{
  "analyst_comment": "1-2 коротких предложения по нише",
  "obvious_drop": [{{"norm_name": "...", "display_name": "...", "reason": "кратко"}}],
  "questionable": [{{"norm_name": "...", "display_name": "...", "reason": "кратко"}}]
}}
"""
    logger.info(
        "Отправляю запрос в Gemini (%s), длина промпта: %d символов, таймаут: %.0fс",
        GEMINI_MODEL,
        len(prompt),
        GEMINI_TIMEOUT_SEC,
    )
    t_ai = time.perf_counter()
    try:
        resp = await asyncio.wait_for(
            gemini_client.aio.models.generate_content(
                model=GEMINI_MODEL,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    temperature=0.1,
                    max_output_tokens=2048,
                ),
            ),
            timeout=GEMINI_TIMEOUT_SEC,
        )
        logger.info("Gemini ответил за %.2fс", time.perf_counter() - t_ai)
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
    except asyncio.TimeoutError:
        logger.error("Таймаут Gemini (%.0fс) для модели %s", GEMINI_TIMEOUT_SEC, GEMINI_MODEL)
        return {
            "analyst_comment": (
                f"Gemini ({GEMINI_MODEL}) не ответил за {int(GEMINI_TIMEOUT_SEC)} сек — "
                f"продолжаем по базовым правилам."
            ),
            "obvious_drop": [],
            "questionable": [],
            "duplicate_phones": duplicate_phones,
        }
    except Exception as e:
        logger.exception("Ошибка запроса к Gemini")
        err_short = str(e)[:400]
        return {
            "analyst_comment": f"Не удалось связаться с Gemini ({err_short}), продолжаем по базовым правилам.",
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
        resp = await asyncio.wait_for(
            gemini_client.aio.models.generate_content(
                model=GEMINI_MODEL,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    temperature=0.0,
                    max_output_tokens=1024,
                ),
            ),
            timeout=GEMINI_TIMEOUT_SEC,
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

def _dedupe_branches_and_phones(
    rows: list[dict[str, Any]],
    duplicate_phone_action: str,
) -> list[dict[str, Any]]:
    seen_branches: set[str] = set()
    deduped_branches: list[dict[str, Any]] = []
    for r in rows:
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

    return deduped_branches


def finalize_parser_rows(
    rows: list[dict[str, Any]],
    mode: str,
    rating_max: float,
    remove_norm_names: set[str],
    duplicate_phone_action: str,
) -> tuple[list[dict[str, str]], list[str], dict[str, str], dict[str, int]]:
    stats = {"total": len(rows)}

    filtered = [
        r for r in rows
        if normalize_name(r.get("Наименование")) not in remove_norm_names
    ]
    stats["after_chains"] = len(filtered)

    if mode == "both":
        real_site_keys: set[tuple[str, str]] = set()
        for r in filtered:
            if has_real_site(r):
                n_name = normalize_name(r.get("Наименование"))
                p1 = clean_phone_plus7(r.get("Телефон 1")) or ""
                if n_name and p1:
                    real_site_keys.add((n_name, p1))

        ordered = sorted(filtered, key=lambda r: (0 if has_real_site(r) else 1))

        reviews_candidates: list[dict[str, Any]] = []
        sites_candidates: list[dict[str, Any]] = []
        site_owner_phones: set[str] = set()
        site_owner_users: set[str] = set()

        for r in ordered:
            n_name = normalize_name(r.get("Наименование"))
            p1 = clean_phone_plus7(r.get("Телефон 1")) or ""
            belongs_to_with_site = has_real_site(r) or ((n_name, p1) in real_site_keys)

            if belongs_to_with_site:
                p_any = extract_row_phone(r)
                u_any = extract_row_username(r)
                if p_any:
                    site_owner_phones.add(p_any)
                if u_any:
                    site_owner_users.add(u_any.lower())

                rating = parse_float_safe(r.get("Рейтинг"))
                if rating is not None and rating <= rating_max and has_any_contact(r):
                    reviews_candidates.append(r)
            else:
                sites_candidates.append(r)

        combined_rows = _dedupe_branches_and_phones(
            reviews_candidates + sites_candidates,
            duplicate_phone_action=duplicate_phone_action,
        )
        rev_ids = {id(x) for x in reviews_candidates}

        usernames: list[dict[str, str]] = []
        phones: list[str] = []
        phone_direction_map: dict[str, str] = {}
        seen_u: set[str] = set()
        seen_p: set[str] = set()

        s_u = s_p = r_u = r_p = 0
        for r in combined_rows:
            direction = "reviews" if id(r) in rev_ids else "sites"
            company = str(r.get("Наименование") or "").strip()
            u = extract_row_username(r)

            if u:
                ul = u.lower()
                if direction == "sites" and ul in site_owner_users:
                    continue
                if ul not in seen_u:
                    seen_u.add(ul)
                    usernames.append({
                        "username": f"@{u}",
                        "company": company,
                        "phone": "",
                        "lastseen": "",
                        "source": "parser",
                        "direction": direction,
                    })
                    if direction == "sites":
                        s_u += 1
                    else:
                        r_u += 1
                continue

            phone_found = extract_row_phone(r)
            if not phone_found:
                continue
            if direction == "sites" and phone_found in site_owner_phones:
                continue
            if phone_found not in seen_p:
                seen_p.add(phone_found)
                phones.append(phone_found)
                phone_direction_map[phone_found] = direction
                if direction == "sites":
                    s_p += 1
                else:
                    r_p += 1

        stats.update({
            "after_dedup": len(combined_rows),
            "usernames": len(usernames),
            "phones": len(phones),
            "sites_usernames": s_u,
            "sites_phones": s_p,
            "reviews_usernames": r_u,
            "reviews_phones": r_p,
        })
        return usernames, phones, phone_direction_map, stats

    mode_rows = []
    for r in filtered:
        if mode == "reviews":
            rating = parse_float_safe(r.get("Рейтинг"))
            if rating is None or rating > rating_max or not has_any_contact(r):
                continue
        elif mode == "sites":
            if not matches_sites_rule(r):
                continue
        elif mode == "bots":
            if is_bot_telegram(r):
                continue
        mode_rows.append(r)

    stats["after_mode"] = len(mode_rows)
    deduped_branches = _dedupe_branches_and_phones(mode_rows, duplicate_phone_action)
    stats["after_dedup"] = len(deduped_branches)

    usernames = []
    phones = []
    phone_direction_map = {}
    seen_u = set()
    seen_p = set()

    for r in deduped_branches:
        company = str(r.get("Наименование") or "").strip()
        u = extract_row_username(r)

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
                    "direction": mode,
                })
            continue

        phone_found = extract_row_phone(r)
        if phone_found and phone_found not in seen_p:
            seen_p.add(phone_found)
            phones.append(phone_found)
            phone_direction_map[phone_found] = mode

    stats["usernames"] = len(usernames)
    stats["phones"] = len(phones)
    return usernames, phones, phone_direction_map, stats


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

    ad = parse_float_safe(row.get("activedays"))
    if ad is not None:
        return ad <= max_days
    return False


def _clean_user_row_export(item: dict[str, Any]) -> dict[str, Any]:
    return {
        "username": item.get("username", ""),
        "company": item.get("company", ""),
        "phone": item.get("phone", ""),
        "lastseen": item.get("lastseen", ""),
        "source": item.get("source", ""),
    }


def process_checknumber_df(
    df_check: pd.DataFrame,
    pending_usernames: list[dict[str, Any]],
    max_days: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, int]]:
    recent_df = df_check[df_check.apply(lambda r: is_recent_entry(r, max_days), axis=1)].copy()
    final_u = [_clean_user_row_export(x) for x in pending_usernames]
    seen_u = {x["username"].lstrip("@").lower() for x in final_u}

    final_p: list[dict[str, Any]] = []
    seen_p: set[str] = set()

    for _, row in recent_df.iterrows():
        phone = normalize_checknumber_phone(row.get("number"))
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
                final_u.append({
                    "username": f"@{u_raw}",
                    "company": "",
                    "phone": phone,
                    "lastseen": ls_str,
                    "source": "checknumber",
                })
        elif phone and phone not in seen_p:
            seen_p.add(phone)
            final_p.append({
                "phone": phone,
                "lastseen": ls_str,
                "activedays": ad_out,
            })

    return final_u, final_p, {
        "recent_ok": len(recent_df),
        "final_u": len(final_u),
        "final_p": len(final_p),
    }


def process_checknumber_both_df(
    df_check: pd.DataFrame,
    pending_usernames: list[dict[str, Any]],
    phone_direction_map: dict[str, str],
    max_days: float,
) -> dict[str, Any]:
    recent_df = df_check[df_check.apply(lambda r: is_recent_entry(r, max_days), axis=1)].copy()

    sites_u = [_clean_user_row_export(x) for x in pending_usernames if x.get("direction") == "sites"]
    reviews_u = [_clean_user_row_export(x) for x in pending_usernames if x.get("direction") != "sites"]
    seen_u_sites = {x["username"].lstrip("@").lower() for x in sites_u}
    seen_u_reviews = {x["username"].lstrip("@").lower() for x in reviews_u}

    sites_p: list[dict[str, Any]] = []
    reviews_p: list[dict[str, Any]] = []
    unmatched: list[dict[str, Any]] = []
    seen_p_sites: set[str] = set()
    seen_p_reviews: set[str] = set()

    for _, row in recent_df.iterrows():
        phone = normalize_checknumber_phone(row.get("number"))
        u_val = row.get("username")
        u_raw = "" if (u_val is None or pd.isna(u_val)) else str(u_val).strip().lstrip("@")
        ls_val = row.get("lastseen")
        ls_str = "" if (ls_val is None or pd.isna(ls_val)) else str(ls_val)
        ad_val = row.get("activedays")
        ad_out = "" if (ad_val is None or pd.isna(ad_val)) else ad_val

        direction = phone_direction_map.get(phone)
        if direction not in ("sites", "reviews"):
            unmatched.append({
                "username": f"@{u_raw}" if u_raw else "",
                "phone": phone,
                "lastseen": ls_str,
                "activedays": ad_out,
            })
            continue

        if u_raw:
            ul = u_raw.lower()
            entry = {
                "username": f"@{u_raw}",
                "company": "",
                "phone": phone,
                "lastseen": ls_str,
                "source": "checknumber",
            }
            if direction == "sites":
                if ul not in seen_u_sites and ul not in seen_u_reviews:
                    seen_u_sites.add(ul)
                    sites_u.append(entry)
            else:
                if ul not in seen_u_reviews and ul not in seen_u_sites:
                    seen_u_reviews.add(ul)
                    reviews_u.append(entry)
        elif phone:
            p_entry = {
                "phone": phone,
                "lastseen": ls_str,
                "activedays": ad_out,
            }
            if direction == "sites":
                if phone not in seen_p_sites and phone not in seen_p_reviews:
                    seen_p_sites.add(phone)
                    sites_p.append(p_entry)
            else:
                if phone not in seen_p_reviews and phone not in seen_p_sites:
                    seen_p_reviews.add(phone)
                    reviews_p.append(p_entry)

    return {
        "sites_u": sites_u,
        "sites_p": sites_p,
        "reviews_u": reviews_u,
        "reviews_p": reviews_p,
        "unmatched": unmatched,
        "recent_ok": len(recent_df),
    }


# --- Клавиатуры и хендлеры Telegram ---

def render_start_text(cfg: dict[str, Any]) -> str:
    mem_count = len(cfg.get("saved_drop_names", []))
    ai_status = f"подключён ({GEMINI_MODEL})" if gemini_client else "не задан GEMINI_API_KEY"
    extra = ""
    if cfg["mode"] == "both":
        extra = "\nБез сайта / Яндекс.Бизнес → 🌐 Сайты; с сайтом (и низким рейтингом) → ⭐ Отзывы."
    return (
        f"Направление: {MODE_TITLES[cfg['mode']]} | Gemini: {ai_status}\n"
        f"В памяти исключённых сетей: {mem_count} (очистить: /clear_memory).{extra}\n\n"
        f"Выбери направление и загрузи выгрузку из парсера (или просто кинь файл в чат)."
    )


def main_keyboard(cfg: dict[str, Any]) -> InlineKeyboardMarkup:
    mode = cfg["mode"]
    mode_buttons = {
        "reviews": "⭐ Отзывы",
        "sites": "🌐 Сайты",
        "bots": "🤖 Боты",
        "both": "🔀 Сайты + Отзывы",
    }

    if mode in ("reviews", "both"):
        top_row = [
            InlineKeyboardButton(text=mode_buttons[mode], callback_data="cycle_mode"),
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
    mode = cfg["mode"]
    saved_drop = {x for x in cfg.get("saved_drop_names", []) if x}
    saved_keep = {x for x in cfg.get("saved_keep_names", []) if x}
    remove_clean = {normalize_name(x) for x in remove_norm_names if normalize_name(x)}
    keep_clean = {normalize_name(x) for x in keep_norm_names if normalize_name(x)}

    if remember:
        saved_drop = (saved_drop | remove_clean) - keep_clean
        saved_keep = (saved_keep | keep_clean) - remove_clean

    effective_remove = (saved_drop | remove_clean) - keep_clean
    draft_rows = await asyncio.to_thread(load_draft_rows, user_id)
    if not draft_rows:
        await target_message.answer("Черновик файла не найден — пришли выгрузку из парсера заново.")
        return

    usernames, phones, phone_dir_map, stats = await asyncio.to_thread(
        finalize_parser_rows,
        draft_rows,
        mode,
        float(cfg["rating_max"]),
        effective_remove,
        dup_action,
    )
    del draft_rows
    await asyncio.to_thread(clear_draft_rows, user_id)

    cfg = update_user_session(
        user_id,
        {
            "pending_mode": mode,
            "pending_usernames": usernames,
            "phone_direction_map": phone_dir_map,
            "ai_findings": {},
            "saved_drop_names": sorted(list(saved_drop)),
            "saved_keep_names": sorted(list(saved_keep)),
        },
    )

    phones_txt = await asyncio.to_thread(phones_to_txt_bytes, phones)
    phones_csv = await asyncio.to_thread(phones_to_csv_bytes, phones)

    if mode == "both":
        caption = (
            f"Этап 1 готов ({MODE_TITLES[mode]}).\n"
            f"Строк: {stats['total']} → после сетей/памяти: {stats['after_chains']} → итого точек: {stats['after_dedup']}\n\n"
            f"🌐 Ветка «Сайты» (без сайта / Яндекс.Бизнес):\n"
            f"   отложено @username: {stats['sites_usernames']} | номеров +7: {stats['sites_phones']}\n"
            f"⭐ Ветка «Отзывы» (с сайтом, рейтинг ≤ {cfg['rating_max']}):\n"
            f"   отложено @username: {stats['reviews_usernames']} | номеров +7: {stats['reviews_phones']}\n\n"
            f"Всего номеров +7: {stats['phones']}.\n"
            f"Закинь .txt или .csv на checknumber.ai и скинь отчёт — я сам разложу всё на 4 готовых .xlsx файла."
        )
    else:
        caption = (
            f"Этап 1 готов ({MODE_TITLES[mode]}).\n"
            f"Строк в файле: {stats['total']} → после сетей/памяти: {stats['after_chains']} → "
            f"после фильтра ветки и дублей: {stats['after_dedup']}\n"
            f"Отложено @username: {stats['usernames']}\n"
            f"Номеров +7 для CheckNumber: {stats['phones']}\n\n"
            f"Закинь .txt или .csv на checknumber.ai и пришли результат (Этап 2)."
        )

    await target_message.answer_document(
        BufferedInputFile(phones_txt, filename="phones_for_checknumber.txt"),
        caption=f"TXT для checknumber.ai (по одному номеру на строку): {stats['phones']}",
    )
    await target_message.answer_document(
        BufferedInputFile(phones_csv, filename="phones_for_checknumber.csv"),
        caption=caption,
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
        f"Анализирую компании через Gemini ({GEMINI_MODEL}) под направление «{MODE_TITLES[mode]}»..."
    )

    try:
        rows = await asyncio.to_thread(df.to_dict, "records")
        trimmed = await asyncio.to_thread(trim_rows_for_storage, rows)
        await asyncio.to_thread(save_draft_rows, message.from_user.id, trimmed)
        del trimmed
        logger.info("Сохранил сжатый черновик: %d строк", len(rows))

        findings = await analyze_with_gemini(
            rows=rows,
            mode=mode,
            saved_drop_names=cfg.get("saved_drop_names", []),
            saved_keep_names=cfg.get("saved_keep_names", []),
        )
        del rows

        obvious = findings.get("obvious_drop", [])
        questionable = findings.get("questionable", [])
        dup_phones = findings.get("duplicate_phones", [])
        comment = findings.get("analyst_comment", "")

        update_user_session(message.from_user.id, {"ai_findings": findings})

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

        try:
            await wait_msg.edit_text(
                text_out,
                reply_markup=clarification_keyboard(),
                parse_mode="HTML",
                link_preview_options=LinkPreviewOptions(is_disabled=True),
            )
        except TelegramBadRequest:
            logger.exception("HTML edit_text не прошёл, отправляю обычным текстом")
            plain = re.sub(r"<[^>]+>", "", html.unescape(text_out))
            await wait_msg.edit_text(
                plain[:4000],
                reply_markup=clarification_keyboard(),
                link_preview_options=LinkPreviewOptions(is_disabled=True),
            )
        await state.set_state(FlowState.waiting_clarification)
    except Exception as e:
        logger.exception("Сбой в run_parser_pipeline")
        try:
            await wait_msg.edit_text(
                f"Ошибка при обработке файла: {str(e)[:500]}",
                link_preview_options=LinkPreviewOptions(is_disabled=True),
            )
        except Exception:
            await message.answer(f"Ошибка при обработке файла: {str(e)[:500]}")


async def run_checknumber_pipeline(message: Message, state: FSMContext, df_check: pd.DataFrame) -> None:
    cols_lower = {c.lower() for c in df_check.columns}
    if not {"number", "activated"}.issubset(cols_lower):
        await message.answer(
            "Не вижу колонки number и activated. "
            "Проверь, что загрузил отчёт с checknumber.ai (.csv или .xlsx)."
        )
        return

    cfg = get_user_session(message.from_user.id)
    pending_mode = cfg.get("pending_mode", cfg["mode"])
    user_cols = ["username", "company", "phone", "lastseen", "source"]
    phone_cols = ["phone", "lastseen", "activedays"]
    max_days = float(cfg.get("max_days", 7.0))

    try:
        if pending_mode == "both":
            res = await asyncio.to_thread(
                process_checknumber_both_df,
                df_check,
                cfg.get("pending_usernames", []),
                cfg.get("phone_direction_map", {}),
                max_days,
            )
            update_user_session(
                message.from_user.id,
                {"pending_usernames": [], "phone_direction_map": {}, "pending_mode": cfg["mode"]},
            )
            await state.clear()

            await message.answer_document(
                BufferedInputFile(df_to_xlsx_bytes(res["sites_u"], user_cols, "sites_usernames"), "sites_usernames_ready.xlsx"),
                caption=f"🌐 Сайты — @username: {len(res['sites_u'])}",
            )
            await message.answer_document(
                BufferedInputFile(df_to_xlsx_bytes(res["sites_p"], phone_cols, "sites_phones"), "sites_phones_ready.xlsx"),
                caption=f"🌐 Сайты — номера +7 (≤ {int(max_days)} дн. / online / recently): {len(res['sites_p'])}",
            )
            await message.answer_document(
                BufferedInputFile(df_to_xlsx_bytes(res["reviews_u"], user_cols, "reviews_usernames"), "reviews_usernames_ready.xlsx"),
                caption=f"⭐ Отзывы — @username: {len(res['reviews_u'])}",
            )
            await message.answer_document(
                BufferedInputFile(df_to_xlsx_bytes(res["reviews_p"], phone_cols, "reviews_phones"), "reviews_phones_ready.xlsx"),
                caption=(
                    f"⭐ Отзывы — номера +7 (≤ {int(max_days)} дн. / online / recently): {len(res['reviews_p'])}\n"
                    f"Всего свежих строк в отчёте CheckNumber: {res['recent_ok']}"
                ),
                reply_markup=None if res["unmatched"] else main_keyboard(cfg),
            )
            if res["unmatched"]:
                await message.answer_document(
                    BufferedInputFile(
                        df_to_xlsx_bytes(res["unmatched"], ["username", "phone", "lastseen", "activedays"], "unmatched"),
                        "unmatched_ready.xlsx",
                    ),
                    caption=f"⚠️ Свежие контакты вне прошлого списка (не сопоставились с ветками): {len(res['unmatched'])}",
                    reply_markup=main_keyboard(cfg),
                )
            return

        final_u, final_p, stats = await asyncio.to_thread(
            process_checknumber_df,
            df_check,
            cfg.get("pending_usernames", []),
            max_days,
        )
        update_user_session(
            message.from_user.id,
            {"pending_usernames": [], "phone_direction_map": {}, "pending_mode": cfg["mode"]},
        )
        await state.clear()

        await message.answer_document(
            BufferedInputFile(df_to_xlsx_bytes(final_u, user_cols, "usernames"), "usernames_ready.xlsx"),
            caption=f"Готово! Все актуальные @username (включая отложенные): {stats['final_u']}",
        )
        await message.answer_document(
            BufferedInputFile(df_to_xlsx_bytes(final_p, phone_cols, "phones_recent"), "phones_ready.xlsx"),
            caption=(
                f"Готово! Номера +7 без юзернейма (активны и заходили ≤ {int(max_days)} дн. / online / recently): "
                f"{stats['final_p']} (всего свежих в отчёте: {stats['recent_ok']})."
            ),
            reply_markup=main_keyboard(cfg),
        )
    except Exception as e:
        logger.exception("Сбой в run_checknumber_pipeline")
        await message.answer(f"Ошибка при разборе отчёта CheckNumber: {str(e)[:500]}")


@router.message(CommandStart())
async def cmd_start(message: Message, state: FSMContext) -> None:
    await state.clear()
    cfg = get_user_session(message.from_user.id)
    await message.answer(render_start_text(cfg), reply_markup=main_keyboard(cfg))


@router.message(Command("cancel"))
async def cmd_cancel(message: Message, state: FSMContext) -> None:
    await state.clear()
    cfg = get_user_session(message.from_user.id)
    await message.answer("Текущее ожидание сброшено.", reply_markup=main_keyboard(cfg))


@router.message(Command("clear_memory"))
async def cmd_clear_memory(message: Message) -> None:
    cfg = update_user_session(message.from_user.id, {"saved_drop_names": [], "saved_keep_names": []})
    await message.answer("Память сохранённых сетей и исключений очищена.", reply_markup=main_keyboard(cfg))


@router.callback_query(F.data == "cycle_mode")
async def on_cycle_mode(call: CallbackQuery) -> None:
    order = ["reviews", "sites", "both", "bots"]
    cfg = get_user_session(call.from_user.id)
    cur = cfg["mode"] if cfg["mode"] in order else "reviews"
    nxt = order[(order.index(cur) + 1) % len(order)]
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
        t0 = time.perf_counter()
        buf = io.BytesIO()
        await message.bot.download(message.document, destination=buf)
        raw = buf.getvalue()
        df = await asyncio.to_thread(
            read_uploaded_table,
            raw,
            message.document.file_name or "table.csv",
        )
        logger.info(
            "Файл '%s' (%.2f МБ) загружен и прочитан за %.2fс (%d строк)",
            message.document.file_name,
            len(raw) / 1024 / 1024,
            time.perf_counter() - t0,
            len(df),
        )
        return df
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
    logger.info(
        "Бот запущен (ADMIN_ID=%s, модель Gemini: %s, таймаут: %.0fс, макс. позиций: %d)",
        admin_id,
        GEMINI_MODEL,
        GEMINI_TIMEOUT_SEC,
        GEMINI_MAX_ITEMS,
    )
    await dp.start_polling(bot)


if __name__ == "__main__":
    asyncio.run(main())
