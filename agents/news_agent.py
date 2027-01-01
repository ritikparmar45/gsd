"""News Collection & Answer Extraction Agent supporting live RSS + Gemini and offline demo mode."""
from __future__ import annotations

import json
import logging
import re
from collections import Counter
from datetime import date, datetime
from email.utils import parsedate_to_datetime
from typing import Any, Dict, List, Optional

import defusedxml.ElementTree as ET
import requests

import config
from core.llm_client import LLMClient
from core.puzzle_validator import clue_contains_answer
from data.demo_news_fixtures import get_demo_fixtures

logger = logging.getLogger(__name__)

# Stopwords for heuristic answer extraction from live RSS titles/summaries when Gemini is absent.
STOPWORDS = {
    "ABOUT", "AFTER", "AGAIN", "BEING", "BELOW", "COULD", "FIRST", "FOUND", "FROM",
    "GREAT", "HOUSE", "INTO", "LARGE", "MAJOR", "MORE", "NEVER", "NIGHT", "OTHER",
    "OVER", "PEOPLE", "REPORT", "SAID", "SAYS", "SINCE", "STATE", "STILL", "STORY",
    "STUDY", "THEIR", "THERE", "THESE", "THING", "THINK", "THOSE", "THREE", "TODAY",
    "UNDER", "USING", "WEEK", "WHERE", "WHICH", "WHILE", "WITH", "WORLD", "WOULD",
    "YEARS", "NEWS", "UPDATE", "LIVE", "VIDEO", "WATCH", "BREAKING", "LATEST",
}

TOPIC_KEYWORDS = {
    "sports": {
        "match", "goal", "coach", "league", "championship", "tennis", "cricket",
        "football", "soccer", "nba", "nfl", "fifa", "olympic", "sprint", "cup",
        "tournament", "stadium", "player", "team", "wicket", "medal", "race", "golf",
    },
    "entertainment": {
        "film", "movie", "actor", "actress", "singer", "album", "music", "concert",
        "oscar", "grammy", "netflix", "show", "series", "drama", "trailer", "box office",
        "theater", "broadway", "novel", "book", "star", "premiere", "director", "opera",
    },
    "current_affairs": {
        "government", "minister", "president", "senate", "parliament", "election",
        "vote", "tariff", "treaty", "summit", "policy", "budget", "central bank",
        "economy", "inflation", "war", "diplomat", "court", "law", "bill", "trade",
    },
}


def classify_topic(text: str, default_topic: str = "other") -> str:
    """Categorize text into sports, entertainment, current_affairs, or other."""
    low = text.lower()
    scores = {t: 0 for t in config.TOPICS}
    for topic, kws in TOPIC_KEYWORDS.items():
        for kw in kws:
            if kw in low:
                scores[topic] += 1
    best_topic, best_score = max(scores.items(), key=lambda x: x[1])
    if best_score > 0:
        return best_topic
    return default_topic if default_topic in config.TOPICS else "other"


def _parse_rss_date(raw: Optional[str]) -> Optional[str]:
    """Convert RSS pubDate/dc:date string to ISO YYYY-MM-DD."""
    if not raw:
        return None
    text = raw.strip()
    try:
        dt = parsedate_to_datetime(text)
        return dt.date().isoformat()
    except (TypeError, ValueError):
        pass
    try:
        return datetime.fromisoformat(text.replace("Z", "+00:00")).date().isoformat()
    except ValueError:
        pass
    m = re.search(r"(\d{4}-\d{2}-\d{2})", text)
    return m.group(1) if m else None


class NewsAgent:
    """Collects news articles, categorizes topics, and extracts crossword-ready word entries."""

    def __init__(self, offline_mode: bool = config.OFFLINE_MODE_DEFAULT, use_llm: bool = False):
        self.offline_mode = offline_mode
        self.llm = LLMClient() if (use_llm and config.has_any_llm_key()) else None
        self.use_llm = bool(self.llm and self.llm.available)

    def collect(
        self,
        news_date: Optional[str] = None,
        allow_fallback_to_demo: bool = True,
    ) -> Dict[str, Any]:
        """Collect articles & candidate words guaranteed to share a single ISO news_date.

        Returns {'news_date', 'data_mode', 'articles', 'candidates', 'warnings'}.
        """
        target_date = news_date or date.today().isoformat()
        date.fromisoformat(target_date)  # validate ISO format
        warnings: List[str] = []

        if not self.offline_mode:
            live = self._fetch_live_rss(target_date)
            if len(live["candidates"]) >= config.WORD_COUNT + 4:
                self._cache_result(live)
                return live
            warnings.append(
                f"Live RSS yielded only {len(live['candidates'])} usable unique words for "
                f"{live['news_date']} (need >= {config.WORD_COUNT + 4})."
            )
            if not allow_fallback_to_demo:
                return live
            warnings.append("Falling back to clearly labeled offline demo fixtures.")

        fixtures = get_demo_fixtures(target_date)
        result = {
            "news_date": target_date,
            "data_mode": "offline_demo_fixture",
            "is_demo": True,
            "articles": fixtures,
            "candidates": fixtures,
            "warnings": warnings,
        }
        self._cache_result(result)
        return result

    def _fetch_live_rss(self, preferred_date: str) -> Dict[str, Any]:
        """Fetch live RSS feeds across all 4 topics and align articles onto one news_date."""
        raw_items: List[Dict[str, Any]] = []
        warnings: List[str] = []

        for topic, urls in config.RSS_FEEDS.items():
            for url in urls:
                try:
                    resp = requests.get(url, timeout=8, headers={"User-Agent": "dubdub-crossword-agent/1.0"})
                    resp.raise_for_status()
                    root = ET.fromstring(resp.content)
                    for item in root.findall(".//item")[:20]:
                        title = (item.findtext("title") or "").strip()
                        link = (item.findtext("link") or "").strip()
                        desc = re.sub(r"<[^>]+>", " ", (item.findtext("description") or "")).strip()
                        desc = re.sub(r"\s+", " ", desc)
                        pub = _parse_rss_date(item.findtext("pubDate"))
                        if not title or not link.startswith("http") or not pub:
                            continue
                        cat = classify_topic(f"{title} {desc}", default_topic=topic)
                        raw_items.append(
                            {
                                "source_title": title,
                                "summary": desc[:280],
                                "url": link,
                                "published_date": pub,
                                "topic": cat,
                                "is_demo": False,
                                "data_source": "live_rss",
                            }
                        )
                except Exception as exc:
                    warnings.append(f"RSS fetch failed ({url}): {exc}")

        if not raw_items:
            return {
                "news_date": preferred_date,
                "data_mode": "live_rss",
                "is_demo": False,
                "articles": [],
                "candidates": [],
                "warnings": warnings + ["No RSS articles retrieved."],
            }

        # Pick preferred_date if enough articles match; otherwise use most populated date.
        date_counts = Counter(a["published_date"] for a in raw_items)
        chosen_date = (
            preferred_date if date_counts.get(preferred_date, 0) >= 12 else date_counts.most_common(1)[0][0]
        )
        same_day = [a for a in raw_items if a["published_date"] == chosen_date]
        if chosen_date != preferred_date:
            warnings.append(
                f"Selected news_date={chosen_date} because {preferred_date} had only "
                f"{date_counts.get(preferred_date, 0)} RSS articles."
            )

        candidates = (
            self._extract_with_llm(same_day)
            if (self.use_llm and self.llm is not None)
            else self._extract_heuristic(same_day)
        )
        mode_name = f"live_rss_{self.llm.provider}" if (self.use_llm and self.llm is not None) else "live_rss_heuristic"
        return {
            "news_date": chosen_date,
            "data_mode": mode_name,
            "is_demo": False,
            "articles": same_day,
            "candidates": candidates,
            "warnings": warnings,
        }

    def _extract_with_llm(self, articles: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Use Groq or Gemini API to pick crossword answers and write tiered non-leaky clues."""
        assert self.llm is not None
        compact = [
            {
                "idx": i,
                "topic": a["topic"],
                "title": a["source_title"],
                "summary": a["summary"][:160],
            }
            for i, a in enumerate(articles[:30])
        ]
        prompt = (
            "You are a crossword editor. From the news articles below, pick up to 20 DISTINCT "
            "single uppercase English words (3-8 letters, A-Z only, NO proper names of obscure people, "
            "NO duplicates) strongly tied to each article. "
            'Return a JSON object with key "items" containing an array of objects, each with keys:\n'
            'idx (int), answer (UPPERCASE A-Z 3-8 letters), familiarity (0.25-0.90 float), '
            'clues_by_tier ({"easy": "...", "medium": "...", "hard": "..."} — NO clue may contain the answer letters continuously).\n'
            f"Articles:\n{json.dumps(compact)}"
        )
        try:
            raw = self.llm.generate_json(prompt, temperature=0.3, max_tokens=4096)
            parsed_obj = json.loads(raw or "{}")
            parsed = parsed_obj.get("items", []) if isinstance(parsed_obj, dict) else parsed_obj
            seen = set()
            out: List[Dict[str, Any]] = []
            for entry in parsed:
                idx = int(entry.get("idx", -1))
                if not (0 <= idx < len(articles)):
                    continue
                ans = re.sub(r"[^A-Z]", "", str(entry.get("answer", "")).upper())
                if not (config.MIN_WORD_LENGTH <= len(ans) <= config.MAX_WORD_LENGTH) or ans in seen:
                    continue
                tiers = entry.get("clues_by_tier") or {}
                safe_tiers = {
                    t: str(v).strip()
                    for t, v in tiers.items()
                    if t in ("easy", "medium", "hard") and v and not clue_contains_answer(str(v), ans)
                }
                if not safe_tiers:
                    continue
                seen.add(ans)
                art = articles[idx]
                out.append(
                    {
                        "answer": ans,
                        "topic": art["topic"],
                        "familiarity": float(max(0.2, min(0.92, entry.get("familiarity", 0.6)))),
                        "source_title": art["source_title"],
                        "summary": art["summary"],
                        "url": art["url"],
                        "published_date": art["published_date"],
                        "clues_by_tier": safe_tiers,
                        "is_demo": False,
                        "data_source": f"live_rss_{self.llm.provider}",
                    }
                )
            if len(out) >= config.WORD_COUNT:
                return out
        except Exception as exc:
            logger.warning("LLM extraction failed (%s); falling back to heuristic extractor: %s", self.llm.provider, exc)
        return self._extract_heuristic(articles)

    def _extract_heuristic(self, articles: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Deterministic fallback extractor for live RSS titles when Gemini API is absent."""
        seen = set()
        out: List[Dict[str, Any]] = []
        for art in articles:
            tokens = re.findall(r"\b[A-Za-z]{4,8}\b", art["source_title"])
            chosen = None
            for tok in tokens:
                up = tok.upper()
                if up in STOPWORDS or up in seen or not up.isalpha():
                    continue
                chosen = up
                break
            if not chosen:
                continue
            masked_title = re.sub(rf"(?i)\b{re.escape(chosen)}\b", "_____", art["source_title"])
            if clue_contains_answer(masked_title, chosen):
                masked_title = f"Key {art['topic'].replace('_', ' ')} term in this report ({len(chosen)} letters)"
            seen.add(chosen)
            out.append(
                {
                    "answer": chosen,
                    "topic": art["topic"],
                    "familiarity": 0.60,
                    "source_title": art["source_title"],
                    "summary": art["summary"],
                    "url": art["url"],
                    "published_date": art["published_date"],
                    "clues_by_tier": {
                        "easy": f"Fill in the news headline ({len(chosen)} letters): {masked_title}",
                        "medium": f"Term missing from headline: {masked_title}",
                        "hard": f"Topical {art['topic'].replace('_', ' ')} word matching: {masked_title}",
                    },
                    "is_demo": False,
                    "data_source": "live_rss_heuristic",
                }
            )
        return out

    def _cache_result(self, result: Dict[str, Any]) -> None:
        cache_path = config.NEWS_CACHE_DIR / f"news_{result['news_date']}_{result['data_mode']}.json"
        try:
            cache_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
        except OSError as exc:
            logger.warning("Could not write news cache %s: %s", cache_path, exc)
