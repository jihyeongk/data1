"""네이버 검색 API(뉴스)로 반도체 공급망 관련 기사를 수집한다.

사용법 (PythonProject3 폴더에서):
    python src/collect/naver_api.py

- .env 파일에 NAVER_CLIENT_ID, NAVER_CLIENT_SECRET 이 있어야 한다.
- 결과는 data/raw/naver/naver_news.csv 에 누적 저장되고, 링크 기준으로 중복이 제거된다.
- 네이버 API는 쿼리당 최근 기사 약 1,100건까지만 주므로, 하루 1번씩 꾸준히 실행해서 쌓는다.
"""

import html
import os
import re
import sys
import time
from datetime import datetime
from email.utils import parsedate_to_datetime
from pathlib import Path

import pandas as pd
import requests
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]  # 프로젝트 루트 (PythonProject3)
OUT_DIR = ROOT / "data" / "raw" / "naver"
OUT_FILE = OUT_DIR / "naver_news.csv"

API_URL = "https://openapi.naver.com/v1/search/news.json"
DISPLAY = 100          # 한 번에 받을 수 있는 최대 건수
MAX_START = 1000       # start 파라미터 최대값
SLEEP_SEC = 0.15       # 호출 간격 (과도한 호출 방지)

# 넓은 쿼리: 지수의 분모(그날 반도체 기사 전체 수)를 위해 필요
BROAD_QUERIES = ["반도체", "반도체 공급망"]

# 리스크 쿼리: 산업어 + 리스크어
RISK_WORDS = [
    "수출규제", "수출통제", "공급 차질", "품귀", "가동 중단", "지진", "화재", "정전",
    "관세", "제재", "희토류", "불화수소", "네온", "갈륨", "파업", "물류", "대만 해협",
]
RISK_QUERIES = [f"반도체 {w}" for w in RISK_WORDS]

TAG_RE = re.compile(r"<[^>]+>")


def clean(text: str) -> str:
    """API 결과의 <b> 태그와 HTML 엔티티(&quot; 등)를 제거한다."""
    return html.unescape(TAG_RE.sub("", text or "")).strip()


def fetch_query(query: str, headers: dict) -> list[dict]:
    """한 쿼리에 대해 최신순으로 최대 약 1,100건을 받아온다."""
    rows = []
    for start in range(1, MAX_START + 1, DISPLAY):
        params = {"query": query, "display": DISPLAY, "start": start, "sort": "date"}
        try:
            res = requests.get(API_URL, headers=headers, params=params, timeout=10)
        except requests.RequestException as e:
            print(f"  [네트워크 오류] {query} start={start}: {e}")
            break
        if res.status_code != 200:
            print(f"  [API 오류 {res.status_code}] {query} start={start}: {res.text[:200]}")
            if res.status_code in (401, 403):
                sys.exit("API 키를 확인하세요 (.env 의 NAVER_CLIENT_ID / NAVER_CLIENT_SECRET).")
            break

        items = res.json().get("items", [])
        for it in items:
            rows.append({
                "pub_datetime": parsedate_to_datetime(it["pubDate"]).strftime("%Y-%m-%d %H:%M:%S"),
                "title": clean(it.get("title")),
                "description": clean(it.get("description")),
                "link": it.get("link"),                # 네이버 뉴스 링크 (있으면 n.news.naver.com)
                "originallink": it.get("originallink"),  # 언론사 원문 링크
                "query": query,
            })
        if len(items) < DISPLAY:  # 더 받을 기사가 없음
            break
        time.sleep(SLEEP_SEC)
    return rows


def main() -> None:
    load_dotenv(ROOT / ".env")
    cid, secret = os.getenv("NAVER_CLIENT_ID"), os.getenv("NAVER_CLIENT_SECRET")
    if not cid or not secret:
        sys.exit(".env 파일에 NAVER_CLIENT_ID 와 NAVER_CLIENT_SECRET 을 넣어주세요.")
    headers = {"X-Naver-Client-Id": cid, "X-Naver-Client-Secret": secret}

    all_rows = []
    queries = BROAD_QUERIES + RISK_QUERIES
    for i, q in enumerate(queries, 1):
        rows = fetch_query(q, headers)
        print(f"[{i:>2}/{len(queries)}] {q}: {len(rows)}건")
        all_rows.extend(rows)

    new = pd.DataFrame(all_rows)
    if new.empty:
        print("수집된 기사가 없습니다.")
        return
    new["collected_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # 같은 기사가 여러 쿼리에 걸리면 쿼리들을 ; 로 합친다
    new = (new.groupby("link", as_index=False)
              .agg({"pub_datetime": "first", "title": "first", "description": "first",
                    "originallink": "first", "collected_at": "first",
                    "query": lambda s: ";".join(sorted(set(s)))}))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if OUT_FILE.exists():
        old = pd.read_csv(OUT_FILE, encoding="utf-8-sig")
        before = len(old)
        merged = pd.concat([old, new], ignore_index=True).drop_duplicates("link", keep="first")
        added = len(merged) - before
    else:
        merged, added = new, len(new)

    merged = merged.sort_values("pub_datetime", ascending=False)
    merged.to_csv(OUT_FILE, index=False, encoding="utf-8-sig")  # 엑셀에서 한글 깨짐 방지
    print(f"\n신규 {added}건 추가 → 누적 {len(merged)}건 ({OUT_FILE.relative_to(ROOT)})")
    print(f"기간: {merged['pub_datetime'].min()} ~ {merged['pub_datetime'].max()}")


if __name__ == "__main__":
    main()
