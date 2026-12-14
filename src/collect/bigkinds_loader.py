"""빅카인즈에서 내려받은 엑셀 파일들을 하나의 CSV로 합친다.

사용법 (PythonProject3 폴더에서):
    python src/collect/bigkinds_loader.py

- data/raw/bigkinds/ 폴더에 내려받은 엑셀(.xlsx)을 모두 넣어둔다. (파일 이름은 자유, 예: bigkinds_2019.xlsx, bigkinds_2019-Q1.xlsx)
- 결과:
    data/raw/bigkinds_merged.parquet  합쳐진 기사 (뉴스 식별자 기준 중복 제거)
                                      → 읽기: pd.read_parquet("data/raw/bigkinds_merged.parquet")
    data/raw/bigkinds_sample.csv      앞 1,000건 미리보기 (엑셀로 열어보기용)
    data/raw/bigkinds_monthly.csv  월별 기사 수 (빠진 달 확인용, 보고서 2장·3장 E1·E2에 사용)
"""

import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
IN_DIR = ROOT / "data" / "raw" / "bigkinds"
OUT_FILE = ROOT / "data" / "raw" / "bigkinds_merged.parquet"  # 대용량이라 CSV 대신 Parquet
SAMPLE_FILE = ROOT / "data" / "raw" / "bigkinds_sample.csv"
MONTHLY_FILE = ROOT / "data" / "raw" / "bigkinds_monthly.csv"

# 분석 기간: 이 기간의 기사만 합친다 (2019~2022년 파일은 폴더에 있어도 건너뜀)
START_DATE = "2023-01-01"
END_DATE = "2026-10-31"
FILE_PERIOD = re.compile(r"(\d{8})-(\d{8})")  # NewsResult_20230101-20230228.xlsx

# 빅카인즈 엑셀의 한글 컬럼명 → 영문 컬럼명
# (빅카인즈 화면 개편으로 이름이 조금 다를 수 있어 여러 후보를 둔다)
COLUMN_MAP = {
    "news_id": ["뉴스 식별자", "뉴스식별자"],
    "date": ["일자", "날짜"],
    "press": ["언론사"],
    "writer": ["기고자"],
    "title": ["제목"],
    "category1": ["통합 분류1", "통합분류1"],
    "category2": ["통합 분류2", "통합분류2"],
    "category3": ["통합 분류3", "통합분류3"],
    "event1": ["사건/사고 분류1"],
    "persons": ["인물"],
    "locations": ["위치"],
    "organizations": ["기관"],
    "keywords": ["키워드"],
    "features": ["특성추출(가중치순 상위 50개)", "특성추출"],
    "body": ["본문"],
    "url": ["URL"],
    "excluded": ["분석제외 여부", "분석제외여부"],
}


def standardize(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame()
    for eng, candidates in COLUMN_MAP.items():
        col = next((c for c in candidates if c in df.columns), None)
        out[eng] = df[col] if col else pd.NA
    return out


def main() -> None:
    files = []
    for f in sorted(IN_DIR.glob("*.xls*")):
        m = FILE_PERIOD.search(f.name)
        if m and (m.group(2) < START_DATE.replace("-", "") or m.group(1) > END_DATE.replace("-", "")):
            continue  # 분석 기간 밖의 파일
        files.append(f)
    print(f"분석 기간 {START_DATE} ~ {END_DATE}, 대상 파일 {len(files)}개")
    if not files:
        sys.exit(f"{IN_DIR.relative_to(ROOT)} 폴더에 빅카인즈 엑셀 파일을 넣어주세요.")

    frames = []
    for i, f in enumerate(files, 1):
        print(f"[{i}/{len(files)}] 읽는 중... ", end="", flush=True)
        raw = pd.read_excel(f, dtype=str)
        df = standardize(raw)
        df["source_file"] = f.name
        missing = [k for k in ("news_id", "date", "title") if df[k].isna().all()]
        warn = f"  ⚠ 컬럼 없음: {missing}" if missing else ""
        if len(df) >= 19000:
            warn += "  ⚠ 다운로드 한도에 걸렸을 수 있음 → 이 기간을 더 짧게 나눠 받으세요"
        print(f"{f.name}: {len(df):,}건" + warn)
        frames.append(df)

    data = pd.concat(frames, ignore_index=True)
    total = len(data)

    # 날짜: 빅카인즈는 20190701 형식
    data["date"] = pd.to_datetime(data["date"].astype(str).str[:8], format="%Y%m%d", errors="coerce")
    in_period = data["date"].between(START_DATE, END_DATE)
    data = data[in_period]
    total = len(data)

    # 분석제외 기사(중복·오류로 빅카인즈가 표시한 기사) 제거
    excluded = data["excluded"].fillna("").str.strip().ne("")
    data = data[~excluded]

    # 같은 달을 두 번 받은 경우 등 뉴스 식별자 중복 제거
    data = data.drop_duplicates("news_id", keep="first").sort_values("date")
    data.to_parquet(OUT_FILE, index=False)
    data.sample(min(1000, len(data)), random_state=42).sort_values("date").to_csv(
        SAMPLE_FILE, index=False, encoding="utf-8-sig")

    # 월별 기사 수 + 빠진 달 확인
    monthly = data.groupby(data["date"].dt.to_period("M")).size().rename("articles")
    full = pd.period_range(monthly.index.min(), monthly.index.max(), freq="M")
    monthly = monthly.reindex(full, fill_value=0)
    monthly.index.name = "month"
    monthly.to_csv(MONTHLY_FILE, encoding="utf-8-sig")

    print("\n===== 요약 =====")
    print(f"파일 {len(files)}개, 원본 {total:,}건")
    print(f"분석제외 {excluded.sum():,}건, 식별자 중복 {total - excluded.sum() - len(data):,}건 제거")
    size_mb = OUT_FILE.stat().st_size / 1024 ** 2
    print(f"최종 {len(data):,}건 → {OUT_FILE.relative_to(ROOT)} ({size_mb:,.0f}MB)")
    print("연도별:", data["date"].dt.year.value_counts().sort_index().to_dict())
    print(f"기간: {data['date'].min():%Y-%m-%d} ~ {data['date'].max():%Y-%m-%d}")
    print(f"언론사 수: {data['press'].nunique()}")
    empty = monthly[monthly == 0].index.astype(str).tolist()
    if empty:
        print(f"⚠ 기사가 0건인 달: {', '.join(empty)}  → 다운로드가 빠졌는지 확인하세요.")
    big = monthly[monthly >= 19000].index.astype(str).tolist()
    if big:
        print(f"⚠ 1만9천 건 이상인 달: {', '.join(big)}  → 다운로드 한도에 걸렸을 수 있으니 반월 단위로 나눠 받으세요.")


if __name__ == "__main__":
    main()
