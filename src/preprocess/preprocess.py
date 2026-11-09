"""빅카인즈 병합 데이터를 전처리해 분석셋을 만든다.

사용법 (PythonProject3 폴더에서, bigkinds_loader.py 실행 후):
    python src/preprocess/preprocess.py

입력:  data/raw/bigkinds_merged.parquet
출력:
    data/processed/articles_index.parquet     전체 기사의 중복 그룹·관련성 표시 (리스크 지수 분모·강도 계산용, 본문 없음)
    data/processed/articles_analysis/         최종 분석셋 (중복 대표 + 반도체 관련 기사, 형태소 토큰 포함)
                                              월별 파일로 나눠 저장 → 읽기: pd.read_parquet("data/processed/articles_analysis")
    data/processed/preprocess_summary.csv     단계별 건수 (보고서 2.1 표에 사용)
    data/processed/analysis_sample.csv        분석셋 무작위 1,000건 미리보기

단계:
    1. 텍스트 정제   제목 말머리([단독] 등), 기자명·이메일·특수문자 제거
    2. 결측·짧은 기사 제거
    3. 중복 묶기     같은 날 제목이 비슷한(문자 n-gram 코사인 ≥ 0.8) 기사를 한 그룹으로 묶고 대표 1건만 분석셋에 남김
                     (group_size = 같은 내용을 보도한 기사 수 → 리스크 지수의 강도로 활용)
    4. 관련성 필터   반도체가 주제인 기사만 남김
    5. 형태소 분석   kiwipiepy 명사 추출 + 불용어 제거
    6. 리스크 사전   유형별 키워드 매칭 결과(dict_types)와 단계 단서(dict_cue) 표시 → 라벨링 후보 추출에 사용
"""

import re
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path(__file__).resolve().parents[2]
IN_FILE = ROOT / "data" / "raw" / "bigkinds_merged.parquet"
OUT_DIR = ROOT / "data" / "processed"

SIM_THRESHOLD = 0.8  # 중복 판정 기준 (EDA 결과에 따라 조정)

# ---------------------------------------------------------------- 사전
# 반도체 산업어: 관련성 필터에 사용
INDUSTRY_TERMS = [
    "반도체", "메모리", "D램", "디램", "DRAM", "낸드", "NAND", "파운드리", "HBM", "웨이퍼",
    "시스템반도체", "비메모리", "팹리스", "칩", "칩스법", "삼성전자", "SK하이닉스", "하이닉스",
    "TSMC", "마이크론", "인텔", "ASML", "엔비디아",
]
INDUSTRY_RE = re.compile("|".join(map(re.escape, INDUSTRY_TERMS)), re.IGNORECASE)

# 리스크 유형 사전 (README 4.2)
RISK_DICT = {
    "REG": ["수출규제", "수출 규제", "수출통제", "수출 통제", "관세", "제재", "엔티티 리스트", "블랙리스트",
            "화이트리스트", "규제 강화", "반도체법", "칩스법", "수입 규제"],
    "MAT": ["불화수소", "포토레지스트", "네온", "희토류", "갈륨", "게르마늄", "소재 수급", "원자재",
            "품귀", "공급 부족", "수급 불안", "공급난"],
    "PRD": ["화재", "정전", "지진", "가동 중단", "가동중단", "생산 차질", "생산차질", "셧다운",
            "폭발", "누출", "단수", "홍수", "가뭄"],
    "LOG": ["물류", "해운", "운임", "항만", "선적", "통관", "컨테이너", "운송 차질"],
    "GEO": ["대만 해협", "양안", "미중 갈등", "미·중 갈등", "패권", "전쟁", "러시아", "우크라이나",
            "지정학", "봉쇄", "디커플링"],
    "LAB": ["파업", "노조", "쟁의", "인력 부족", "인력난"],
}
RISK_RE = {k: re.compile("|".join(map(re.escape, v))) for k, v in RISK_DICT.items()}

# 단계 단서어 (README 4.1): L1 = 예고·우려, L2+ = 실제 발생
CUE_L1 = re.compile("검토|우려|가능성|경고|전망|위기|긴장|예고|비상|촉각|불안")
CUE_L2 = re.compile("중단|시행|발효|차질|피해|발동|단행|부과|중지|타격|셧다운")

STOPWORDS = set("""
기자 뉴스 오늘 이번 지난 올해 내년 작년 전년 대비 관련 통해 위해 경우 이날 당시 최근 현재 이후 이전
가운데 정도 수준 규모 부분 문제 결과 상황 사실 계획 예정 가능 대상 이상 이하 기준 각각 모두 다른
업계 회사 기업 시장 사업 분야 산업 제품 주가 지수 투자 증권 거래 전날 하루 오전 오후 이어 한편
설명 강조 발표 진행 추진 확대 증가 감소 상승 하락 기록 예상 분석 평가 제공 지원 운영 개최 참석
""".split())

# ---------------------------------------------------------------- 1. 정제
TITLE_TAG = re.compile(r"^\s*(\[[^\]]{1,15}\]|【[^】]{1,15}】|<[^>]{1,15}>)\s*|\s*(\[[^\]]{1,15}\]|【[^】]{1,15}】)\s*$")
BODY_NOISE = [
    re.compile(r"\([^)]{0,20}=[^)]{0,20}\)"),             # (서울=뉴스1) 같은 통신사 표기
    re.compile(r"[가-힣]{2,4}\s?(기자|특파원)\s?=?"),        # 홍길동 기자 =
    re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+"),                 # 이메일
    re.compile(r"ⓒ|©|▶|☞|■|▲|△|◆|◇|※|●|○|·{2,}"),
    re.compile(r"\.\.+\s*$"),                               # 빅카인즈 200자 잘림 표시 ..
]
SPACES = re.compile(r"\s+")


def clean_title(t: str) -> str:
    t = t or ""
    for _ in range(2):  # 앞뒤 말머리가 여러 개인 경우
        t = TITLE_TAG.sub(" ", t)
    return SPACES.sub(" ", t).strip()


def clean_body(b: str) -> str:
    b = (b or "").replace("\n", " ")
    for p in BODY_NOISE:
        b = p.sub(" ", b)
    return SPACES.sub(" ", b).strip()


# ---------------------------------------------------------------- 3. 중복 묶기
def group_near_duplicates(df: pd.DataFrame) -> pd.Series:
    """같은 날짜 안에서 제목 유사도 ≥ SIM_THRESHOLD 인 기사들을 같은 그룹으로 묶는다."""
    norm = df["title_clean"].str.replace(r"[^0-9A-Za-z가-힣]", "", regex=True)
    vec = TfidfVectorizer(analyzer="char", ngram_range=(2, 3), min_df=2, sublinear_tf=True)
    X = vec.fit_transform(norm)  # 행 단위 L2 정규화 → 내적 = 코사인 유사도

    group = np.empty(len(df), dtype=np.int64)
    next_id = 0
    positions = pd.Series(np.arange(len(df)), index=df.index)
    for _, idx in df.groupby("date").groups.items():
        pos = positions.loc[idx].to_numpy()
        sim = X[pos] @ X[pos].T
        sim.data[sim.data < SIM_THRESHOLD] = 0
        sim.eliminate_zeros()
        n, labels = connected_components(sim, directed=False)
        group[pos] = labels + next_id
        next_id += n
    return pd.Series(group, index=df.index)


# ---------------------------------------------------------------- 5. 형태소 분석
def tokenize(texts: pd.Series) -> list[str]:
    from kiwipiepy import Kiwi
    kiwi = Kiwi(num_workers=-1)  # CPU 코어를 모두 사용
    texts = texts.tolist()
    out, chunk, t0 = [], 20000, time.time()
    for s in range(0, len(texts), chunk):
        for tokens in kiwi.tokenize(texts[s:s + chunk], split_complex=False):
            nouns = [t.form for t in tokens
                     if t.tag in ("NNG", "NNP", "SL") and len(t.form) > 1 and t.form not in STOPWORDS]
            out.append(" ".join(nouns))
        print(f"    {len(out):,}/{len(texts):,} ({time.time() - t0:.0f}초)", flush=True)
    return out


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(IN_FILE)
    steps = [("① 원시 수집 (병합·분석제외 제거 후)", len(df))]
    print(f"입력 {len(df):,}건")

    # 1. 정제
    df["title_clean"] = df["title"].map(clean_title)
    df["body_clean"] = df["body"].map(clean_body)

    # 2. 결측·짧은 기사 제거
    short = (df["title_clean"].str.len() < 5) | (df["body_clean"].str.len() < 30)
    df = df[~short].copy()
    steps.append(("결측·짧은 기사 제거", len(df)))
    print(f"[2] 짧은 기사 {short.sum():,}건 제거 → {len(df):,}건")

    # 3. 중복 묶기
    df = df.sort_values(["date", "press"]).reset_index(drop=True)
    df["dup_group"] = group_near_duplicates(df)
    df["group_size"] = df.groupby("dup_group")["news_id"].transform("size")
    df["n_press"] = df.groupby("dup_group")["press"].transform("nunique")
    # 대표 기사: 그룹에서 키워드가 가장 많은(정보가 많은) 기사
    df["_kw_len"] = df["keywords"].fillna("").str.len()
    rep_idx = df.sort_values("_kw_len", ascending=False).groupby("dup_group").head(1).index
    df["is_representative"] = df.index.isin(rep_idx)
    df = df.drop(columns="_kw_len")
    n_dedup = int(df["is_representative"].sum())
    steps.append(("② 중복 제거 (유사 제목 그룹 대표만)", n_dedup))
    print(f"[3] 중복 그룹 {df['dup_group'].nunique():,}개 → 대표 기사 {n_dedup:,}건 "
          f"(중복 {len(df) - n_dedup:,}건)")

    # 4. 관련성 필터
    title_hit = df["title_clean"].str.contains(INDUSTRY_RE)
    cat_hit = df["category1"].eq("경제>반도체")
    kw_hits = df["keywords"].fillna("").str.count(INDUSTRY_RE)
    df["relevant"] = title_hit | cat_hit | (kw_hits >= 3)
    df["relevance_reason"] = np.select([title_hit, cat_hit, kw_hits >= 3],
                                       ["title", "category", "keywords"], "none")
    analysis = df[df["is_representative"] & df["relevant"]].copy()
    steps.append(("③ 관련성 필터 (최종 분석셋)", len(analysis)))
    print(f"[4] 관련성 필터 → 분석셋 {len(analysis):,}건")

    # 5. 형태소 분석 (분석셋만)
    print("[5] 형태소 분석 중... (수 분 걸릴 수 있음)")
    analysis["text"] = analysis["title_clean"] + " " + analysis["body_clean"]
    analysis["tokens"] = tokenize(analysis["text"])
    # 모델 입력: 제목 + 본문 200자 + 특성추출 상위 20개 (본문 잘림 보완)
    top_feats = analysis["features"].fillna("").str.split(",").str[:20].str.join(" ")
    analysis["model_text"] = analysis["title_clean"] + " [SEP] " + analysis["body_clean"] + " [SEP] " + top_feats

    # 6. 리스크 사전 매칭 (제목 + 본문 + 키워드)
    risk_src = analysis["text"] + " " + analysis["keywords"].fillna("").str.replace(",", " ")
    hits = pd.DataFrame({k: risk_src.str.contains(p) for k, p in RISK_RE.items()})
    analysis["dict_types"] = hits.apply(lambda r: ";".join(r.index[r]), axis=1)
    analysis["dict_hit"] = hits.any(axis=1)
    analysis["dict_cue"] = np.select(
        [analysis["text"].str.contains(CUE_L2), analysis["text"].str.contains(CUE_L1)], ["L2+", "L1"], "")
    steps.append(("④ 리스크 사전 매칭 기사 (라벨링 후보)", int(analysis["dict_hit"].sum())))

    # 저장
    index_cols = ["news_id", "date", "press", "category1", "dup_group", "group_size", "n_press",
                  "is_representative", "relevant", "relevance_reason"]
    df[index_cols].to_parquet(OUT_DIR / "articles_index.parquet", index=False)
    out_dir = OUT_DIR / "articles_analysis"
    shutil.rmtree(out_dir, ignore_errors=True)  # 다시 실행할 때 이전 결과와 섞이지 않도록
    analysis["ym"] = analysis["date"].dt.strftime("%Y-%m")
    analysis.drop(columns=["body", "text", "excluded", "source_file"]).to_parquet(
        out_dir, index=False, partition_cols=["ym"], compression="zstd")
    analysis.sample(min(1000, len(analysis)), random_state=42).sort_values("date").drop(
        columns=["text", "body"]).to_csv(OUT_DIR / "analysis_sample.csv", index=False, encoding="utf-8-sig")
    summary = pd.DataFrame(steps, columns=["단계", "건수"])
    summary.to_csv(OUT_DIR / "preprocess_summary.csv", index=False, encoding="utf-8-sig")

    print("\n===== 전처리 요약 =====")
    print(summary.to_string(index=False))
    print("\n관련성 판정 근거:", analysis["relevance_reason"].value_counts().to_dict())
    print("연도별 분석셋:", analysis["date"].dt.year.value_counts().sort_index().to_dict())
    type_counts = analysis["dict_types"].str.split(";").explode().replace("", np.nan).dropna().value_counts()
    print("사전 유형별 기사 수:", type_counts.to_dict())
    print("단계 단서:", analysis["dict_cue"].replace("", "없음").value_counts().to_dict())
    print(f"\n완료 ({time.time() - t0:.0f}초) → {OUT_DIR.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
