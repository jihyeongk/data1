"""분석셋에서 라벨링할 기사 2,000건을 뽑아 라벨링용 엑셀을 만든다. (README 5장)

사용법 (PythonProject3 폴더에서, preprocess.py 실행 후):
    python src/labeling/make_labeling_sample.py

입력:  data/processed/articles_analysis/
출력:
    data/labeled/labeling_2000.xlsx   라벨링 작업 파일 (가이드 / 파일럿_200 / 본라벨링_1800 / 재라벨링_200 / 진행현황)
    data/labeled/sample_meta.csv      표본 정보 (어느 층에서 뽑혔는지, 재라벨링 대상 여부) — 라벨러에게는 숨김

라벨은 리스크 단계(0~3) 하나만 붙인다 (유형 분류·이벤트 추출은 범위에서 제외).
라벨러는 1명이며, 본 라벨링을 마치고 1~2주 뒤 재라벨링 200건으로 자기 일치도를 잰다.

표본 구성 (총 2,000건):
    사전 후보 1,200건 = 사건 시기 300 + 종류 균형 600(종류별 100) + 무작위 300
    비후보     800건 = 사전에 안 걸린 기사, 연도 비율대로 무작위
    → 파일럿 200건 + 본 라벨링 1,800건, 그중 무작위 200건을 재라벨링
"""

from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.worksheet.datavalidation import DataValidation

ROOT = Path(__file__).resolve().parents[2]
IN_DIR = ROOT / "data" / "processed" / "articles_analysis"
OUT_DIR = ROOT / "data" / "labeled"
SEED = 42

TYPES = ["REG", "MAT", "PRD", "LOG", "GEO", "LAB"]
# 사건 시기(월). 앞 5개는 알려진 사건(날짜는 공식 발표로 확인 필요), 뒤 2개는 EDA E7에서 사전 비중이 급증한 달
EVENT_MONTHS = ["2023-07", "2023-10", "2024-04", "2024-07", "2025-04", "2026-03", "2026-05"]

N_EVENT, N_PER_TYPE, N_RANDOM_CAND, N_NONCAND = 300, 100, 300, 800
N_PILOT, N_RELABEL = 200, 200


def build_sample(a: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    a = a.copy()
    a["ym"] = a["date"].dt.strftime("%Y-%m")
    cand, non = a[a["dict_hit"]], a[~a["dict_hit"]]
    picked = []

    # 1) 사건 시기: 사건 달과 다음 달의 후보 중, 실제 발생 단서(L2+)가 있는 기사 우선
    months = set(EVENT_MONTHS) | {(pd.Period(m) + 1).strftime("%Y-%m") for m in EVENT_MONTHS}
    ev = cand[cand["ym"].isin(months)]
    ev = pd.concat([ev[ev["dict_cue"] == "L2+"].sample(frac=1, random_state=SEED),
                    ev[ev["dict_cue"] != "L2+"].sample(frac=1, random_state=SEED)])
    s1 = ev.head(N_EVENT).assign(stratum="후보_사건시기")
    picked.append(s1)
    used = set(s1["news_id"])

    # 2) 유형 균형: 유형별 100건 (드문 유형도 학습 데이터에 들어가도록)
    for t in TYPES:
        pool = cand[cand["dict_types"].str.contains(t) & ~cand["news_id"].isin(used)]
        s = pool.sample(min(N_PER_TYPE, len(pool)), random_state=SEED).assign(stratum=f"후보_종류_{t}")
        picked.append(s)
        used |= set(s["news_id"])

    # 3) 후보 무작위
    pool = cand[~cand["news_id"].isin(used)]
    s3 = pool.sample(N_RANDOM_CAND, random_state=SEED).assign(stratum="후보_무작위")
    picked.append(s3)

    # 4) 비후보: 연도 비율대로 (사전이 놓친 리스크 기사 확인용)
    share = non["date"].dt.year.value_counts(normalize=True)
    quota = (share * N_NONCAND).round().astype(int)
    quota.iloc[0] += N_NONCAND - quota.sum()
    for y, n in quota.items():
        picked.append(non[non["date"].dt.year == y].sample(n, random_state=SEED).assign(stratum="비후보"))

    s = pd.concat(picked).sample(frac=1, random_state=SEED).reset_index(drop=True)  # 층이 드러나지 않게 섞음
    assert len(s) == 2000 and s["news_id"].is_unique

    # 파일럿 200 (층 비율대로)
    pilot_idx = s.groupby("stratum", group_keys=False).apply(
        lambda g: g.sample(max(1, round(len(g) / len(s) * N_PILOT)), random_state=SEED)).index[:N_PILOT]
    if len(pilot_idx) < N_PILOT:
        rest = s.index.difference(pilot_idx)
        pilot_idx = pilot_idx.append(pd.Index(rng.choice(rest, N_PILOT - len(pilot_idx), replace=False)))
    s["set"] = np.where(s.index.isin(pilot_idx), "파일럿", "본라벨링")
    s = pd.concat([s[s["set"] == "파일럿"], s[s["set"] == "본라벨링"]]).reset_index(drop=True)
    s["label_id"] = [f"L{i:04d}" for i in range(1, len(s) + 1)]
    # 재라벨링 200: 2,000건 전체에서 층 비율대로 (라벨링 시트에는 표시하지 않음)
    rel = s.groupby("stratum", group_keys=False).apply(
        lambda g: g.sample(round(len(g) / len(s) * N_RELABEL), random_state=SEED + 1)).index
    if len(rel) < N_RELABEL:
        rel = rel.append(pd.Index(rng.choice(s.index.difference(rel), N_RELABEL - len(rel), replace=False)))
    s["relabel"] = s.index.isin(rel[:N_RELABEL])
    return s


# ---------------------------------------------------------------- 엑셀
FONT = "Arial"
HEAD = PatternFill("solid", fgColor="1F3864")
INPUT = PatternFill("solid", fgColor="FFF2CC")   # 입력할 칸
EXAMPLE = PatternFill("solid", fgColor="E2EFDA")
THIN = Side(style="thin", color="BFBFBF")
BOX = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)

INFO_COLS = [("label_id", "번호", 8), ("date", "날짜", 11), ("press", "언론사", 11),
             ("title_clean", "제목", 45), ("body_clean", "본문 (앞 200자)", 70), ("feats", "키워드 (기사 전체에서 추출, 상위 20)", 40)]
INPUT_COLS = [("risk_level", "리스크 단계\n(0~3)", 11), ("memo_flag", "메모 표시\n(해소/구조)", 11),
              ("memo", "판단 근거 메모", 34)]
TAIL_COLS = [("news_id", "뉴스 식별자", 26)]


def write_label_sheet(ws, df: pd.DataFrame) -> None:
    cols = INFO_COLS + INPUT_COLS + TAIL_COLS
    for j, (_, name, w) in enumerate(cols, 1):
        c = ws.cell(row=1, column=j, value=name)
        c.font = Font(name=FONT, bold=True, color="FFFFFF")
        c.fill = HEAD
        c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        c.border = BOX
        ws.column_dimensions[c.column_letter].width = w
    ws.row_dimensions[1].height = 32
    n_info = len(INFO_COLS)
    for i, r in enumerate(df.itertuples(index=False), 2):
        vals = [getattr(r, k) for k, _, _ in INFO_COLS] + [None] * len(INPUT_COLS) + [r.news_id]
        for j, v in enumerate(vals, 1):
            c = ws.cell(row=i, column=j, value=v)
            c.font = Font(name=FONT, size=9, color="808080" if j > n_info + len(INPUT_COLS) else "000000")
            c.alignment = Alignment(vertical="top", wrap_text=j in (4, 5, 6, n_info + len(INPUT_COLS) - 1))
            c.border = BOX
            if n_info < j <= n_info + len(INPUT_COLS):
                c.fill = INPUT
        ws.cell(row=i, column=2).number_format = "yyyy-mm-dd"
        ws.row_dimensions[i].height = 60
    last = len(df) + 1
    col = lambda k: next(j for j, (key, _, _) in enumerate(cols, 1) if key == k)
    from openpyxl.utils import get_column_letter as L
    dv_level = DataValidation(type="list", formula1='"0,1,2,3"', allow_blank=True,
                              error="0, 1, 2, 3 중에서 고르세요", showErrorMessage=True)
    dv_flag = DataValidation(type="list", formula1='"해소,구조"', allow_blank=True)
    for dv in (dv_level, dv_flag):
        ws.add_data_validation(dv)
    dv_level.add(f"{L(col('risk_level'))}2:{L(col('risk_level'))}{last}")
    dv_flag.add(f"{L(col('memo_flag'))}2:{L(col('memo_flag'))}{last}")
    ws.freeze_panes = "E2"
    ws.auto_filter.ref = f"A1:{L(len(cols))}{last}"


def write_guide(ws) -> None:
    ws.column_dimensions["A"].width = 22
    ws.column_dimensions["B"].width = 95
    rows = [
        ("라벨링 가이드", None, "title"),
        ("작업 방법", "‘파일럿_200’ → ‘본라벨링_1800’ 순서로 노란 칸만 입력합니다. 제목·본문·키워드를 읽고 판단하세요. 다른 칸은 고치지 마세요.", None),
        ("리스크 단계 (0~3)", "0 무관·해소 / 1 잠재(예고·검토·우려) / 2 발생(특정 기업·품목에 실제 영향) / 3 확산(산업 전반·국가 단위 영향)", None),
        ("공급 쪽 사건의 예", "통상·규제(수출통제·관세·제재) · 소재·원자재 수급 · 생산 차질(화재·정전·지진) · 물류 · 지정학 · 노동(파업). 라벨로 따로 적지는 않습니다.", None),
        ("메모 표시", "단계 0 중 ‘해소’(리스크가 풀림) 또는 ‘구조’(인력 부족·의존도 같은 구조적 문제)면 선택합니다.", None),
        ("판단 근거 메모", "애매했던 기사는 짧게 이유를 적습니다. 두 단계 사이에서 고민되면 낮은 단계를 고르고 메모를 남깁니다.", None),
        ("재라벨링_200 시트", "본 라벨링을 모두 마치고 1~2주 뒤에 엽니다. 앞에서 라벨링한 기사 중 200건이 순서를 바꿔 들어 있으니, 이전 답을 보지 말고 다시 판단하세요 (자기 일치도 계산용).", None),
        ("하루 분량", "하루 200~300건씩 나눠 하면 기준이 흔들리지 않습니다.", None),
        ("", None, None),
        ("세 가지 질문", "세 질문에 모두 ‘예’여야 단계 1 이상입니다.", "head"),
        ("① 공급 쪽 사건인가?", "생산·조달·운송·인력에 차질을 주거나 줄 수 있는 사건. 실적·주가·수요 둔화·투자 계획·정부 지원책은 아님", None),
        ("② 반도체 공급망인가?", "한국 반도체 기업, 또는 이들이 의존하는 해외 공급처(일본 소재, 대만 파운드리, 미국 장비 등). 다른 산업만 다룬 기사는 아님", None),
        ("③ 구체적 사건이 있나?", "특정 조치·사고·분쟁이 기사에 나와야 함. 막연한 ‘위기’ 칼럼이나 일반 전망은 0", None),
        ("", None, None),
        ("자주 헷갈리는 경우", None, "head"),
        ("자발적 감산", "업황 때문에 기업이 스스로 줄이는 감산 → 0", None),
        ("원가 상승만", "원재료비가 올랐지만 수급 차질은 없음 → 0", None),
        ("주식 기사 형식", "형식과 상관없이 핵심 내용이 공급 사건이면 내용으로 판단", None),
        ("후속·분석 기사", "이미 일어난 사건의 후속 기사는 그 사건의 단계를 그대로 (예: 시행된 수출규제의 영향 분석 → 3)", None),
        ("회복 중", "차질이 남아 있으면 사건 단계 유지, 완전히 정상화되면 0 + 해소", None),
        ("", None, None),
        ("입력 예시 (형식 참고용)", None, "head"),
    ]
    r = 1
    for a, b, kind in rows:
        ws.cell(row=r, column=1, value=a)
        if b:
            ws.cell(row=r, column=2, value=b)
        for c in (ws.cell(row=r, column=1), ws.cell(row=r, column=2)):
            c.font = Font(name=FONT, size=14 if kind == "title" else 10, bold=kind in ("title", "head") or c.column == 1)
            c.alignment = Alignment(wrap_text=True, vertical="top")
        r += 1
    example = [("제목", "日 수출 규제 장기화땐 심각한 타격"), ("리스크 단계", 3),
               ("메모 표시", "(비움)"), ("판단 근거 메모", "시행된 수출규제의 후속 기사 → 사건 단계 유지")]
    for a, b in example:
        ws.cell(row=r, column=1, value=a).font = Font(name=FONT, size=10)
        c = ws.cell(row=r, column=2, value=b)
        c.font = Font(name=FONT, size=10)
        c.fill = EXAMPLE
        r += 1
    ws.cell(row=r + 1, column=1, value="자세한 기준: README 4장").font = Font(name=FONT, size=9, italic=True, color="808080")


def write_progress(ws, sheets: dict) -> None:
    ws.column_dimensions["A"].width = 26
    for k in "BCDE":
        ws.column_dimensions[k].width = 16
    hdr = ["항목"] + list(sheets) + ["합계"]
    for j, h in enumerate(hdr, 1):
        c = ws.cell(row=1, column=j, value=h)
        c.font = Font(name=FONT, bold=True, color="FFFFFF")
        c.fill = HEAD
    items = [("전체 기사 수", "COUNTA('{s}'!A2:A{n})"), ("단계 입력 완료", "COUNT('{s}'!G2:G{n})"),
             ("단계 0", "COUNTIF('{s}'!G2:G{n},0)"), ("단계 1", "COUNTIF('{s}'!G2:G{n},1)"),
             ("단계 2", "COUNTIF('{s}'!G2:G{n},2)"), ("단계 3", "COUNTIF('{s}'!G2:G{n},3)"),
             ("메모: 해소", "COUNTIF('{s}'!H2:H{n},\"해소\")"), ("메모: 구조", "COUNTIF('{s}'!H2:H{n},\"구조\")")]
    for i, (name, f) in enumerate(items, 2):
        ws.cell(row=i, column=1, value=name).font = Font(name=FONT)
        for j, (s, n) in enumerate(sheets.items(), 2):
            ws.cell(row=i, column=j, value="=" + f.format(s=s, n=n + 1)).font = Font(name=FONT)
        ws.cell(row=i, column=len(sheets) + 2, value=f"=SUM(B{i}:C{i})").font = Font(name=FONT, bold=True)
    r = len(items) + 2
    ws.cell(row=r, column=1, value="진행률").font = Font(name=FONT, bold=True)
    for j in range(2, len(sheets) + 2):
        L = chr(ord("A") + j - 1)
        c = ws.cell(row=r, column=j, value=f"=IFERROR({L}3/{L}2,0)")
        c.number_format = "0.0%"
        c.font = Font(name=FONT, bold=True)
    T = chr(ord("A") + len(sheets) + 1)
    c = ws.cell(row=r, column=len(sheets) + 2, value=f"=IFERROR({T}3/{T}2,0)")
    c.number_format = "0.0%"
    c.font = Font(name=FONT, bold=True)
    ws.cell(row=1, column=len(sheets) + 2).value = "합계 (파일럿+본)"
    ws.cell(row=r + 2, column=1, value="이 시트는 자동 계산됩니다. 입력하지 마세요.").font = Font(name=FONT, size=9, italic=True, color="808080")


def main() -> None:
    a = pd.read_parquet(IN_DIR, columns=["news_id", "date", "press", "title_clean", "body_clean",
                                         "features", "dict_types", "dict_hit", "dict_cue"])
    a["date"] = pd.to_datetime(a["date"])
    s = build_sample(a)
    s["feats"] = s["features"].fillna("").str.split(",").str[:20].str.join(", ")

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    wb = Workbook()
    write_guide(wb.active)
    wb.active.title = "가이드"
    sheets = {}
    for name, part in [("파일럿_200", s[s["set"] == "파일럿"]), ("본라벨링_1800", s[s["set"] == "본라벨링"])]:
        write_label_sheet(wb.create_sheet(name), part)
        sheets[name] = len(part)
    rel = s[s["relabel"]].sample(frac=1, random_state=SEED + 2).copy()
    rel["label_id"] = [f"R{i:03d}" for i in range(1, len(rel) + 1)]  # 원래 번호를 숨겨 이전 답을 찾지 않게 함
    s.loc[rel.index, "relabel_id"] = rel["label_id"]
    write_label_sheet(wb.create_sheet("재라벨링_200"), rel)
    sheets["재라벨링_200"] = len(rel)
    write_progress(wb.create_sheet("진행현황"), sheets)
    wb.save(OUT_DIR / "labeling_2000.xlsx")
    s[["label_id", "news_id", "date", "set", "stratum", "relabel", "relabel_id", "dict_types", "dict_cue"]].to_csv(
        OUT_DIR / "sample_meta.csv", index=False, encoding="utf-8-sig")

    print("표본 2,000건 →", (OUT_DIR / "labeling_2000.xlsx").relative_to(ROOT))
    print(s.groupby("stratum").size().to_string())
    print("연도별:", s["date"].dt.year.value_counts().sort_index().to_dict())
    print("파일럿", (s["set"] == "파일럿").sum(), "/ 재라벨링", int(s["relabel"].sum()))


if __name__ == "__main__":
    main()
