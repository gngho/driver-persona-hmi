# -*- coding: utf-8 -*-
"""
01_make_data.py
운전 스타일 군집화용 합성 주행행동 데이터 생성.

운전 스타일 연구(예: UAH-DriveSet의 normal/aggressive/drowsy 라벨,
ISO 15622 차간거리, 텔레매틱스 기반 운전자 프로파일링 문헌)에서
반복적으로 쓰이는 특징을 근거로 3개 잠재 스타일을 생성한다.

  - 공격적(aggressive)   : 고속, 큰 속도변동, 급가속/급제동 多, 짧은 차간거리, 과속 多
  - 안정적(normal)       : 중간 수준
  - 방어적(defensive)    : 저속, 부드러운 가감속, 긴 차간거리, 과속 少

생성 후 '스타일 라벨은 제거'하고 군집분석(비지도)에 투입한다.
라벨은 외부 평가지표(Rand Index, 정확도) 검증 용도로만 따로 보관한다.
"""
import numpy as np
import pandas as pd
from pathlib import Path

RNG = np.random.default_rng(42)
OUT = Path(__file__).resolve().parent.parent / "data"
OUT.mkdir(exist_ok=True)

# 특징(feature) 정의: (이름, 한글설명, 단위)
FEATURES = [
    ("avg_speed",        "평균 주행속도",        "km/h"),
    ("speed_std",        "속도 변동성",          "km/h"),
    ("harsh_accel_rate", "급가속 빈도",          "회/100km"),
    ("harsh_brake_rate", "급제동 빈도",          "회/100km"),
    ("max_lat_accel",    "최대 횡가속도(코너링)", "m/s^2"),
    ("headway_time",     "차간거리(시간간격)",    "s"),
    ("harsh_corner_rate", "급격한 선회 빈도",     "회/100km"),
    ("overspeed_ratio",  "과속 시간 비율",        "0-1"),
    ("jerk_mean",        "저크(가가속도) 평균",   "m/s^3"),
]
COLS = [f[0] for f in FEATURES]

# 스타일별 (평균, 표준편차).
#  - 각 특징의 공격적<->방어적 '방향(대소관계)'은 선행 문헌에 근거.
#  - 구체적 수치는 그 방향에 부합하도록 설정한 plausible parameter(특정 연구 측정값 인용 X).
#  - 표준편차는 스타일 간 현실적 중첩을 만들어 평가수치를 현실화하는 '설계 변수'.
#  근거 매핑(공격적일수록):
#    avg_speed↑ / speed_std↑           : Martinez 2018, Murphey 2009
#    harsh_accel↑ / harsh_brake↑       : Li 2022, Kontaxi 2025
#    max_lat_accel↑ / harsh_corner↑    : Martinez 2018, Li 2022, Kontaxi 2025
#    headway_time↓ (THW 짧음)          : Martinez 2018
#    overspeed_ratio↑                  : Kontaxi 2025
#    jerk_mean↑                        : Murphey 2009 (jerk로 calm/normal/aggressive 분류)
PROFILES = {
    "공격적": {
        "avg_speed":        (95, 16),
        "speed_std":        (18, 5.0),
        "harsh_accel_rate": (14, 5.0),
        "harsh_brake_rate": (13, 5.0),
        "max_lat_accel":    (4.5, 1.0),
        "headway_time":     (0.9, 0.35),
        "harsh_corner_rate": (10.5, 5.0),
        "overspeed_ratio":  (0.35, 0.12),
        "jerk_mean":        (3.2, 0.8),
    },
    "안정적": {
        "avg_speed":        (80, 14),
        "speed_std":        (11, 4.0),
        "harsh_accel_rate": (7, 3.2),
        "harsh_brake_rate": (6.5, 3.2),
        "max_lat_accel":    (3.0, 0.8),
        "headway_time":     (1.5, 0.40),
        "harsh_corner_rate": (5.0, 3.5),
        "overspeed_ratio":  (0.17, 0.08),
        "jerk_mean":        (2.2, 0.6),
    },
    "방어적": {
        "avg_speed":        (67, 13),
        "speed_std":        (7, 3.0),
        "harsh_accel_rate": (3, 2.0),
        "harsh_brake_rate": (2.8, 2.0),
        "max_lat_accel":    (2.2, 0.6),
        "headway_time":     (2.3, 0.45),
        "harsh_corner_rate": (2.0, 1.8),
        "overspeed_ratio":  (0.06, 0.04),
        "jerk_mean":        (1.5, 0.5),
    },
}

N_PER = 120  # 스타일당 운전자 수


def sample_group(name, prof, n):
    data = {}
    for col in COLS:
        mu, sd = prof[col]
        vals = RNG.normal(mu, sd, n)
        # 물리적으로 음수 불가한 특징 클리핑
        if col in ("speed_std", "harsh_accel_rate", "harsh_brake_rate",
                   "max_lat_accel", "headway_time", "harsh_corner_rate",
                   "overspeed_ratio", "jerk_mean", "avg_speed"):
            vals = np.clip(vals, 0, None)
        if col == "overspeed_ratio":
            vals = np.clip(vals, 0, 1)
        data[col] = vals
    df = pd.DataFrame(data)
    df.insert(0, "true_style", name)
    return df


def main():
    parts = [sample_group(name, prof, N_PER) for name, prof in PROFILES.items()]
    df = pd.concat(parts, ignore_index=True)
    df = df.sample(frac=1.0, random_state=42).reset_index(drop=True)  # 셔플
    df.insert(0, "driver_id", [f"D{idx:04d}" for idx in range(len(df))])

    # 군집분석에 투입할 파일(라벨 없음)
    df.drop(columns=["true_style"]).to_csv(OUT / "drivers_features.csv",
                                           index=False, encoding="utf-8-sig")
    # 검증용 정답 라벨(외부 평가지표 전용)
    df[["driver_id", "true_style"]].to_csv(OUT / "drivers_truelabels.csv",
                                           index=False, encoding="utf-8-sig")
    print(f"생성 완료: {len(df)}명, 특징 {len(COLS)}개")
    print(df.groupby("true_style")[COLS].mean().round(2).T)


if __name__ == "__main__":
    main()
