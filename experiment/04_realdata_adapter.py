# -*- coding: utf-8 -*-
"""
04_realdata_adapter.py
실제 공개 운전행동 데이터에 '동일한 군집+KNN 파이프라인'을 적용하기 위한 어댑터.

본 발표의 실험은 재현 가능한 '합성 데이터'(01~03)로 수행했으나,
방법론은 아래 공개 데이터에 그대로 전이된다. 이 스크립트는 원시 센서
시계열을 '운전자(또는 주행 세션)당 특징 벡터'로 집계하여 02/03과
동일한 형식의 CSV(data/drivers_features.csv)로 변환한다.

지원 대상(둘 중 택1, data/real/ 에 내려받아 사용):
  (A) Kaggle "Driving Behavior" (motion sensors; AccX/Y/Z, GyroX/Y/Z, Class)
        https://www.kaggle.com/datasets/outofskills/driving-behavior
  (B) UAH-DriveSet (RobeSafe) 의 SEMANTIC_FINAL / RAW 가속도 로그
        http://www.robesafe.uah.es/personal/eduardo.romera/uah-driveset/

집계 특징(합성 데이터의 9개 특징에 대응):
  - 가속도 크기 평균/표준편차  -> speed_std, jerk 대용
  - 급가속/급제동 빈도(임계 초과 비율) -> harsh_accel_rate, harsh_brake_rate
  - 횡가속도 최대                -> max_lat_accel
  - 자이로(요레이트) 급변 빈도   -> harsh_corner_rate 대용(임계 초과 비율)
사용법:
    python experiment/04_realdata_adapter.py --src data/real/train_motion_data.csv
그 후 02_clustering.py / 03_knn.py 를 동일하게 실행하면 된다.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"


def aggregate_motion(df, window=50, g=9.81):
    """가속도/자이로 시계열을 window 단위로 끊어 세션 특징 벡터로 집계."""
    cols = {c.lower(): c for c in df.columns}
    ax = df[cols.get("accx", "AccX")].to_numpy(dtype=float)
    ay = df[cols.get("accy", "AccY")].to_numpy(dtype=float)
    az = df[cols.get("accz", "AccZ")].to_numpy(dtype=float)
    gx = df[cols.get("gyrox", "GyroX")].to_numpy(dtype=float)
    amag = np.sqrt(ax**2 + ay**2 + az**2)
    jerk = np.abs(np.diff(amag, prepend=amag[0]))

    rows = []
    for s in range(0, len(df) - window, window):
        sl = slice(s, s + window)
        rows.append({
            "avg_speed":        float(np.mean(amag[sl])) * 10,      # 대용 스케일
            "speed_std":        float(np.std(amag[sl])),
            "harsh_accel_rate": float(np.mean(ay[sl] > 0.3 * g) * 100),
            "harsh_brake_rate": float(np.mean(ay[sl] < -0.3 * g) * 100),
            "max_lat_accel":    float(np.max(np.abs(ax[sl]))),
            "headway_time":     float(1.0 / (1e-3 + np.std(amag[sl]))),  # 부드러울수록 큼
            "harsh_corner_rate": float(np.mean(np.abs(gx[sl]) > 0.5) * 100),  # 요레이트 급변 빈도
            "overspeed_ratio":  float(np.mean(amag[sl] > np.median(amag))),
            "jerk_mean":        float(np.mean(jerk[sl])),
        })
    out = pd.DataFrame(rows)
    out.insert(0, "driver_id", [f"R{idx:04d}" for idx in range(len(out))])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="실제 데이터 CSV 경로")
    ap.add_argument("--window", type=int, default=50)
    args = ap.parse_args()

    src = Path(args.src)
    if not src.exists():
        raise SystemExit(
            f"[!] {src} 없음. data/real/README.md 를 참고해 공개 데이터를 먼저 내려받으세요.")

    df = pd.read_csv(src)
    out = aggregate_motion(df, window=args.window)
    out.to_csv(DATA / "drivers_features.csv", index=False, encoding="utf-8-sig")
    print(f"실제 데이터 집계 완료: {len(out)} 세션 -> data/drivers_features.csv")
    print("이제 02_clustering.py, 03_knn.py 를 동일하게 실행하세요.")
    print("(외부 평가지표는 정답 라벨이 있을 때만 사용 가능 — Class 열을 truelabels로 매핑)")


if __name__ == "__main__":
    main()
