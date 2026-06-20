# -*- coding: utf-8 -*-
"""
03_knn.py
신규 운전자를 '발굴된 페르소나'에 실시간 배정하는 분류기(9장 KNN).

오프라인: K-means로 페르소나 발굴(02) -> 이를 정답 라벨로 사용
온라인:  새 운전자가 들어오면 KNN으로 가장 가까운 페르소나에 배정

강의 9장 핵심 개념 실증:
  - instance-based / lazy learning (학습 시 저장, 예측 시 거리 계산)
  - 거리척도(표준화 후 Euclidean)
  - K 선택과 over/underfitting trade-off
  - Weighted KNN(거리 가중 투표) 비교
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (accuracy_score, confusion_matrix,
                             classification_report, roc_auc_score)

import _plotstyle as ps

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
FIG = ROOT / "figures"

FEATS = ["avg_speed", "speed_std", "harsh_accel_rate", "harsh_brake_rate",
         "max_lat_accel", "headway_time", "harsh_corner_rate", "overspeed_ratio", "jerk_mean"]
ORDER = ["공격적 주행형", "안정적 주행형", "방어적 주행형"]


def main():
    df = pd.read_csv(DATA / "drivers_clustered.csv")
    X = df[FEATS].values
    y = df["persona"].values

    scaler = StandardScaler().fit(X)
    Xs = scaler.transform(X)

    Xtr, Xte, ytr, yte = train_test_split(
        Xs, y, test_size=0.3, random_state=42, stratify=y)

    # --- K 선택: train CV 정확도 vs test 정확도 (over/underfitting) ---
    # K를 학습표본 크기 가까이까지 확장해야 '과소적합(큰 K)' 구간이 드러난다.
    Ks = list(range(1, 30)) + list(range(30, 151, 10))
    cv_acc, cv_std, te_acc = [], [], []
    for k in Ks:
        knn = KNeighborsClassifier(n_neighbors=k)
        scores = cross_val_score(knn, Xtr, ytr, cv=5)
        cv_acc.append(scores.mean()); cv_std.append(scores.std())
        knn.fit(Xtr, ytr)
        te_acc.append(accuracy_score(yte, knn.predict(Xte)))

    # 1-표준오차 규칙: 최고 CV정확도의 1SE 이내에서 '가장 단순한(작은) K' 선택
    cv_acc = np.array(cv_acc); cv_std = np.array(cv_std)
    i_best = int(np.argmax(cv_acc))
    thresh = cv_acc[i_best] - cv_std[i_best] / np.sqrt(5)
    best_k = int(Ks[int(np.argmax(cv_acc >= thresh))])

    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    ax.plot(Ks, cv_acc, "o-", ms=4, color=ps.PALETTE[1], label="학습 교차검증 정확도")
    ax.plot(Ks, te_acc, "s--", ms=4, color=ps.PALETTE[0], label="테스트 정확도")
    ax.axvline(best_k, ls=":", color="gray", label=f"선택 K={best_k} (1-SE 규칙)")
    ax.annotate("K 작음 → 과적합\n(노이즈·이상치에 민감)", xy=(1, te_acc[0]),
                xytext=(8, 0.78), fontsize=9, color="dimgray",
                arrowprops=dict(arrowstyle="->", color="dimgray"))
    ax.annotate("K 너무 큼 → 과소적합\n(다수 클래스로 쏠림, 경계 소멸)", xy=(150, te_acc[-1]),
                xytext=(55, 0.62), fontsize=9, color="dimgray",
                arrowprops=dict(arrowstyle="->", color="dimgray"))
    ax.set_title("KNN: K 값에 따른 정확도 (과적합 ↔ 과소적합 trade-off)")
    ax.set_xlabel("이웃 수 K"); ax.set_ylabel("정확도"); ax.legend(loc="lower left")
    fig.savefig(FIG / "fig4_knn_k_selection.png")
    plt.close(fig)

    # --- 최종 모델: 일반 KNN vs 거리가중 KNN ---
    knn = KNeighborsClassifier(n_neighbors=best_k).fit(Xtr, ytr)
    acc_uniform = accuracy_score(yte, knn.predict(Xte))
    wknn = KNeighborsClassifier(n_neighbors=best_k, weights="distance").fit(Xtr, ytr)
    acc_weighted = accuracy_score(yte, wknn.predict(Xte))

    # 분류 성능 상세는 최종 채택 모델(가중 KNN) 기준으로 산출
    yhat = wknn.predict(Xte)
    cm = confusion_matrix(yte, yhat, labels=ORDER)
    report = classification_report(yte, yhat, labels=ORDER,
                                   output_dict=True, zero_division=0)
    # 다중분류 ROC-AUC: One-vs-Rest, 매크로 평균 (predict_proba 사용)
    proba_te = wknn.predict_proba(Xte)
    auc_macro = roc_auc_score(yte, proba_te, labels=list(wknn.classes_),
                              multi_class="ovr", average="macro")
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(3)); ax.set_yticks(range(3))
    ax.set_xticklabels(ORDER, rotation=20, ha="right"); ax.set_yticklabels(ORDER)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=12)
    ax.set_title(f"KNN 페르소나 배정 혼동행렬 (K={best_k})")
    ax.set_xlabel("예측 페르소나"); ax.set_ylabel("실제 페르소나")
    fig.colorbar(im, fraction=0.046, pad=0.04)
    fig.savefig(FIG / "fig5_knn_confusion.png")
    plt.close(fig)

    # --- 신규 운전자 예측 예시 ---
    examples = pd.DataFrame([
        {"avg_speed": 99, "speed_std": 19, "harsh_accel_rate": 15, "harsh_brake_rate": 14,
         "max_lat_accel": 4.6, "headway_time": 0.8, "harsh_corner_rate": 12,
         "overspeed_ratio": 0.38, "jerk_mean": 3.4},
        {"avg_speed": 76, "speed_std": 10, "harsh_accel_rate": 6, "harsh_brake_rate": 5,
         "max_lat_accel": 3.0, "headway_time": 1.6, "harsh_corner_rate": 5,
         "overspeed_ratio": 0.14, "jerk_mean": 2.1},
        {"avg_speed": 63, "speed_std": 6, "harsh_accel_rate": 2, "harsh_brake_rate": 2,
         "max_lat_accel": 2.0, "headway_time": 2.5, "harsh_corner_rate": 2,
         "overspeed_ratio": 0.04, "jerk_mean": 1.3},
    ])
    ex_pred = wknn.predict(scaler.transform(examples[FEATS].values))
    ex_proba = wknn.predict_proba(scaler.transform(examples[FEATS].values))

    results = {
        "best_k": int(best_k),
        "test_accuracy_uniform": round(float(acc_uniform), 3),
        "test_accuracy_weighted": round(float(acc_weighted), 3),
        "roc_auc_macro_ovr": round(float(auc_macro), 3),
        "classes": list(wknn.classes_),
        "confusion_labels": ORDER,
        "confusion_matrix": cm.tolist(),
        "classification_report": report,
        "examples": [
            {"input_summary": {"avg_speed": float(r.avg_speed), "headway_time": float(r.headway_time),
                               "harsh_brake_rate": float(r.harsh_brake_rate)},
             "predicted": ex_pred[i],
             "proba": {c: round(float(p), 2) for c, p in zip(wknn.classes_, ex_proba[i])}}
            for i, r in enumerate(examples.itertuples())
        ],
    }
    (DATA / "knn_results.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    print("=== KNN 결과 ===")
    print(f"선택 K={best_k}")
    print(f"테스트 정확도: 일반 KNN={acc_uniform:.3f}, 거리가중 KNN={acc_weighted:.3f}")
    print("\n혼동행렬:\n", pd.DataFrame(cm, index=ORDER, columns=ORDER))
    print("\n신규 운전자 예측 예시:")
    for ex in results["examples"]:
        print(f"  평균속도{ex['input_summary']['avg_speed']:.0f} "
              f"차간{ex['input_summary']['headway_time']:.1f}s -> {ex['predicted']} {ex['proba']}")


if __name__ == "__main__":
    main()
