# -*- coding: utf-8 -*-
"""
02_clustering.py
운전자 페르소나 비지도 발굴: 표준화 -> K 결정(Elbow/Silhouette) -> K-means
-> PCA 2D 시각화 -> 페르소나 프로파일(레이더) -> 내부/외부 평가지표.

강의 8장 핵심 개념 실증:
  - 거리기반이므로 '표준화(scaling)' 필수 (단위 다른 특징; 강의에서 강조)
  - K-means 동작: 중심 초기화 -> 할당 -> 중심 갱신 반복
  - K 결정: Elbow(SSE) + Silhouette
  - 내부 평가: SSE, Silhouette / 외부 평가: Adjusted Rand Index, 정확도
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import (silhouette_score, silhouette_samples,
                             adjusted_rand_score, accuracy_score)
from sklearn.decomposition import PCA
from scipy.optimize import linear_sum_assignment

import _plotstyle as ps

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)

FEATURE_KR = {
    "avg_speed": "평균속도", "speed_std": "속도변동", "harsh_accel_rate": "급가속",
    "harsh_brake_rate": "급제동", "max_lat_accel": "코너링", "headway_time": "차간거리",
    "harsh_corner_rate": "급선회", "overspeed_ratio": "과속비율", "jerk_mean": "저크",
}


def main():
    df = pd.read_csv(DATA / "drivers_features.csv")
    feats = list(FEATURE_KR.keys())
    X = df[feats].values

    # --- 표준화 (거리기반 군집의 전제) ---
    Xs = StandardScaler().fit_transform(X)

    # --- K 결정: Elbow(SSE) + Silhouette ---
    Ks = list(range(2, 9))
    sse, sil = [], []
    for k in Ks:
        km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(Xs)
        sse.append(km.inertia_)
        sil.append(silhouette_score(Xs, km.labels_))

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    ax[0].plot(Ks, sse, "o-", color=ps.PALETTE[1])
    ax[0].axvline(3, ls="--", color="gray")
    ax[0].set_title("Elbow Method (SSE)")
    ax[0].set_xlabel("군집 수 K"); ax[0].set_ylabel("SSE (군집 내 제곱합)")
    ax[1].plot(Ks, sil, "o-", color=ps.PALETTE[0])
    ax[1].axvline(3, ls="--", color="gray")
    ax[1].set_title("Silhouette Score")
    ax[1].set_xlabel("군집 수 K"); ax[1].set_ylabel("실루엣 계수")
    fig.suptitle("최적 군집 수 결정: Elbow는 K=3에서 뚜렷한 꺾임 → 도메인(3개 페르소나) 고려해 K=3 채택", y=1.03)
    fig.savefig(FIG / "fig1_k_selection.png")
    plt.close(fig)

    best_k = 3
    km = KMeans(n_clusters=best_k, n_init=10, random_state=42).fit(Xs)
    labels = km.labels_
    df["cluster"] = labels

    # --- PCA 2D 시각화 ---
    pca = PCA(n_components=2, random_state=42)
    XY = pca.fit_transform(Xs)
    fig, axp = plt.subplots(figsize=(6, 5))
    for c in range(best_k):
        m = labels == c
        axp.scatter(XY[m, 0], XY[m, 1], s=28, alpha=0.75,
                    color=ps.PALETTE[c], label=f"군집 {c}")
    cen = pca.transform(km.cluster_centers_)
    axp.scatter(cen[:, 0], cen[:, 1], marker="X", s=220, c="black",
                edgecolors="white", linewidths=1.5, label="중심(centroid)")
    axp.set_title(f"운전자 군집 결과 (PCA 2D)\n설명분산 {pca.explained_variance_ratio_.sum():.0%}")
    axp.set_xlabel("PC1"); axp.set_ylabel("PC2"); axp.legend()
    fig.savefig(FIG / "fig2_pca_clusters.png")
    plt.close(fig)

    # --- 군집 프로파일(표준화 평균) + 페르소나 명명 ---
    Xs_df = pd.DataFrame(Xs, columns=feats)
    Xs_df["cluster"] = labels
    prof = Xs_df.groupby("cluster")[feats].mean()  # z-score 평균

    # 공격성 점수(속도/급가속/급제동/과속/저크 높을수록, 차간거리 낮을수록 공격적)
    aggr = (prof["avg_speed"] + prof["harsh_accel_rate"] + prof["harsh_brake_rate"]
            + prof["overspeed_ratio"] + prof["jerk_mean"] - prof["headway_time"])
    order = aggr.sort_values(ascending=False).index.tolist()
    persona_name = {order[0]: "공격적 주행형", order[1]: "안정적 주행형", order[2]: "방어적 주행형"}
    df["persona"] = df["cluster"].map(persona_name)

    # 레이더 차트(페르소나별 특징 프로파일)
    raw_mean = df.groupby("persona")[feats].mean()
    norm = (raw_mean - df[feats].min()) / (df[feats].max() - df[feats].min())
    angles = np.linspace(0, 2 * np.pi, len(feats), endpoint=False).tolist()
    angles += angles[:1]
    fig = plt.figure(figsize=(6.5, 6))
    axr = plt.subplot(111, polar=True)
    pcolor = {"공격적 주행형": ps.PALETTE[0], "안정적 주행형": ps.PALETTE[1],
              "방어적 주행형": ps.PALETTE[2]}
    for name in ["공격적 주행형", "안정적 주행형", "방어적 주행형"]:
        vals = norm.loc[name, feats].tolist(); vals += vals[:1]
        axr.plot(angles, vals, color=pcolor[name], label=name, linewidth=2)
        axr.fill(angles, vals, color=pcolor[name], alpha=0.12)
    axr.set_xticks(angles[:-1])
    axr.set_xticklabels([FEATURE_KR[f] for f in feats])
    axr.set_yticklabels([])
    axr.set_title("발굴된 운전자 페르소나 프로파일", y=1.08)
    axr.legend(loc="upper right", bbox_to_anchor=(1.25, 1.1))
    fig.savefig(FIG / "fig3_persona_radar.png")
    plt.close(fig)

    # --- 외부 평가지표: 군집 vs 실제 스타일 ---
    truth = pd.read_csv(DATA / "drivers_truelabels.csv")
    merged = df.merge(truth, on="driver_id")
    style_map = {"공격적": "공격적 주행형", "안정적": "안정적 주행형", "방어적": "방어적 주행형"}
    y_true = merged["true_style"].map(style_map)
    y_pred = merged["persona"]
    ari = adjusted_rand_score(y_true, y_pred)
    acc = accuracy_score(y_true, y_pred)

    sil_final = silhouette_score(Xs, labels)
    results = {
        "n_drivers": int(len(df)),
        "n_features": len(feats),
        "best_k": best_k,
        "silhouette": round(float(sil_final), 3),
        "sse": round(float(km.inertia_), 2),
        "adjusted_rand_index": round(float(ari), 3),
        "external_accuracy": round(float(acc), 3),
        "persona_counts": df["persona"].value_counts().to_dict(),
        "persona_profile_raw": raw_mean.round(2).to_dict(orient="index"),
    }
    (DATA / "cluster_results.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    df.to_csv(DATA / "drivers_clustered.csv", index=False, encoding="utf-8-sig")

    print("=== 군집 결과 ===")
    print(f"K={best_k}, Silhouette={sil_final:.3f}, ARI={ari:.3f}, 외부정확도={acc:.3f}")
    print(df["persona"].value_counts())
    print("\n페르소나별 평균 특징:")
    print(raw_mean.round(2).T)


if __name__ == "__main__":
    main()
