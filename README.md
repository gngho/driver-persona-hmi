# 데이터 기반 운전자 페르소나 분류 — K-means + KNN

머신러닝 기말 과제. 주행 행동 데이터로 운전자를 **페르소나로 군집화(K-means)** 하고, 신규 운전자를 **KNN으로 실시간 배정**하는 선행 분류 모델. 최종적으로는 페르소나별 적응형 HMI(Human-Machine Interface)를 제공하는 HCI 연구의 선행 단계다.

## 파이프라인

| 단계 | 스크립트 | 내용 |
|---|---|---|
| 1 | `experiment/01_make_data.py` | 합성 주행 데이터 생성 (360명 × 9특징) |
| 2 | `experiment/02_clustering.py` | 표준화 → K-means → 평가(Silhouette·SSE·ARI) → PCA·레이더 시각화 |
| 3 | `experiment/03_knn.py` | 페르소나 라벨로 KNN 학습/평가 (분류 리포트·ROC-AUC) |
| 4 | `experiment/04_realdata_adapter.py` | 실제 공개 데이터(Kaggle/UAH) → 동일 파이프라인 어댑터 |

## 실행

```bash
pip install -r requirements.txt
python experiment/01_make_data.py
python experiment/02_clustering.py
python experiment/03_knn.py
```

실행 결과로 `data/`(특징·결과 JSON)와 `figures/`(그림 1~5)가 생성된다.

## 주요 결과 (합성 데이터, proof-of-pipeline)

- **군집**: K=3, Silhouette 0.264, ARI 0.887, 외부 정확도 96.1%
- **분류**: KNN K=12(1-SE 규칙), Accuracy 0.981, Macro-F1 0.982, Macro ROC-AUC 0.999

> 합성 데이터는 문헌 기반 분포로 생성한 통제 데이터로, "파이프라인이 의도대로 작동하는지" 검증(proof-of-pipeline)하기 위한 것이다. 실데이터 적용은 어댑터(`04`)를 통한 진행 예정 단계다.

## 데이터 출처 (실데이터, 적용 예정)

- Kaggle *Driving Behavior* — Popescu, P.-S., & Cojocaru, I. (2022). https://doi.org/10.34740/KAGGLE/DSV/3748585
- *UAH-DriveSet* — Romera, E., Bergasa, L. M., & Arroyo, R. (2016). *IEEE ITSC*. https://doi.org/10.1109/ITSC.2016.7795584

## 환경

Python 3.11 · scikit-learn · NumPy · Pandas · SciPy · Matplotlib (`requirements.txt` 참고). 난수 시드 고정(`random_state=42`)으로 결과 재현 가능.
