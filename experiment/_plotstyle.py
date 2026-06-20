# -*- coding: utf-8 -*-
"""matplotlib 한글 폰트/공통 스타일 설정 (Windows: Malgun Gothic)."""
import matplotlib
import matplotlib.pyplot as plt

for cand in ["Malgun Gothic", "AppleGothic", "NanumGothic", "DejaVu Sans"]:
    try:
        matplotlib.font_manager.findfont(cand, fallback_to_default=False)
        plt.rcParams["font.family"] = cand
        break
    except Exception:
        continue
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 120
plt.rcParams["savefig.dpi"] = 150
plt.rcParams["savefig.bbox"] = "tight"

PALETTE = ["#E4572E", "#2E86AB", "#3CAE5C", "#A23B72", "#F2A104"]
