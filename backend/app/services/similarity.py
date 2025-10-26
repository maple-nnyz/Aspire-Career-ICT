# app/services/similarity.py
from typing import Dict, List, Tuple, Optional
import numpy as np
from scipy import stats
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import StandardScaler
import pandas as pd

def compute_similarity_with_outlier_filter(
    user_traits: Dict[str, float],
    expert_df: pd.DataFrame,
    trait_cols: List[str],
    scaler: Optional[StandardScaler] = None,  # << ใหม่
) -> List[Tuple[str, float]]:
    """
    คืน [(career, mean_similarity_after_outlier_filter), ...] เรียงมาก→น้อย
    """
    # เตรียมเมทริกซ์ expert และเวกเตอร์ user
    X = expert_df[trait_cols].values.astype(float)
    rowX = np.array([[float(user_traits.get(t, 0.0)) for t in trait_cols]], dtype=float)

    # ถ้ามี scaler → ปรับสเกลทั้งคู่ให้สอดคล้องกัน
    if scaler is not None:
        X = scaler.transform(X)
        rowX = scaler.transform(rowX)

    results = []
    # คำนวณเป็นกลุ่มอาชีพ
    for career, sub in expert_df.groupby("career", sort=True):
        idx = sub.index.values
        Xc = X[idx]  # expert ของอาชีพนี้
        sims = cosine_similarity(rowX, Xc)[0]
        if sims.size == 0:
            continue

        # ตัด outlier ด้วย Z-score < 2
        z = np.abs(stats.zscore(sims))
        if np.isnan(z).any():
            fil = sims
        else:
            fil = sims[z < 2] if np.any(z < 2) else sims

        mean_sim = float(np.mean(fil)) if fil.size > 0 else float(np.mean(sims))
        results.append((career, mean_sim))

    results.sort(key=lambda x: x[1], reverse=True)
    return results

def top_k(results: List[Tuple[str, float]], k: int = 3) -> List[Tuple[str, float]]:
    return results[:k]
