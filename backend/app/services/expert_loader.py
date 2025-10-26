# app/services/expert_loader.py
from pathlib import Path
from typing import List, Tuple, Optional
import os
import pandas as pd
from sklearn.preprocessing import StandardScaler

DEFAULT_DIR = Path(__file__).resolve().parents[1] / "data" / "experts"
EXPERT_DIR = Path(os.getenv("EXPERT_DIR", str(DEFAULT_DIR))).resolve()

SETCODE_TO_EXPERT = {
    "quiz_chatgpt": "expert_chatgpt.csv",
    "quiz_claude": "expert_claude.csv",
    # รองรับทั้ง deepseek/deeseek
    "quiz_deepseek": "expert_deepseek.csv",
    "quiz_deeseek": "expert_deepseek.csv",
    "quiz_gemini": "expert_gemini.csv",
    "quiz_grok": "expert_grok.csv",
}

def load_expert_dataframe(set_code: str) -> pd.DataFrame:
    fname = SETCODE_TO_EXPERT.get(set_code)
    if not fname:
        raise FileNotFoundError(f"No expert mapping for set_code='{set_code}'.")
    fp = (EXPERT_DIR / fname).resolve()
    if not fp.exists():
        raise FileNotFoundError(f"Expert file not found: {fp}")

    df = pd.read_csv(fp)
    # ลบคอลัมน์อินเด็กซ์ที่หลุดมา เช่น 'Unnamed: 0', 'unnamed:0'
    df = df.loc[:, ~df.columns.str.contains(r"^unnamed", case=False)]

    if "career" not in df.columns:
        raise ValueError("Expert CSV must contain 'career' column")

    if "respondent_id" in df.columns:
        df = df.drop(columns=["respondent_id"], errors="ignore")

    for c in df.columns:
        if c != "career":
            df[c] = pd.to_numeric(df[c], errors="coerce")

    trait_cols = get_trait_columns(df)
    df = df.dropna(subset=trait_cols, how="any").reset_index(drop=True)
    return df

def get_trait_columns(df: pd.DataFrame) -> List[str]:
    # เอาเฉพาะคอลัมน์ trait จริง ๆ
    return [
        c for c in df.columns
        if c != "career" and not c.lower().startswith("unnamed")
    ]

def make_scaler_for_traits(df: pd.DataFrame, trait_cols: List[str]) -> StandardScaler:
    """
    สร้าง StandardScaler (z-score) ต่อ trait โดย fit จาก expert
    หมายเหตุ: ถ้าไม่อยากมาตรฐานสเกล ให้ข้ามไปได้
    """
    scaler = StandardScaler()
    scaler.fit(df[trait_cols].values)
    return scaler
