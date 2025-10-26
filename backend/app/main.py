# app/main.py
from fastapi import FastAPI, Depends, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Any, Dict, Optional, List
from datetime import datetime
from dotenv import load_dotenv
import os
import logging

from sqlalchemy import create_engine, Integer, String, DateTime
from sqlalchemy.orm import sessionmaker, DeclarativeBase, Mapped, mapped_column
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.exc import SQLAlchemyError

from app.services.answer_transform import transform_answers
# >>> added
from app.services.expert_loader import load_expert_dataframe, get_trait_columns
from app.services.similarity import compute_similarity_with_outlier_filter, top_k
from app.services.expert_loader import (
    load_expert_dataframe, get_trait_columns, make_scaler_for_traits
)
from app.services.similarity import compute_similarity_with_outlier_filter, top_k

# -------- setup --------
load_dotenv()
logger = logging.getLogger("quiz-api")
logging.basicConfig(level=logging.INFO)

DATABASE_URL = os.getenv("DATABASE_URL")
if not DATABASE_URL:
    raise RuntimeError("Missing DATABASE_URL env")

engine = create_engine(DATABASE_URL, future=True)
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)

class Base(DeclarativeBase):
    pass

# -------- models --------
class Attempt(Base):
    __tablename__ = "attempts"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    user_id: Mapped[Optional[str]] = mapped_column(String(128), index=True, nullable=True)
    set_code: Mapped[str] = mapped_column(String(128), index=True, nullable=False)
    answers: Mapped[dict] = mapped_column(JSONB, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow, index=True)

class AttemptTrait(Base):
    __tablename__ = "attempt_traits"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    attempt_id: Mapped[int] = mapped_column(Integer, index=True, nullable=False)
    user_id: Mapped[Optional[str]] = mapped_column(String(128), index=True, nullable=True)
    set_code: Mapped[str] = mapped_column(String(128), index=True, nullable=False)
    traits: Mapped[dict] = mapped_column(JSONB, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow, index=True)

# >>> added: เก็บผลการจัดอันดับ (top3 + ลิสต์เต็ม)
class AttemptResult(Base):
    __tablename__ = "attempt_results"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    attempt_id: Mapped[int] = mapped_column(Integer, index=True, nullable=False)
    user_id: Mapped[Optional[str]] = mapped_column(String(128), index=True, nullable=True)
    set_code: Mapped[str] = mapped_column(String(128), index=True, nullable=False)
    ranking: Mapped[dict] = mapped_column(JSONB, nullable=False)  # {"all":[{"career":..., "similarity":...}, ...], "top3":[...]}
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow, index=True)

Base.metadata.create_all(bind=engine)

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

# -------- app --------
app = FastAPI(title="ICT Career Quiz API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:3000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ===== Helpers for radar vectors (0..1) =====
import numpy as np
import pandas as pd

def minmax_stats(df: pd.DataFrame, cols):
    mins = df[cols].min(axis=0).astype(float).values
    maxs = df[cols].max(axis=0).astype(float).values
    # กัน max=min → หาร 0
    ranges = np.where((maxs - mins) == 0, 1.0, (maxs - mins))
    return mins, maxs, ranges

def normalize01_row(row_vals, mins, ranges):
    v = (np.asarray(row_vals, dtype=float) - mins) / ranges
    # ตัดขอบ 0..1
    return np.clip(v, 0.0, 1.0).tolist()

def career_centroids_01(expert_df: pd.DataFrame, trait_cols):
    """ คืน dict: career -> เวกเตอร์ค่าเฉลี่ย (0..1) สำหรับแสดง radar """
    mins, maxs, ranges = minmax_stats(expert_df, trait_cols)
    out = {}
    for career, sub in expert_df.groupby("career", sort=True):
        mean_vec = sub[trait_cols].mean(axis=0).values
        out[career] = normalize01_row(mean_vec, mins, ranges)
    return out, (mins, maxs, ranges)

# -------- schemas --------
class PredictIn(BaseModel):
    answers: Dict[str, Any] = Field(..., description="คำตอบทั้งหมดจากหน้าแบบทดสอบ")
    user_id: Optional[str] = Field(None, description="ผู้ทำ (optional) สามารถว่างได้")
    set_code: str = Field(..., description="เช่น quiz_chatgpt")

class CareerScore(BaseModel):
    career: str
    similarity: float

class PredictOut(BaseModel):
    attempt_id: int
    message: str
    traits: Dict[str, float]              # dict เดิม
    traits_keys: List[str]                # ลำดับชื่อ traits สำหรับ front
    user_vector: List[float]              # เวกเตอร์ผู้ใช้ (0..1) ตามลำดับ traits_keys
    top3: List[CareerScore]               # คงไว้เผื่อใช้งานที่อื่น
    top: List[Dict[str, Any]]             # [{ role, score, vector(0..1) }]

class AttemptRow(BaseModel):
    id: int
    user_id: Optional[str]
    set_code: str
    created_at: datetime

class AttemptDetail(AttemptRow):
    answers: Dict[str, Any]

class TraitRow(BaseModel):
    id: int
    attempt_id: int
    user_id: Optional[str]
    set_code: str
    traits: Dict[str, float]
    created_at: datetime

# -------- endpoints --------
@app.get("/__health")
def health():
    return {"ok": True}

@app.post("/api/predict", response_model=PredictOut)
def predict(payload: PredictIn, db=Depends(get_db)):
    # 1) บันทึก answers
    attempt = Attempt(
        user_id=(payload.user_id or None),
        set_code=payload.set_code,
        answers=payload.answers,
    )
    try:
        db.add(attempt)
        db.commit()
        db.refresh(attempt)
    except SQLAlchemyError as e:
        db.rollback()
        logger.exception("DB error: insert attempts")
        raise HTTPException(status_code=500, detail=f"db insert attempts error: {e}")

    # 2) แปลง answers → traits
    try:
        traits = transform_answers(payload.set_code, payload.answers)
    except FileNotFoundError as e:
        # ลบ attempt ที่เพิ่ง insert เพื่อไม่ให้ค้าง
        try:
            db.delete(attempt)
            db.commit()
        except Exception:
            db.rollback()
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        try:
            db.delete(attempt)
            db.commit()
        except Exception:
            db.rollback()
        logger.exception("Transform error")
        raise HTTPException(status_code=500, detail=f"transform error: {e}")

        # 3) คำนวณ similarity + เตรียมเวกเตอร์สำหรับ Radar (0..1)
    try:
        expert_df = load_expert_dataframe(payload.set_code)
        trait_cols = get_trait_columns(expert_df)

        use_scaler = os.getenv("EXPERT_STANDARDIZE", "1") != "0"
        scaler = make_scaler_for_traits(expert_df, trait_cols) if use_scaler else None

        # similarity (ใช้สเกลมาตรฐานเพื่อความแฟร์)
        ranking_list = compute_similarity_with_outlier_filter(
            traits, expert_df, trait_cols, scaler=scaler
        )
        top_list = top_k(ranking_list, k=3)

        # ---- สร้างเวกเตอร์สำหรับ Radar (0..1) ----
        # ใช้ min-max จาก expert (ก่อนสเกลมาตรฐาน) เพื่อให้ plot เทียบได้
        centroids01, (mins, maxs, ranges) = career_centroids_01(expert_df, trait_cols)

        # user_vector → แปลงตาม min-max เดียวกัน
        user_vec_ordered = [float(traits.get(t, 0.0)) for t in trait_cols]
        user_vector01 = normalize01_row(user_vec_ordered, mins, ranges)

        # top payload สำหรับหน้า Results/TraitRadar
        top_payload = [
            {
                "role": c,
                "score": float(s),
                "vector": centroids01.get(c, [0.0]*len(trait_cols)),
            }
            for c, s in top_list
        ]

        ranking_payload = {
            "all": [{"career": c, "similarity": float(s)} for c, s in ranking_list],
            "top3": [{"career": c, "similarity": float(s)} for c, s in top_list],
        }

    except FileNotFoundError as e:
        logger.exception("Expert file error")
        ranking_payload = {"all": [], "top3": []}
        top_payload = []
        trait_cols = list(traits.keys())
        user_vector01 = [float(traits[k]) for k in trait_cols]
    except Exception as e:
        logger.exception("Similarity compute error")
        ranking_payload = {"all": [], "top3": []}
        top_payload = []
        trait_cols = list(traits.keys())
        user_vector01 = [float(traits[k]) for k in trait_cols]

    # 4) บันทึก traits
    trow = AttemptTrait(
        attempt_id=attempt.id,
        user_id=(payload.user_id or None),
        set_code=payload.set_code,
        traits=traits,
    )
    try:
        db.add(trow)
        db.commit()
    except SQLAlchemyError as e:
        db.rollback()
        logger.exception("DB error: insert attempt_traits")
        raise HTTPException(status_code=500, detail=f"db insert traits error: {e}")

    # 5) บันทึกผล ranking
    rrow = AttemptResult(
        attempt_id=attempt.id,
        user_id=(payload.user_id or None),
        set_code=payload.set_code,
        ranking=ranking_payload,
    )
    try:
        db.add(rrow)
        db.commit()
    except SQLAlchemyError as e:
        db.rollback()
        logger.exception("DB error: insert attempt_results")
        raise HTTPException(status_code=500, detail=f"db insert results error: {e}")

    return PredictOut(
        attempt_id=attempt.id,
        message="บันทึกคำตอบ คำนวณ traits และจัดอันดับอาชีพแล้ว",
        traits=traits,                     # dict เดิม
        traits_keys=trait_cols,            # ลำดับคอลัมน์สำหรับ front
        user_vector=user_vector01,         # ผู้ใช้ 0..1
        top3=[CareerScore(**x) for x in ranking_payload["top3"]],
        top=top_payload,                   # [{ role, score, vector(0..1) }]
    )


@app.get("/api/attempts", response_model=List[AttemptRow])
def list_attempts(skip: int = 0, limit: int = 50, db=Depends(get_db)):
    rows = (
        db.query(Attempt)
        .order_by(Attempt.created_at.desc())
        .offset(skip).limit(limit).all()
    )
    return [AttemptRow(id=r.id, user_id=r.user_id, set_code=r.set_code, created_at=r.created_at) for r in rows]

@app.get("/api/attempts/{attempt_id}", response_model=AttemptDetail)
def get_attempt(attempt_id: int, db=Depends(get_db)):
    r = db.query(Attempt).filter(Attempt.id == attempt_id).first()
    if not r:
        raise HTTPException(status_code=404, detail="attempt not found")
    return AttemptDetail(id=r.id, user_id=r.user_id, set_code=r.set_code, created_at=r.created_at, answers=r.answers or {})

@app.get("/api/users/{user_id}/traits", response_model=List[TraitRow])
def list_traits_by_user(user_id: str, db=Depends(get_db)):
    rows = (
        db.query(AttemptTrait)
        .filter(AttemptTrait.user_id == user_id)
        .order_by(AttemptTrait.created_at.desc())
        .all()
    )
    return [
        TraitRow(
            id=t.id, attempt_id=t.attempt_id, user_id=t.user_id,
            set_code=t.set_code, traits=t.traits, created_at=t.created_at
        )
        for t in rows
    ]
