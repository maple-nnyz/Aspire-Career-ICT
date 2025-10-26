# app/services/mapping_loader.py
import json, os
from pathlib import Path
from typing import Dict, Any

# ค่าเริ่มต้น: app/data/quiz_mapping
DEFAULT_DIR = (Path(__file__).resolve().parents[1] / "data" / "quiz_mapping").resolve()
MAPPING_DIR = Path(os.getenv("MAPPING_DIR", str(DEFAULT_DIR))).resolve()

_cache: Dict[str, Dict[str, Any]] = {}

def load_mapping(set_code: str) -> Dict[str, Any]:
    """
    set_code="quiz_chatgpt" -> โหลด <MAPPING_DIR>/quiz_chatgpt.json
    cache ไว้เพื่อไม่ต้องอ่านไฟล์ซ้ำ
    """
    if set_code in _cache:
        return _cache[set_code]

    fp = (MAPPING_DIR / f"{set_code}.json").resolve()
    if not fp.exists():
        raise FileNotFoundError(f"Mapping file not found: {fp}")

    with fp.open("r", encoding="utf-8") as f:
        data = json.load(f)

    _cache[set_code] = data
    return data
