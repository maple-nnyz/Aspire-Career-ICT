# app/services/answer_transform.py
from typing import Dict, Any, List
from .mapping_loader import load_mapping

def transform_answers(
    set_code: str,
    answers: Dict[str, Any],
    *,
    likert_min:int=1, likert_max:int=5,
    sjt_best_weight: float = 1.0,
    sjt_second_weight: float = 0.5,
    do_normalize: bool = True,
) -> Dict[str, float]:
    """
    รองรับ:
      - FC:  "FC01": "1".."4"
      - LI:  "LI01": "1".."5"   (ใช้ polarity จาก mapping)
      - SJT: "SJT01": "2"  หรือ {"best":"2", "second":"3"}
    """
    mp = load_mapping(set_code)

    traits: List[str] = mp["traits"]
    vec = {t: 0.0 for t in traits}
    contrib = {t: 0 for t in traits}

    # ----- FC -----
    for qid, choice_to_trait in mp.get("FC_MAP", {}).items():
        pick = answers.get(qid)
        if pick is None:
            continue
        trait = choice_to_trait.get(str(pick))
        if trait in vec:
            vec[trait] += 1.0
            contrib[trait] += 1

    # ----- Likert -----
    mid = (likert_min + likert_max) / 2.0  # 3.0 สำหรับ 1..5
    for qid, v in mp.get("LIKERT_MAP", {}).items():
        # v เช่น ["proto", 1] -> (trait, polarity)
        if not isinstance(v, (list, tuple)) or len(v) < 2:
            continue
        trait, polarity = v[0], float(v[1])
        raw = answers.get(qid)
        if raw is None:
            continue
        try:
            val = float(raw)
        except Exception:
            continue
        score = (val - mid) * polarity
        if trait in vec:
            vec[trait] += score
            contrib[trait] += 1

    # ----- SJT -----
    for qid, choice_to_trait in mp.get("SJT_MAP", {}).items():
        pick = answers.get(qid)
        if pick is None:
            continue

        if isinstance(pick, dict):
            best = pick.get("best")
            second = pick.get("second")
            if best is not None:
                tb = choice_to_trait.get(str(best))
                if tb in vec:
                    vec[tb] += sjt_best_weight
                    contrib[tb] += 1
            if second is not None and sjt_second_weight:
                ts = choice_to_trait.get(str(second))
                if ts in vec:
                    vec[ts] += sjt_second_weight
                    contrib[ts] += 1
        else:
            t = choice_to_trait.get(str(pick))
            if t in vec:
                vec[t] += sjt_best_weight
                contrib[t] += 1

    # ----- Normalize ต่อ trait (optional) -----
    if do_normalize:
        for t in traits:
            c = contrib[t]
            if c > 0:
                vec[t] /= c

    return vec
