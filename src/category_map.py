import re

CANONICAL: set[str] = {
    "fever_pain", "cough_cold", "gastric_antacid", "allergy",
    "antibiotic", "antiseptic", "vitamin_supplement", "out_of_scope", "unknown",
}


_ALIASES: dict[str, str] = {
    "fever / pain": "fever_pain",
    "fever / pain relief": "fever_pain",
    "fever / pain relief / inflammation": "fever_pain",
    "fever / severe pain relief": "fever_pain",
    "cold / cough": "cough_cold",
    "cough|cold": "cough_cold",
    "cough / cold": "cough_cold",
    "gastric / nausea": "gastric_antacid",
    "gastric / antacid": "gastric_antacid",
    "gastric / acidity": "gastric_antacid",
    "allergy": "allergy",
    "allergies": "allergy",
    "antibiotic": "antibiotic",
    "antiseptic": "antiseptic",
    "vitamin / supplement": "vitamin_supplement",

    "fever": "fever_pain",
    "pain": "fever_pain",
    "cold": "cough_cold",
    "cough": "cough_cold",
    "gastric": "gastric_antacid",
    "nausea": "gastric_antacid",
    "anxiety": "out_of_scope",
    "other": "out_of_scope",
    "other (not supported yet)": "out_of_scope",
    "antibiotic (bacterial infection)": "antibiotic",
    "unsupported": "out_of_scope",
    "out_of_scope": "out_of_scope",
}


def _normalise(s: str) -> str:
    return re.sub(r"\s+", " ", str(s).strip().lower())


def canonical_category(label) -> str:
    if label is None:
        return "unknown"
    s = _normalise(label)
    if not s or s in ("nan", "none", "null"):
        return "unknown"
    if s in CANONICAL:
        return s
    if s in _ALIASES:
        return _ALIASES[s]

    primary = s.split("+")[0].strip()
    if primary in _ALIASES:
        return _ALIASES[primary]
    if primary in CANONICAL:
        return primary
    return "unknown"


def is_supported(label) -> bool:
    return canonical_category(label) not in {"out_of_scope", "unknown"}
