from pathlib import Path

import yaml

PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]


def load_config(path: str = "config.yaml") -> dict:
    p = Path(path)
    candidates = [p] if p.is_absolute() else [PROJECT_ROOT / p, Path.cwd() / p]
    for c in candidates:
        if c.is_file():
            with open(c, "r", encoding="utf-8") as f:
                return yaml.safe_load(f) or {}
    raise FileNotFoundError(
        "Config file not found. Looked in: " + ", ".join(str(c) for c in candidates)
    )


def cfg_get(cfg: dict | None, section: str, key: str, default=None):
    return ((cfg or {}).get(section) or {}).get(key, default)


def resolve_path(cfg: dict, key: str) -> Path:
    paths = (cfg or {}).get("paths") or {}
    if key not in paths:
        raise KeyError(f"config.yaml is missing paths.{key}")
    p = Path(paths[key])
    return p if p.is_absolute() else PROJECT_ROOT / p


def require_file(path: Path, what: str, hint: str = "") -> Path:
    if not Path(path).is_file():
        msg = f"{what} not found: {path}"
        if hint:
            msg += f"\n{hint}"
        raise FileNotFoundError(msg)
    return Path(path)
