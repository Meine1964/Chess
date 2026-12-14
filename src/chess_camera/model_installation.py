"""Resolve the existing default, including previously published gameplay models."""

import re
from pathlib import Path

_CANDIDATE_ID = re.compile(r"[0-9]+-[0-9a-f]{32}")


def gameplay_model_path(default: Path) -> Path:
    pointer = default.with_suffix(".active")
    try:
        candidate_id = pointer.read_text(encoding="ascii").strip()
    except FileNotFoundError:
        return default
    except (OSError, UnicodeError) as error:
        raise ValueError(f"Could not read the gameplay selection for {default.stem}: {error}") from error
    if not _CANDIDATE_ID.fullmatch(candidate_id):
        raise ValueError(f"Invalid gameplay selection for {default.stem}.")
    return default.parent / f"{default.stem}-test" / candidate_id / default.name
