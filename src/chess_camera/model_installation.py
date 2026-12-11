"""Atomic selection of published gameplay model pairs."""

import re
from pathlib import Path
from tempfile import NamedTemporaryFile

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


def activate_gameplay_model(candidate: Path) -> None:
    directory = candidate.parent
    default = directory.parent.parent / candidate.name
    if (
        directory.parent.name != f"{default.stem}-test"
        or not _CANDIDATE_ID.fullmatch(directory.name)
        or not candidate.is_file()
        or not candidate.with_suffix(".json").is_file()
    ):
        raise ValueError("The published gameplay model pair is missing or invalid.")
    with NamedTemporaryFile(prefix=".activate-", dir=default.parent, delete=False) as staging:
        pointer = Path(staging.name)
    try:
        pointer.write_text(directory.name + "\n", encoding="ascii")
        pointer.replace(default.with_suffix(".active"))
    except OSError:
        pointer.unlink(missing_ok=True)
        raise
