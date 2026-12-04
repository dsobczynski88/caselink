import re
from pathlib import Path

from jinja2 import Template

PROMPTS_DIR = Path(__file__).resolve().parents[2] / "prompts"
_VERSION = re.compile(r"v\d+\.\d+\.\d+")


def prompt_path(name: str, version: str) -> Path:
    return PROMPTS_DIR / name / version / "template.jinja2"


def extract_prompt_version(path: Path) -> str:
    match = _VERSION.search(path.as_posix())
    if not match:
        raise ValueError(f"no semver in {path}")
    return match.group(0)


def render_prompt(path: Path, **vars) -> str:
    return Template(path.read_text(encoding="utf-8")).render(**vars)
