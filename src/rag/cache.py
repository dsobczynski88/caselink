import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path


class CacheMiss(RuntimeError):
    """Raised in `test` mode when no cached entry exists."""


class AnswerCache:
    """Append-only JSON files: {root}/{entity}/{node}_{prompt_version}_{ts}.json; newest wins."""

    def __init__(self, root: Path, mode: str = "reuse"):
        self.root, self.mode = Path(root), mode

    @staticmethod
    def entity_id(question: str) -> str:
        return hashlib.sha256(question.strip().lower().encode()).hexdigest()[:16]

    def _prefix(self, node: str, version: str) -> str:
        return f"{node}_{version}_"

    def get(self, entity: str, node: str, version: str) -> dict | None:
        if self.mode == "off":
            return None
        folder = self.root / entity
        files = sorted(folder.glob(self._prefix(node, version) + "*.json")) if folder.exists() else []
        if files:
            return json.loads(files[-1].read_text(encoding="utf-8"))["result"]
        if self.mode == "test":
            raise CacheMiss(f"{entity}/{node}/{version}")
        return None

    def put(self, entity: str, node: str, version: str, result: dict, meta: dict | None = None) -> None:
        if self.mode == "test":
            return
        folder = self.root / entity
        folder.mkdir(parents=True, exist_ok=True)
        ts = datetime.now(timezone.utc).strftime("%Y_%m_%d_%H_%M_%S_%f")
        payload = {"result": result, "meta": {**(meta or {}), "prompt_version": version, "ts": ts}}
        (folder / f"{self._prefix(node, version)}{ts}.json").write_text(
            json.dumps(payload, indent=2), encoding="utf-8"
        )
