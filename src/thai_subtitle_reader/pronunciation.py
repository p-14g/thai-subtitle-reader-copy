"""Editable local pronunciation rules used before speech synthesis."""

from __future__ import annotations

import json
from pathlib import Path
import re
import tempfile


SKIP_PRONUNCIATION = "-"


class PronunciationDictionary:
    def __init__(self, defaults_path: Path, overrides_path: Path) -> None:
        self.overrides_path = overrides_path
        try:
            data = json.loads(defaults_path.read_text(encoding="utf-8"))
            self._defaults = data if isinstance(data, dict) else {}
        except (OSError, json.JSONDecodeError):
            self._defaults = {}
        self._overrides: dict[str, str | None] = {}
        try:
            data = json.loads(overrides_path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                self._overrides = {str(k): (str(v) if v is not None else None) for k, v in data.items()}
        except (OSError, json.JSONDecodeError):
            pass

    def entries(self) -> dict[str, str]:
        merged = dict(self._defaults)
        for original, pronunciation in self._overrides.items():
            if pronunciation is None:
                merged.pop(original, None)
            else:
                merged[original] = pronunciation
        return merged

    def set_entry(self, original: str, pronunciation: str) -> None:
        original, pronunciation = original.strip(), pronunciation.strip()
        if not original or not pronunciation:
            raise ValueError("กรอกคำต้นฉบับและคำอ่านให้ครบ")
        self._overrides[original] = pronunciation
        self._save()

    def delete_entry(self, original: str) -> None:
        if original in self._defaults:
            self._overrides[original] = None
        else:
            self._overrides.pop(original, None)
        self._save()

    def apply(self, text: str) -> str:
        skipped = False
        for original, pronunciation in sorted(self.entries().items(), key=lambda pair: len(pair[0]), reverse=True):
            pattern = re.compile(r"(?<![A-Za-z0-9])" + re.escape(original) + r"(?![A-Za-z0-9])", re.IGNORECASE)
            if pronunciation == SKIP_PRONUNCIATION:
                text, count = pattern.subn(" ", text)
                skipped = skipped or count > 0
            else:
                text = pattern.sub(lambda _match, value=pronunciation: value, text)
        return " ".join(text.split()) if skipped else text

    def _save(self) -> None:
        self.overrides_path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n", dir=self.overrides_path.parent, prefix="pronunciations-", suffix=".tmp", delete=False) as stream:
            temp_path = Path(stream.name)
            json.dump(self._overrides, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
        temp_path.replace(self.overrides_path)
