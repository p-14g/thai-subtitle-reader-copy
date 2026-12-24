"""Voice_actor reference profiles and character voice assignments."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from random import choice
from tempfile import NamedTemporaryFile
from threading import RLock
from typing import Any
from uuid import uuid4


UNNAMED_SPEAKERS = {"", "npc", "unknown", "unnamed", "speaker", "unnamed npc", "generic npc"}
ROSTER_GENDERS = {"male": "ชาย", "female": "หญิง"}
VOICE_GENDERS = tuple(ROSTER_GENDERS.values())
EMPTY_LIBRARY_ERROR = "ยังไม่มีเสียงในคลัง Voice_actor กรุณากด เพิ่มไฟล์เสียง ก่อนเริ่มอ่าน"


@dataclass(frozen=True, slots=True)
class VoiceProfile:
    profile_id: str
    name: str
    gender: str
    reference_audio: str
    reference_text: str


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pending: Path | None = None
    try:
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="\n", dir=path.parent,
            prefix=f".{path.stem}-", suffix=".tmp", delete=False,
        ) as stream:
            pending = Path(stream.name)
            json.dump(data, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
        pending.replace(path)
    finally:
        if pending is not None:
            pending.unlink(missing_ok=True)


class VoiceProfileStore:
    """Use the new actor library and save only explicit speaker choices."""

    def __init__(self, project_root: Path) -> None:
        work = project_root / "work"
        self.catalog_path = work / "voice_refs" / "Voice_actor" / "voices.json"
        self.settings_path = work / "settings" / "voice_actor_assignments.json"
        self._lock = RLock()
        self._profiles: dict[str, VoiceProfile] = {}
        self._assignments: dict[str, str] = {}
        self._automatic: dict[str, str] = {}
        self._characters: list[dict[str, Any]] = []

        for item in self._catalog_records():
            if not isinstance(item, dict):
                continue
            profile_id = str(item.get("id", ""))
            gender = item.get("gender")
            transcript = str(item.get("prompt_text") or "").strip()
            audio = (self.catalog_path.parent / str(item.get("audio", ""))).resolve()
            if (
                profile_id and gender in VOICE_GENDERS and transcript
                and audio.is_relative_to(self.catalog_path.parent.resolve()) and audio.is_file()
            ):
                self._profiles[profile_id] = VoiceProfile(
                    profile_id, str(item.get("name") or profile_id), gender, str(audio), transcript
                )

        characters_path = project_root / "data" / "characters.json"
        try:
            data = json.loads(characters_path.read_text(encoding="utf-8"))
            self._characters = [item for item in data if isinstance(item, dict) and item.get("name")]
        except (OSError, json.JSONDecodeError, TypeError):
            pass
        self._load_user_roster(characters_path.with_name("user_characters.csv"))
        for name in self._read_assignments(self.settings_path.with_name("voice_profiles.json")):
            key = self._speaker_key(name)
            if key not in UNNAMED_SPEAKERS and not self._find_character(key):
                self._characters.append({"name": name, "gender": "custom", "aliases": []})
        for name, profile_id in self._read_assignments(self.settings_path).items():
            key = self._canonical_key(name)
            if key not in UNNAMED_SPEAKERS and isinstance(profile_id, str) and profile_id in self._profiles:
                self._assignments[key] = profile_id

    @staticmethod
    def _read_assignments(path: Path) -> dict[str, str]:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}
        assignments = data.get("assignments") if isinstance(data, dict) else None
        return assignments if isinstance(assignments, dict) else {}

    def _catalog_records(self) -> list:
        try:
            records = json.loads(self.catalog_path.read_text(encoding="utf-8-sig"))
        except FileNotFoundError:
            return []
        if not isinstance(records, list):
            raise ValueError("รายการเสียง Voice_actor ต้องเป็น JSON array")
        return records

    def profiles(self) -> list[VoiceProfile]:
        with self._lock:
            return list(self._profiles.values())

    def get(self, profile_id: str) -> VoiceProfile | None:
        with self._lock:
            return self._profiles.get(profile_id)

    def import_voice(self, source: Path, name: str, reference_text: str, gender: str) -> VoiceProfile:
        import numpy as np
        import soundfile as sf

        name = " ".join(name.split())
        reference_text = " ".join(reference_text.split())
        if not name or not any(char.isalnum() for char in reference_text):
            raise ValueError("กรอกชื่อเสียงและข้อความที่พูดในคลิปก่อน")
        if gender not in VOICE_GENDERS:
            raise ValueError("เลือกกลุ่มเสียงชายหรือหญิง")

        with sf.SoundFile(source) as recording:
            sample_rate = recording.samplerate
            if not 1 <= len(recording) / sample_rate <= 12:
                raise ValueError("กรุณาเลือกคลิปผู้พูดคนเดียวยาว 1–12 วินาที")
            pcm = recording.read(dtype="float32", always_2d=True).mean(axis=1)
        if not np.isfinite(pcm).all() or np.max(np.abs(pcm), initial=0.0) < 0.001:
            raise ValueError("ไฟล์ไม่มีสัญญาณเสียงที่ใช้เป็นตัวอย่างได้")

        with self._lock:
            records = self._catalog_records()
            profile_id = f"import_{uuid4().hex}"
            folder = self.catalog_path.parent / gender
            folder.mkdir(parents=True, exist_ok=True)
            audio = folder / f"{profile_id}.wav"
            records.append({
                "id": profile_id, "name": name, "gender": gender,
                "audio": audio.relative_to(self.catalog_path.parent).as_posix(),
                "prompt_text": reference_text,
            })
            try:
                sf.write(audio, pcm, sample_rate, subtype="PCM_16")
                _write_json(self.catalog_path, records)
            except (OSError, RuntimeError, ValueError):
                audio.unlink(missing_ok=True)
                raise
            profile = VoiceProfile(profile_id, name, gender, str(audio), reference_text)
            self._profiles[profile_id] = profile
            return profile

    def default_voice(self) -> VoiceProfile:
        with self._lock:
            if not self._profiles:
                raise ValueError(EMPTY_LIBRARY_ERROR)
            return next(iter(self._profiles.values()))

    def for_speaker(self, speaker: str | None) -> VoiceProfile:
        with self._lock:
            if not self._profiles:
                raise ValueError(EMPTY_LIBRARY_ERROR)
            key = self._canonical_key(speaker)
            if key in UNNAMED_SPEAKERS:
                return choice(list(self._profiles.values()))
            assigned = self._assignments.get(key) or self._automatic.get(key)
            if assigned:
                return self._profiles[assigned]

            character = self._find_character(key)
            gender = ROSTER_GENDERS.get(str(character.get("gender", "")).casefold()) if character else None
            preferred = [profile for profile in self._profiles.values() if profile.gender == gender]
            pool = preferred or list(self._profiles.values())
            used = set(self._assignments.values()) | set(self._automatic.values())
            selected = choice([profile for profile in pool if profile.profile_id not in used] or pool)
            self._automatic[key] = selected.profile_id
            return selected

    def assigned_profile_id(self, speaker: str) -> str:
        with self._lock:
            return self._assignments.get(self._canonical_key(speaker), "")

    def characters(self) -> list[dict[str, Any]]:
        with self._lock:
            return [
                {**item, "voice_id": self.assigned_profile_id(item["name"])}
                for item in self._characters
            ]

    def canonical_name(self, speaker: str) -> str:
        character = self._find_character(self._speaker_key(speaker))
        if character:
            return str(character["name"])
        key = self._speaker_key(speaker)
        with self._lock:
            return key if key in self._assignments else " ".join(speaker.split())

    def assignments(self) -> dict[str, str]:
        with self._lock:
            return dict(self._assignments)

    def assign(self, speaker: str, profile_id: str) -> None:
        key = self._canonical_key(speaker)
        if key in UNNAMED_SPEAKERS:
            raise ValueError("กรอกชื่อตัวละครหรือผู้พูดก่อน")
        with self._lock:
            if profile_id not in self._profiles:
                raise ValueError("เลือกเสียงจากคลังเสียงก่อน")
            assignments = {**self._assignments, key: profile_id}
            _write_json(self.settings_path, {"assignments": assignments})
            self._assignments = assignments
            self._automatic.pop(key, None)

    def _canonical_key(self, speaker: str | None) -> str:
        key = self._speaker_key(speaker)
        character = self._find_character(key)
        return self._speaker_key(character["name"]) if character else key

    def _find_character(self, key: str) -> dict[str, Any] | None:
        if not key:
            return None
        for character in self._characters:
            aliases = [character.get("name", ""), *character.get("aliases", [])]
            if key in {self._speaker_key(str(alias)) for alias in aliases}:
                return character
        return None

    def _load_user_roster(self, roster_path: Path) -> None:
        try:
            lines = roster_path.read_text(encoding="utf-8").splitlines()
        except OSError:
            return
        for line in lines:
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            fields = [part.strip() for part in line.split("|")]
            if len(fields) < 2 or not fields[0]:
                continue
            name, gender = fields[:2]
            aliases = [part.strip() for part in fields[2].split(",") if part.strip()] if len(fields) > 2 else []
            existing = self._find_character(self._speaker_key(name))
            if existing is None:
                existing = next(
                    (item for alias in aliases if (item := self._find_character(self._speaker_key(alias)))), None
                )
            if existing is not None:
                aliases = [*existing.get("aliases", []), existing["name"], *aliases]
                self._characters.remove(existing)
            self._characters.append({
                "name": name,
                "gender": gender,
                "aliases": list(dict.fromkeys(alias for alias in aliases if self._speaker_key(alias) != self._speaker_key(name))),
                "source": "User-provided character list",
            })

    @staticmethod
    def _speaker_key(speaker: str | None) -> str:
        key = " ".join((speaker or "").split()).casefold()
        if key in {"kolt and associates", "kolt & associates", "kolt & sociat", "kolt and sociat"}:
            return "kolt associates"
        return key
