"""Built-in JaiTTS reference voices and character-to-voice assignments."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import random
import tempfile
from threading import RLock
from typing import Any
from uuid import uuid4


REFERENCE_EXCLUSIONS = Path(__file__).resolve().parents[2] / "data" / "jai_excluded_references.txt"
UNNAMED_SPEAKERS = {"", "npc", "unknown", "unnamed", "speaker", "unnamed npc", "generic npc"}
ROSTER_GENDERS = {"male": "คาดว่าเสียงชาย", "female": "คาดว่าเสียงหญิง"}
VOICE_GENDERS = (*ROSTER_GENDERS.values(), "ยังไม่แน่ใจ")


@dataclass(frozen=True, slots=True)
class VoiceProfile:
    profile_id: str
    name: str
    gender: str
    style: str
    reference_audio: str
    reference_text: str
    built_in: bool = True


class VoiceProfileStore:
    """Load bundled reference samples and persist only speaker assignments."""

    def __init__(
        self,
        settings_path: Path,
        demo_audio: Path,
        demo_text: str,
        catalog_path: Path | None = None,
        characters_path: Path | None = None,
    ) -> None:
        self.settings_path = settings_path
        self._lock = RLock()
        self._profiles: dict[str, VoiceProfile] = {}
        self._assignments: dict[str, str] = {}
        self._characters: list[dict[str, Any]] = []
        voice_refs_dir = (
            catalog_path.parent.parent if catalog_path is not None
            else settings_path.parent.parent / "voice_refs"
        )
        self._custom_catalog = voice_refs_dir / "custom" / "voices.json"
        if characters_path is not None:
            try:
                data = json.loads(characters_path.read_text(encoding="utf-8"))
                self._characters = [item for item in data if isinstance(item, dict)]
            except (OSError, json.JSONDecodeError, TypeError):
                pass
        if catalog_path is not None:
            self._load_catalog(catalog_path)
        self._load_catalog(voice_refs_dir / "starter" / "voices.json")
        self._load_catalog(self._custom_catalog, built_in=False)
        if characters_path is not None:
            self._load_user_roster(characters_path.with_name("user_characters.csv"))
        if not self._profiles:
            self._profiles["demo"] = VoiceProfile(
                profile_id="demo",
                name="เสียงตัวอย่าง",
                gender="ไม่ระบุ",
                style="เสียงอ้างอิงเริ่มต้น",
                reference_audio=str(demo_audio),
                reference_text=demo_text,
            )
        self._fallback_id = next(iter(self._profiles))
        self._assign_character_voice_defaults()
        self._defaults = {
            self._speaker_key(character["name"]): str(character.get("voice_id", ""))
            for character in self._characters if character.get("name")
        }
        self.load()

    def profiles(self) -> list[VoiceProfile]:
        with self._lock:
            return list(self._profiles.values())

    def import_voice(self, source: Path, name: str, reference_text: str, gender: str) -> VoiceProfile:
        """Add a local recording and its transcript to the custom voice catalog."""
        import numpy as np
        import soundfile as sf

        name = " ".join(name.split())
        reference_text = " ".join(reference_text.split())
        if not name or not any(char.isalnum() for char in reference_text):
            raise ValueError("กรอกชื่อเสียงและข้อความที่พูดในคลิปก่อน")
        if gender not in VOICE_GENDERS:
            raise ValueError("เลือกกลุ่มเสียงจากรายการ")

        with sf.SoundFile(source) as recording:
            sample_rate = recording.samplerate
            duration = len(recording) / sample_rate
            if not 1 <= duration <= 12:
                raise ValueError("ไฟล์เสียงต้องยาว 1–12 วินาที กรุณาตัดช่วงพูดแล้วลองอีกครั้ง")
            pcm = recording.read(dtype="float32", always_2d=True).mean(axis=1)
        if not np.isfinite(pcm).all() or np.max(np.abs(pcm), initial=0.0) < 0.001:
            raise ValueError("ไฟล์นี้ไม่มีสัญญาณเสียงที่ใช้เป็นตัวอย่างได้")

        with self._lock:
            catalog = self._custom_catalog
            try:
                records = json.loads(catalog.read_text(encoding="utf-8"))
            except FileNotFoundError:
                records = []
            if not isinstance(records, list):
                raise ValueError("อ่านรายการเสียงนักพากย์ไม่ได้ กรุณาตรวจไฟล์ voices.json")

            profile_id = f"custom_{uuid4().hex[:12]}"
            audio = catalog.parent / f"{profile_id}.wav"
            profile = VoiceProfile(
                profile_id, name, gender, "ไฟล์นำเข้า", str(audio.resolve()), reference_text,
                built_in=False,
            )
            records.append({
                "id": profile_id,
                "name": name,
                "gender": gender,
                "style_tags": [profile.style],
                "audio": audio.name,
                "prompt_text": reference_text,
            })
            catalog.parent.mkdir(parents=True, exist_ok=True)
            pending_catalog = catalog.with_name(f"{profile_id}.tmp")
            try:
                sf.write(audio, pcm, sample_rate, subtype="PCM_16")
                pending_catalog.write_text(
                    json.dumps(records, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
                )
                pending_catalog.replace(catalog)
            except (OSError, RuntimeError):
                pending_catalog.unlink(missing_ok=True)
                audio.unlink(missing_ok=True)
                raise
            self._profiles[profile_id] = profile
            return profile

    def get(self, profile_id: str) -> VoiceProfile | None:
        return self._profiles.get(profile_id)

    def for_speaker(self, speaker: str | None) -> VoiceProfile:
        with self._lock:
            key = self._canonical_key(speaker)
            if key in UNNAMED_SPEAKERS:
                unused = self._unused_candidates(set(self._effective_assignments().values()))
                return self._profiles[random.choice(unused or list(self._profiles))]
            assigned = self.assigned_profile_id(key)
            if assigned:
                return self._profiles[assigned]
            character = self._find_character(key)
            gender = str(character.get("gender", "")) if character else ""
            allowed = self._unused_candidates(
                set(self._effective_assignments().values()),
                gender=gender,
            )
            if not allowed:
                return self._profiles[self.choose_voice_for_gender(gender, 0)]
            assigned = random.choice(allowed)
            if character:
                self._defaults[key] = assigned
            else:
                self._assignments[key] = assigned
            self.save()
            return self._profiles[assigned]

    def assigned_profile_id(self, speaker: str) -> str:
        with self._lock:
            key = self._canonical_key(speaker)
            return self._assignments.get(key) or self._defaults.get(key, "")

    def characters(self) -> list[dict[str, Any]]:
        with self._lock:
            return [
                {**item, "voice_id": self.assigned_profile_id(item["name"])}
                for item in self._characters
            ]

    def canonical_name(self, speaker: str) -> str:
        key = self._speaker_key(speaker)
        character = self._find_character(key)
        if character:
            return str(character.get("name"))
        with self._lock:
            return key if key in self._assignments else " ".join(speaker.split())

    def assignments(self) -> dict[str, str]:
        with self._lock:
            return dict(self._assignments)

    def assign(self, speaker: str, profile_id: str) -> None:
        key = self._canonical_key(speaker)
        if not key:
            raise ValueError("กรอกชื่อตัวละครหรือผู้พูดก่อน")
        if self.get(profile_id) is None:
            raise ValueError("เลือกเสียงจากคลังเสียงก่อน")
        with self._lock:
            self._assignments[key] = profile_id
            self.save()

    def remove_assignment(self, speaker: str) -> None:
        with self._lock:
            key = self._canonical_key(speaker)
            removed = self._assignments.pop(key, None)
            if removed is not None:
                if key in self._defaults:
                    occupied = {
                        voice for name, voice in self._effective_assignments().items() if name != key
                    }
                    default = self._defaults[key]
                    if default in occupied or self.get(default) is None:
                        candidates = self._unused_candidates(occupied, self.get(removed))
                        self._defaults[key] = candidates[0] if candidates else ""
                self.save()

    def load(self) -> None:
        data: Any = {}
        try:
            data = json.loads(self.settings_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            pass
        if not isinstance(data, dict):
            return
        assignments = data.get("assignments", {})
        if isinstance(assignments, dict):
            normalized: dict[str, str] = {}
            for speaker, profile_id in assignments.items():
                profile_id = str(profile_id)
                if self.get(profile_id) is None:
                    continue
                key = self._canonical_key(str(speaker))
                if key:
                    normalized[key] = profile_id
            self._assignments = normalized
        saved_defaults = data.get("character_defaults", {})
        if isinstance(saved_defaults, dict):
            for name, profile_id in saved_defaults.items():
                key = self._canonical_key(str(name))
                if key in self._defaults and self.get(str(profile_id)) is not None:
                    self._defaults[key] = str(profile_id)
        self._repair_duplicates()
        if (
            self._fallback_id != "demo"
            and (self._assignments != assignments or self._defaults != saved_defaults)
        ):
            self.save()

    def save(self) -> None:
        self.settings_path.parent.mkdir(parents=True, exist_ok=True)
        data = {"assignments": self._assignments, "character_defaults": self._defaults}
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=self.settings_path.parent,
            prefix="voice-assignments-",
            suffix=".tmp",
            delete=False,
        ) as stream:
            temp_path = Path(stream.name)
            json.dump(data, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
        temp_path.replace(self.settings_path)

    def _canonical_key(self, speaker: str | None) -> str:
        key = self._speaker_key(speaker)
        character = self._find_character(key)
        return self._speaker_key(character["name"]) if character else key

    def _effective_assignments(self) -> dict[str, str]:
        return {
            **self._assignments,
            **{key: voice for key, voice in self._defaults.items() if key not in self._assignments},
        }

    def _unused_candidates(
        self, occupied: set[str], previous: VoiceProfile | None = None, gender: str = ""
    ) -> list[str]:
        available = [profile for profile in self._profiles.values() if profile.profile_id not in occupied]
        wanted_gender = previous.gender if previous else ROSTER_GENDERS.get(gender.casefold())
        same_gender = [profile for profile in available if profile.gender == wanted_gender]
        pool = same_gender or available
        if previous:
            same_style = [profile for profile in pool if profile.style == previous.style]
            pool = same_style or pool
        return [profile.profile_id for profile in pool]

    def _repair_duplicates(self) -> None:
        # Explicit assignments may share voices with any character. Only
        # repair collisions between automatic defaults.
        preferred = self._effective_assignments()
        reserved = {voice for voice in preferred.values() if self.get(voice) is not None}
        owners: set[str] = set()
        for name, voice in preferred.items():
            if name in self._assignments:
                continue
            previous = self.get(voice)
            if previous is not None and voice not in owners:
                owners.add(voice)
                continue
            character = self._find_character(name)
            candidates = self._unused_candidates(
                reserved, previous, str(character.get("gender", "")) if character else ""
            )
            replacement = candidates[0] if candidates else ""
            if replacement:
                reserved.add(replacement)
                owners.add(replacement)
            self._defaults[name] = replacement

    def _load_catalog(self, catalog_path: Path, *, built_in: bool = True) -> None:
        try:
            records = json.loads(catalog_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return
        if not isinstance(records, list):
            return
        try:
            excluded_audio = {
                line for raw in REFERENCE_EXCLUSIONS.read_text(encoding="utf-8").splitlines()
                if (line := raw.strip()) and not line.startswith("#")
            }
        except FileNotFoundError:
            excluded_audio = set()
        rank = {"คาดว่าเสียงชาย": 0, "คาดว่าเสียงหญิง": 1, "ยังไม่แน่ใจ": 2}
        records = sorted(
            (item for item in records if isinstance(item, dict)),
            key=lambda item: rank.get(str(item.get("gender") or "ยังไม่แน่ใจ"), 3),
        )
        counts = {"คาดว่าเสียงชาย": 0, "คาดว่าเสียงหญิง": 0, "ยังไม่แน่ใจ": 0}
        style_names = {
            "pitch-low": "ระดับเสียงทุ้ม",
            "pitch-mid-low": "ระดับเสียงกลางค่อนไปทางทุ้ม",
            "pitch-mid-uncertain": "ระดับเสียงก้ำกึ่ง",
            "pitch-mid-high": "ระดับเสียงกลางค่อนไปทางสูง",
            "pitch-high": "ระดับเสียงสูง",
            "pitch-uncertain": "ประเมินระดับเสียงไม่ได้",
        }
        for item in records:
            if not isinstance(item, dict):
                continue
            try:
                profile_id = str(item["id"])
                audio = (catalog_path.parent / str(item["audio"])).resolve()
                text = " ".join(str(item["prompt_text"]).split())
            except (KeyError, TypeError):
                continue
            if not profile_id or not audio.is_file() or not text:
                continue
            gender = str(item.get("gender") or "ยังไม่แน่ใจ")
            counts[gender] = counts.get(gender, 0) + 1
            number = counts[gender]
            if audio.stem in excluded_audio:
                continue
            tags = item.get("style_tags", [])
            style = ", ".join(style_names.get(str(tag), str(tag)) for tag in tags)
            self._profiles[profile_id] = VoiceProfile(
                profile_id=profile_id,
                name=item.get("name") or f"{gender} {number:03d}",
                gender=gender,
                style=style or "ไม่ระบุ",
                reference_audio=str(audio),
                reference_text=text,
                built_in=built_in,
            )

    def _find_character(self, key: str) -> dict[str, Any] | None:
        if not key:
            return None
        for character in self._characters:
            aliases = [character.get("name", ""), *character.get("aliases", [])]
            if key in {self._speaker_key(str(alias)) for alias in aliases}:
                return character
        return None

    def _load_user_roster(self, roster_path: Path) -> None:
        if not roster_path.is_file():
            return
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
            aliases = [value for value in (fields[2].split(",") if len(fields) > 2 else []) if value.strip()]
            candidate = {"name": name, "gender": gender, "aliases": aliases, "source": "User-provided character list"}
            existing = self._find_character(self._speaker_key(name))
            if existing is None:
                existing = next((item for alias in aliases if (item := self._find_character(self._speaker_key(alias)))), None)
            if existing is not None:
                prior_aliases = [str(value) for value in existing.get("aliases", [])]
                old_name = str(existing.get("name", ""))
                prior_voice_id = str(existing.get("voice_id", ""))
                prior_profile = self.get(prior_voice_id)
                expected_gender = {"male": "คาดว่าเสียงชาย", "female": "คาดว่าเสียงหญิง"}.get(gender.casefold())
                if prior_profile is not None and (expected_gender is None or prior_profile.gender == expected_gender):
                    candidate["voice_id"] = prior_voice_id
                candidate["aliases"] = list(dict.fromkeys([*prior_aliases, old_name, *aliases]))
                candidate["aliases"] = [alias for alias in candidate["aliases"] if self._speaker_key(alias) != self._speaker_key(name)]
                self._characters.remove(existing)
            self._characters.append(candidate)

    def choose_voice_for_gender(self, gender: str, ordinal: int) -> str:
        wanted = {"male": "คาดว่าเสียงชาย", "female": "คาดว่าเสียงหญิง"}.get(gender.casefold())
        pool = [profile.profile_id for profile in self._profiles.values() if wanted and profile.gender == wanted]
        if not pool:
            pool = list(self._profiles)
        return pool[ordinal % len(pool)]

    def _assign_character_voice_defaults(self) -> None:
        counters: dict[str, int] = {}
        for character in self._characters:
            gender = str(character.get("gender", "unknown")).casefold()
            ordinal = counters.get(gender, 0)
            current_id = str(character.get("voice_id", ""))
            current = self.get(current_id)
            expected_gender = {"male": "คาดว่าเสียงชาย", "female": "คาดว่าเสียงหญิง"}.get(gender)
            if current is None or (expected_gender is not None and current.gender != expected_gender):
                character["voice_id"] = self.choose_voice_for_gender(gender, ordinal)
            counters[gender] = ordinal + 1

    @staticmethod
    def _speaker_key(speaker: str | None) -> str:
        key = " ".join((speaker or "").split()).casefold()
        if key in {"kolt and associates", "kolt & associates", "kolt & sociat", "kolt and sociat"}:
            return "kolt associates"
        return key
