"""Install a separately supplied Voice_actor.zip into this Windows project."""

from argparse import ArgumentParser
from io import BytesIO
import json
from pathlib import Path, PurePosixPath
from tempfile import NamedTemporaryFile
import wave
from zipfile import BadZipFile, ZipFile


def _read_json(path: Path, default):
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8-sig"))
    return default


def _write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as stream:
        pending = Path(stream.name)
    try:
        pending.write_bytes(data)
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


def _write_json(path: Path, data) -> None:
    _write(path, (json.dumps(data, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))


def install(pack: Path, project: Path) -> tuple[int, int]:
    voice_dir = project / "work" / "voice_refs" / "Voice_actor"
    catalog_path = voice_dir / "voices.json"
    settings_path = project / "work" / "settings" / "voice_actor_assignments.json"
    records = {item["id"]: item for item in _read_json(catalog_path, [])}
    settings = _read_json(settings_path, {"assignments": {}})
    assignments = settings.setdefault("assignments", {})
    new_files: dict[Path, bytes] = {}
    installed_ids: set[str] = set()
    with ZipFile(pack) as archive:
        incoming = json.loads(archive.read("Voice_actor/voices.json").decode("utf-8-sig"))
        saved = json.loads(archive.read("Voice_actor/voice_actor_assignments.json").decode("utf-8-sig"))
        if not isinstance(incoming, list) or not isinstance(saved.get("assignments"), dict):
            raise ValueError("The archive has an invalid voice catalog or assignment list.")
        for item in incoming:
            profile_id = item["id"]
            relative = PurePosixPath(item["audio"])
            if (
                not isinstance(profile_id, str) or not profile_id
                or len(relative.parts) != 2 or relative.parent.name not in {"ชาย", "หญิง"}
                or relative.parent.name != item["gender"] or relative.suffix.lower() != ".wav"
                or any(char in relative.name for char in '\\:<>"|?*')
                or not str(item.get("prompt_text", "")).strip()
            ):
                raise ValueError(f"Invalid voice reference in catalog: {relative}")
            if profile_id in records and records[profile_id] != item:
                continue
            destination = voice_dir.joinpath(*relative.parts)
            if not destination.resolve().is_relative_to(voice_dir.resolve()):
                raise ValueError(f"Voice file would leave the project voice library: {relative}")
            content = archive.read(f"Voice_actor/{relative.as_posix()}")
            with wave.open(BytesIO(content), "rb") as recording:
                if not recording.getnframes():
                    raise ValueError(f"Voice file contains no audio: {relative}")
            if destination.exists():
                if destination.read_bytes() != content:
                    raise ValueError(f"A different local audio file already uses {relative}.")
            elif destination in new_files and new_files[destination] != content:
                raise ValueError(f"Conflicting files in the archive: {relative}")
            else:
                new_files[destination] = content
            records[profile_id] = item
            installed_ids.add(profile_id)

    if not installed_ids:
        raise ValueError("The archive does not contain any installable voice profiles.")
    added_assignments = 0
    for speaker, profile_id in saved["assignments"].items():
        if profile_id in installed_ids and speaker not in assignments:
            assignments[speaker] = profile_id
            added_assignments += 1
    for path, content in new_files.items():
        _write(path, content)
    _write_json(catalog_path, list(records.values()))
    _write_json(settings_path, settings)
    return len(installed_ids), added_assignments


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    try:
        profiles, added = install(args.archive, Path(__file__).resolve().parents[1])
    except (OSError, KeyError, TypeError, ValueError, AttributeError, EOFError, BadZipFile, wave.Error) as error:
        parser.exit(1, f"Unable to install voice pack: {error}\n")
    print(f"Voice pack ready. {profiles} profiles available from archive, {added} new character assignments.")


if __name__ == "__main__":
    main()
