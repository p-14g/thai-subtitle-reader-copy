# Thai Subtitle Reader

Windows desktop app that reads Thai subtitles directly from VI Translator's loopback HTTP endpoint (`http://127.0.0.1:8790/state`) and speaks them with offline JaiTTS. Subtitle acquisition does not use screenshots or OCR.

## Development status

- JaiTTS runs locally on the RTX 4060 and has been benchmarked in `work/results`.
- IndexTTS2-Thai was removed from the project at the user's request.
- VI Translator's local `/state` endpoint returned HTTP 200, and the new parser received a live Thai subtitle snapshot with speaker `JASON`.
- The user confirmed the app reads VI Translator subtitles aloud; the reported delay was about one second.
- The speech queue serializes playback and suppresses repeated subtitle text.
- A local JaiTTS reference library has 802 Thai samples with matching prompt text. The app can preview samples and assign a voice to each detected speaker.
- Voice references are grouped into likely male-pitched, likely female-pitched, and uncertain folders using median fundamental frequency (F0); these are estimates, not verified speaker attributes.

## Source layout

- `src/thai_subtitle_reader/vi_state_client.py` — read-only loopback `/state` client and subtitle parser.
- `src/thai_subtitle_reader/queue_manager.py` — duplicate-aware speech queue with one line of JaiTTS synthesis ahead of playback.
- `src/thai_subtitle_reader/live_reader.py` — low-interval state polling and incremental subtitle delivery.
- `src/thai_subtitle_reader/jai_engine.py` — local JaiTTS loader with Fast/Balanced/Story step profiles.
- `src/thai_subtitle_reader/app.py` — Windows desktop UI for JaiTTS playback, voice assignments, and the pronunciation dictionary.
- `src/thai_subtitle_reader/voice_profiles.py` — built-in reference catalog and speaker assignments.

Install the declared Python dependencies into the project's environment with `work\\envs\\jai-tts\\Scripts\\python.exe -m pip install -e .` when setting it up. Then launch with `work\\envs\\jai-tts\\Scripts\\python.exe run_app.py` from the project folder.

Use `Character voices…` to assign a voice to a roster name or a custom speaker name. The app saves the selected speech mode and playback speed in `work/settings/jai_playback.json`.

Use `Add ไฟล์เสียง…` in Character voices to import a WAV, MP3, or FLAC clip with one speaker (1–12 seconds). Enter the words spoken in the clip as the reference transcript. The app saves a local WAV copy and adds the profile to `นักพากย์` for preview and assignment. Imported audio and the custom catalog are stored in `work/voice_refs/custom/`.

No screenshots or OCR are used for subtitle acquisition.

The 802 reference WAVs and matching text are kept in ignored `work/voice_refs/jaitts_thai_802/`; they are not added to GitHub. Pitch grouping puts 302 samples in `reference_audio/ชาย_คาดการณ์` and 500 in `reference_audio/หญิง_คาดการณ์`. The 81 voices that originally fell in the uncertain pitch range were moved into the female folder at the user's request; their pitch tags remain marked as uncertain. The thresholds and limitations are recorded in `PITCH_GROUPING.txt`. JaiTTS character-to-voice assignments are stored in ignored `work/settings/voice_profiles.json`.

# Built-in character names and pronunciation rules

The application seeds a roster from the user's supplied GTA VI names and
gender labels, with additional names from the GTA Wiki pages supplied for GTA
VI. Character names and gender labels are metadata only; assigned Thai JaiTTS
reference voices are generic local samples, not the game's actors or cloned
character voices. User-supplied labels such as `unknown` and `non-binary` are
preserved. Voice changes save against the canonical character name, including
when subtitles use an alias such as `Jason` for `Jason Duval`. An unrecognized
named speaker gets a random voice saved for that speaker; an unnamed NPC gets
a newly randomized voice for each subtitle line.

- [Characters in GTA VI](https://gta.fandom.com/wiki/Characters_in_GTA_VI)
- [Category: Characters in GTA VI](https://gta.fandom.com/wiki/Category%3ACharacters_in_GTA_VI)

Wiki roster and starter assignments are in `data/characters.json`; the full
user-supplied name and gender list is in `data/user_characters.csv`. The seeded
pronunciation rules are in `data/pronunciation_dictionary.json`; users can
manage additional rules from the app. User voice assignments and dictionary
overrides are stored under ignored `work/settings/` files.
