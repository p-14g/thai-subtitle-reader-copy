"""Windows UI for reading VI Translator subtitles with offline JaiTTS."""

from __future__ import annotations

from queue import Empty, Queue
from threading import Event, Thread
from pathlib import Path
import json
import tkinter as tk
from tkinter import filedialog, font, messagebox, ttk

from .jai_engine import MODE_STEPS, JaiTtsEngine
from .live_reader import LiveSubtitleReader
from .queue_manager import SpeechQueue
from .vi_state_client import DEFAULT_STATE_URL, SubtitleSnapshot
from .voice_profiles import VOICE_GENDERS, VoiceProfileStore
from .pronunciation import SKIP_PRONUNCIATION, PronunciationDictionary


def _scrollable_tree(parent: tk.Misc, row: int, padding: int, **options) -> ttk.Treeview:
    frame = ttk.Frame(parent)
    frame.grid(row=row, column=0, sticky="nsew", padx=padding)
    frame.columnconfigure(0, weight=1)
    frame.rowconfigure(0, weight=1)
    tree = ttk.Treeview(frame, **options)
    scrollbar = ttk.Scrollbar(frame, orient="vertical", command=tree.yview)
    tree.configure(yscrollcommand=scrollbar.set)
    tree.grid(row=0, column=0, sticky="nsew")
    scrollbar.grid(row=0, column=1, sticky="ns")
    return tree


def _search_row(parent: tk.Misc, row: int, padding: int, label: str) -> tk.StringVar:
    frame = ttk.Frame(parent)
    frame.grid(row=row, column=0, sticky="ew", padx=padding, pady=(0, 8))
    query = tk.StringVar(master=parent)
    ttk.Label(frame, text=label).pack(side="left", padx=(0, 8))
    ttk.Entry(frame, textvariable=query).pack(side="left", fill="x", expand=True)
    ttk.Button(frame, text="ล้าง", command=lambda: query.set("")).pack(side="left", padx=(8, 0))
    return query


def _configure_thai_fonts(root: tk.Tk) -> str:
    available = {name.casefold(): name for name in font.families(root)}
    family = next(
        (available[name.casefold()] for name in ("Noto Sans Thai Looped", "Tahoma", "Leelawadee UI")
         if name.casefold() in available),
        font.nametofont("TkDefaultFont", root=root).actual("family"),
    )
    for name in ("TkDefaultFont", "TkTextFont", "TkMenuFont", "TkHeadingFont", "TkTooltipFont"):
        if name in font.names(root):
            font.nametofont(name, root=root).configure(family=family, size=11)
    style = ttk.Style(root)
    style.configure(".", font="TkDefaultFont")
    row_height = font.nametofont("TkDefaultFont", root=root).metrics("linespace") + 8
    style.configure("Treeview", font="TkDefaultFont", rowheight=row_height)
    style.configure("Treeview.Heading", font="TkHeadingFont")
    root.option_add("*TCombobox*Listbox.font", "TkTextFont")
    return family


class ThaiSubtitleReaderApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        root.title("Thai Subtitle Reader")
        self.font_family = _configure_thai_fonts(root)
        root.geometry("900x620")
        root.minsize(760, 540)

        self.events: Queue[tuple[str, object]] = Queue()
        self.reader: LiveSubtitleReader | None = None
        self._speech_queue: SpeechQueue | None = None
        self._startup_thread: Thread | None = None
        self._stopping = False
        self.engine: JaiTtsEngine | None = None
        self._closing = Event()
        self._start_cancel = Event()
        self._speech_preview_active = Event()
        self._speech_preview_stop = Event()
        root_path = Path(__file__).resolve().parents[2]
        self.pronunciation_dictionary = PronunciationDictionary(root_path / "data" / "pronunciation_dictionary.json", root_path / "work" / "settings" / "pronunciation_dictionary.json")
        self.voice_store = VoiceProfileStore(
            root_path / "work" / "settings" / "voice_profiles.json",
            root_path / "work" / "sources" / "thonburian-tts" / "assets" / "000000.wav",
            "ใครเป็นผู้รับ",
            root_path / "work" / "voice_refs" / "jaitts_thai_802" / "voices.json",
            root_path / "data" / "characters.json",
        )
        self.detected_speakers: set[str] = set()
        self._playback_settings_path = root_path / "work" / "settings" / "jai_playback.json"
        mode, speed = self._load_playback_settings()
        self.mode = tk.StringVar(value=mode)
        self.speed = tk.StringVar(value=f"{speed:.1f}x")
        self.status = tk.StringVar(value="Ready — VI Translator must be running")
        self.speech_stats = tk.StringVar(value="คิวเสียง: —")
        self.subtitle = tk.StringVar(value="Waiting for a Thai subtitle…")
        self._build_ui()
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.after(100, self._drain_events)

    def _build_ui(self) -> None:
        frame = ttk.Frame(self.root, padding=16)
        frame.pack(fill="both", expand=True)

        ttk.Label(frame, text="THAI SUBTITLE READER", font=(self.font_family, 17, "bold")).pack(anchor="w")
        ttk.Label(
            frame,
            text="VI Translator Direct HTTP · No OCR · JaiTTS offline",
        ).pack(anchor="w", pady=(2, 12))

        controls = ttk.Frame(frame)
        controls.pack(fill="x", pady=(0, 8))
        ttk.Label(controls, text="Speech mode").pack(side="left")
        self.mode_selector = ttk.Combobox(
            controls,
            textvariable=self.mode,
            values=tuple(MODE_STEPS),
            state="readonly",
            width=16,
        )
        self.mode_selector.pack(side="left", padx=(6, 14))
        self.mode_selector.bind("<<ComboboxSelected>>", self._on_mode_change)

        self.start_button = ttk.Button(controls, text="Start reading", command=self.start)
        self.start_button.pack(side="left")
        self.stop_button = ttk.Button(controls, text="Stop", command=self.stop, state="disabled")
        self.stop_button.pack(side="left", padx=(8, 0))

        action_row = ttk.Frame(frame)
        action_row.pack(fill="x", pady=(0, 8))
        ttk.Button(
            action_row,
            text="Pronunciation dictionary…",
            command=self.open_dictionary,
        ).pack(side="right", padx=(8, 0))
        ttk.Button(
            action_row,
            text="Character voices…",
            command=self.open_voice_profiles,
        ).pack(side="right")

        self.speed_controls = ttk.Frame(frame)
        self.speed_controls.pack(fill="x", pady=(0, 8))
        ttk.Label(self.speed_controls, text="Playback speed").pack(side="left")
        self.speed_box = ttk.Combobox(
            self.speed_controls,
            textvariable=self.speed,
            values=("0.7x", "0.8x", "0.9x", "1.0x", "1.1x", "1.2x", "1.3x", "1.4x", "1.5x"),
            state="readonly",
            width=8,
        )
        self.speed_box.pack(side="left", padx=(8, 8))
        self.speed_box.bind("<<ComboboxSelected>>", self._on_speed_change)

        endpoint_row = ttk.Frame(frame)
        endpoint_row.pack(fill="x", pady=(0, 8))
        ttk.Label(endpoint_row, text="VI Translator state endpoint").pack(side="left")
        ttk.Label(endpoint_row, text=DEFAULT_STATE_URL, font=("Consolas", 10)).pack(side="left", padx=(8, 0))

        ttk.Label(frame, text="CURRENT THAI SUBTITLE", font=(self.font_family, 11, "bold")).pack(anchor="w")
        preview = ttk.Label(
            frame,
            textvariable=self.subtitle,
            font=(self.font_family, 15),
            wraplength=820,
            justify="left",
            padding=14,
            relief="solid",
        )
        preview.pack(fill="both", expand=True, pady=(6, 10))
        preview.bind("<Configure>", lambda event: preview.configure(wraplength=max(180, event.width - 28)))
        ttk.Label(frame, textvariable=self.status, wraplength=820).pack(anchor="w")
        ttk.Label(frame, textvariable=self.speech_stats, wraplength=820).pack(anchor="w", pady=(6, 0))
        ttk.Label(
            frame,
            text=(
                "Named speakers use the assigned voice or roster gender. Unnamed/unknown NPCs can be randomized. "
                "JaiTTS voice cloning runs locally."
            ),
            wraplength=820,
        ).pack(anchor="w", pady=(6, 0))

    def start(self) -> None:
        if self.reader is not None or self._stopping or (
            self._startup_thread is not None and self._startup_thread.is_alive()
        ):
            return
        if self._speech_preview_active.is_set():
            self.status.set("รอให้เสียงตัวอย่างเล่นจบก่อนเริ่มอ่านซับ")
            return
        self._start_cancel.clear()
        self._speech_queue = None
        self.speech_stats.set("คิวเสียง: —")
        self.start_button.configure(state="disabled")
        self.stop_button.configure(state="normal")
        engine = self._configure_engine()
        self.status.set("Loading and warming JaiTTS on the GPU…")

        def load_and_start() -> None:
            try:
                engine.prepare()
                if self._closing.is_set() or self._start_cancel.is_set():
                    return
                self.events.put(("progress", "Warming up speech model…"))
                engine.warmup()
                if self._closing.is_set() or self._start_cancel.is_set():
                    return
                speech_queue = SpeechQueue(
                    engine.speak,
                    prepare_speech=engine.prepare_speech,
                    duplicate_window_seconds=8.0,
                    max_pending=3,
                    on_error=lambda error: self.events.put(("error", error)),
                )
                self._speech_queue = speech_queue
                engine.set_pending_jobs_provider(speech_queue.waiting_for_playback_count)
                reader = LiveSubtitleReader(
                    speech_queue,
                    poll_interval_seconds=0.08,
                    first_poll_interval_seconds=0.04,
                    on_subtitle=lambda item: self.events.put(("subtitle", item)),
                    on_error=lambda error: self.events.put(("error", error)),
                )
                self.reader = reader
                reader.start()
                self.events.put(("status", f"Listening to {DEFAULT_STATE_URL} · JaiTTS"))
            except Exception as error:
                self.events.put(("start_error", error))

        self._startup_thread = Thread(target=load_and_start, name="app-startup", daemon=True)
        self._startup_thread.start()

    def stop(self) -> None:
        if self._stopping:
            return
        self._stopping = True
        self._start_cancel.set()
        self.start_button.configure(state="disabled")
        self.stop_button.configure(state="disabled")
        self.status.set("กำลังหยุด — รอให้เสียงปัจจุบันจบ…")

        def finish() -> None:
            if self._startup_thread is not None:
                self._startup_thread.join()
            reader = self.reader
            if reader is not None:
                reader.stop(timeout=None)
            self.events.put(("stopped", None))

        Thread(target=finish, name="app-stop", daemon=True).start()

    def _drain_events(self) -> None:
        while True:
            try:
                kind, value = self.events.get_nowait()
            except Empty:
                break
            if kind == "stopped":
                self.reader = None
                self._startup_thread = None
                self._stopping = False
                if self._closing.is_set():
                    self.root.destroy()
                    return
                self.start_button.configure(state="normal")
                self.stop_button.configure(state="disabled")
                self.status.set("Stopped")
                continue
            if self._stopping:
                continue
            if kind == "subtitle" and isinstance(value, SubtitleSnapshot):
                prefix = f"{value.speaker}: " if value.speaker else ""
                self.subtitle.set(prefix + value.text)
                if value.speaker:
                    self.detected_speakers.add(value.speaker)
            elif kind == "status":
                self.status.set(str(value))
                self.stop_button.configure(state="normal")
            elif kind == "progress":
                self.status.set(str(value))
            elif kind in {"error", "start_error"}:
                self.status.set(f"{kind.replace('_', ' ').title()}: {value}")
                if kind == "start_error":
                    self.start_button.configure(state="normal")
                    self.stop_button.configure(state="disabled")
        self._update_speech_stats()
        self.root.after(100, self._drain_events)

    def _update_speech_stats(self) -> None:
        if self._speech_queue is None:
            return
        stats = self._speech_queue.stats()
        synth = f"{stats.synthesis_ms:.0f} ms" if stats.synthesis_ms is not None else "—"
        wait = f"{stats.queue_to_play_ms:.0f} ms" if stats.queue_to_play_ms is not None else "—"
        active = "กำลังเล่น" if stats.playing else "ว่าง"
        self.speech_stats.set(
            f"{active}  |  รอ {stats.pending}  ·  สร้าง {int(stats.generating)}  ·  พร้อม {stats.prepared}\n"
            f"สังเคราะห์ล่าสุด {synth}  ·  จากเข้าคิวถึงเรียกเล่น {wait}\n"
            f"เล่นแล้ว {stats.played}  ·  ข้ามคิวเก่า {stats.dropped}  ·  กันซ้ำ {stats.duplicates}"
        )

    def _load_playback_settings(self) -> tuple[str, float]:
        try:
            values = json.loads(self._playback_settings_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return "Balanced Mode", 1.0
        if not isinstance(values, dict):
            return "Balanced Mode", 1.0
        mode = values.get("mode")
        speed = values.get("playback_speed")
        return (
            mode if isinstance(mode, str) and mode in MODE_STEPS else "Balanced Mode",
            float(speed) if isinstance(speed, (int, float)) and 0.7 <= speed <= 1.5 else 1.0,
        )

    def _save_playback_settings(self) -> None:
        try:
            self._playback_settings_path.parent.mkdir(parents=True, exist_ok=True)
            temporary = self._playback_settings_path.with_suffix(".tmp")
            temporary.write_text(json.dumps({
                "mode": self.mode.get(),
                "playback_speed": float(self.speed.get().removesuffix("x")),
            }, indent=2) + "\n", encoding="utf-8")
            temporary.replace(self._playback_settings_path)
        except OSError as error:
            self.status.set(f"Could not save JaiTTS settings: {error}")

    def _configure_engine(self) -> JaiTtsEngine:
        if self.engine is None:
            self.engine = JaiTtsEngine(
                self.mode.get(), self.voice_store, self.pronunciation_dictionary
            )
        self.engine.set_mode(self.mode.get())
        self.engine.set_playback_speed(float(self.speed.get().removesuffix("x")))
        return self.engine

    def _on_mode_change(self, _event=None) -> None:
        if self.engine is not None:
            self.engine.set_mode(self.mode.get())
        self._save_playback_settings()

    def _on_speed_change(self, _event=None) -> None:
        if self.engine is not None:
            self.engine.set_playback_speed(float(self.speed.get().removesuffix("x")))
        self._save_playback_settings()

    def open_voice_profiles(self) -> None:
        window = tk.Toplevel(self.root)
        window.title("Character voices")
        window.geometry("1060x830")
        window.minsize(900, 760)
        window.transient(self.root)
        window.columnconfigure(0, weight=1)

        profiles = self.voice_store.profiles()
        library_heading = tk.StringVar(master=window)
        ttk.Label(
            window,
            textvariable=library_heading,
            font=(self.font_family, 12, "bold"),
        ).grid(row=0, column=0, sticky="w", padx=14, pady=(14, 4))
        ttk.Label(
            window,
            text="กลุ่มชาย/หญิงเป็นการประเมินจากระดับเสียงโดยประมาณ · กลุ่มก้ำกึ่งแยกไว้ในโฟลเดอร์ ‘ยังไม่แน่ใจ’",
            wraplength=660,
        ).grid(row=1, column=0, sticky="w", padx=14, pady=(0, 12))

        speaker_var = tk.StringVar()
        reference_var = tk.StringVar()
        library_groups: dict[str, dict[str, str]] = {
            "เสียงเดิม": {},
            "เสียง Netflix": {},
            "นักพากย์": {},
        }
        for profile in profiles:
            if profile.built_in:
                group = "เสียงเดิม"
            elif profile.profile_id.startswith("nf_"):
                group = "เสียง Netflix"
            else:
                group = "นักพากย์"
            label = f"{profile.name} · {profile.style} [{profile.profile_id}]"
            library_groups[group][label] = profile.profile_id
        voice_vars = {group: tk.StringVar(master=window) for group in library_groups}

        def selected_profile_id() -> str | None:
            for group, labels in library_groups.items():
                profile_id = labels.get(voice_vars[group].get())
                if profile_id:
                    return profile_id
            return None

        def show_reference(*_args) -> None:
            profile_id = selected_profile_id()
            profile = self.voice_store.get(profile_id) if profile_id else None
            reference_var.set(
                f"{profile.gender} · {profile.style}\nข้อความเสียงตัวอย่าง: {profile.reference_text}"
                if profile
                else ""
            )

        def select_voice(selected_group: str) -> None:
            for group, variable in voice_vars.items():
                if group != selected_group:
                    variable.set("")
            show_reference()

        def refresh_mapping_summary() -> None:
            assigned = len(self.voice_store.assignments())
            counts = " · ".join(f"{group} {len(labels)} เสียง" for group, labels in library_groups.items())
            library_heading.set(f"{counts} · กำหนดเองแล้ว {assigned} ตัวละคร")

        def assign_voice() -> None:
            profile_id = selected_profile_id()
            try:
                if not profile_id:
                    raise ValueError("Select a voice profile")
                self.voice_store.assign(speaker_var.get(), profile_id)
                refresh_mapping_summary()
                refresh_roster()
            except ValueError as error:
                messagebox.showerror("Voice assignment", str(error), parent=window)

        def preview_voice() -> None:
            if self._stopping or self._speech_preview_active.is_set():
                return
            profile_id = selected_profile_id()
            if not profile_id:
                messagebox.showinfo("Voice sample", "เลือกเสียงจากคลังก่อน", parent=window)
                return
            engine = self._configure_engine()
            self._speech_preview_stop.clear()
            self._speech_preview_active.set()
            Thread(
                target=self._play_voice_preview,
                args=(engine, profile_id),
                name="voice-preview",
                daemon=True,
            ).start()

        def import_voice() -> None:
            filename = filedialog.askopenfilename(
                parent=window,
                title="เลือกไฟล์เสียงอ้างอิง",
                filetypes=(("ไฟล์เสียง", "*.wav *.mp3 *.flac"),),
            )
            if not filename:
                return
            source = Path(filename)
            dialog = tk.Toplevel(window)
            dialog.title("เพิ่มไฟล์เสียง")
            dialog.transient(window)
            dialog.columnconfigure(0, weight=1)
            dialog.grab_set()

            name_var = tk.StringVar(master=dialog, value=source.stem)
            gender_var = tk.StringVar(master=dialog, value=VOICE_GENDERS[-1])
            ttk.Label(
                dialog, text=f"{source.name}\nใช้ช่วงพูดคนเดียว 1–12 วินาที",
                wraplength=440,
            ).grid(row=0, column=0, sticky="w", padx=14, pady=(14, 4))
            ttk.Label(dialog, text="ชื่อโปรไฟล์").grid(row=1, column=0, sticky="w", padx=14)
            name_entry = ttk.Entry(dialog, textvariable=name_var)
            name_entry.grid(row=2, column=0, sticky="ew", padx=14, pady=(0, 8))
            ttk.Label(dialog, text="กลุ่มเสียง").grid(row=3, column=0, sticky="w", padx=14)
            ttk.Combobox(dialog, textvariable=gender_var, values=VOICE_GENDERS, state="readonly").grid(
                row=4, column=0, sticky="ew", padx=14, pady=(0, 8),
            )
            ttk.Label(dialog, text="ข้อความที่พูดในคลิป").grid(row=5, column=0, sticky="w", padx=14)
            transcript = tk.Text(dialog, height=4, width=45, wrap="word", font="TkDefaultFont")
            transcript.grid(row=6, column=0, sticky="ew", padx=14)

            def save_import() -> None:
                try:
                    profile = self.voice_store.import_voice(
                        source, name_var.get(), transcript.get("1.0", "end-1c"), gender_var.get()
                    )
                except (OSError, ValueError, RuntimeError) as error:
                    messagebox.showerror("เพิ่มเสียงไม่สำเร็จ", str(error), parent=dialog)
                    return
                group = "นักพากย์"
                label = f"{profile.name} · {profile.style} [{profile.profile_id}]"
                library_groups[group][label] = profile.profile_id
                voice_search.set("")
                voice_vars[group].set(label)
                select_voice(group)
                refresh_mapping_summary()
                dialog.destroy()

            actions = ttk.Frame(dialog)
            actions.grid(row=7, column=0, sticky="e", padx=14, pady=14)
            ttk.Button(actions, text="เพิ่มเข้าคลัง", command=save_import).pack(side="left", padx=(0, 8))
            ttk.Button(actions, text="ยกเลิก", command=dialog.destroy).pack(side="left")
            name_entry.focus_set()

        character_search = _search_row(window, 2, 14, "ค้นหาตัวละคร")
        roster = _scrollable_tree(window, 3, 14, columns=("gender", "voice"), show="tree headings", height=10)
        roster.heading("#0", text="Character name")
        roster.heading("gender", text="Gender (source information)")
        roster.heading("voice", text="Voice profile")
        roster.column("#0", width=210)
        roster.column("gender", width=200)
        roster.column("voice", width=430)
        window.rowconfigure(3, weight=1, minsize=280)
        mapping = ttk.LabelFrame(window, text="เลือกหรือเพิ่มชื่อตัวละคร แล้วกำหนดเสียง", padding=10)
        mapping.grid(row=4, column=0, sticky="ew", padx=14, pady=(8, 14))
        mapping.columnconfigure(1, weight=1)
        mapping.columnconfigure(3, weight=2)
        ttk.Label(mapping, text="Character name").grid(row=0, column=0, sticky="w")
        speaker_box = ttk.Combobox(mapping, textvariable=speaker_var, width=22)
        speaker_box.grid(row=0, column=1, padx=(6, 12), sticky="ew")
        voice_boxes = {}
        for row, (group, labels) in enumerate(library_groups.items()):
            padding = (8, 0) if row else 0
            ttk.Label(mapping, text=group).grid(row=row, column=2, sticky="w", pady=padding)
            box = ttk.Combobox(
                mapping,
                textvariable=voice_vars[group],
                values=tuple(labels),
                state="readonly",
                width=43,
            )
            box.grid(row=row, column=3, padx=(6, 12), pady=padding, sticky="ew")
            box.bind("<<ComboboxSelected>>", lambda _event, group=group: select_voice(group))
            voice_boxes[group] = box
        buttons = ttk.Frame(mapping)
        buttons.grid(row=1, column=0, columnspan=2, sticky="w", pady=(8, 0))
        ttk.Button(buttons, text="Save / assign", command=assign_voice).pack(side="left")
        ttk.Button(buttons, text="Play sample", command=preview_voice).pack(side="left", padx=(8, 0))
        ttk.Button(buttons, text="Stop", command=self._speech_preview_stop.set).pack(side="left", padx=(8, 0))
        ttk.Button(mapping, text="Add ไฟล์เสียง…", command=import_voice).grid(
            row=2, column=0, columnspan=2, sticky="w", pady=(8, 0),
        )
        voice_search = tk.StringVar(master=window)
        ttk.Label(mapping, text="ค้นหาเสียง").grid(row=3, column=2, sticky="w", pady=(8, 0))
        ttk.Entry(mapping, textvariable=voice_search).grid(
            row=3, column=3, sticky="ew", padx=(6, 12), pady=(8, 0)
        )
        def filter_voices(*_args) -> None:
            query = voice_search.get().strip().casefold()
            for group, labels in library_groups.items():
                voice_boxes[group].configure(values=tuple(
                    label for label, profile_id in labels.items()
                    if query in label.casefold()
                    or query in Path(self.voice_store.get(profile_id).reference_audio).stem.casefold()
                ))
        voice_search.trace_add("write", filter_voices)
        ttk.Label(mapping, textvariable=reference_var, wraplength=780).grid(
            row=4, column=0, columnspan=4, sticky="w", pady=(10, 0)
        )
        roster_names: dict[str, str] = {}
        def refresh_roster(*_args) -> None:
            roster.delete(*roster.get_children())
            roster_names.clear()
            query = character_search.get().strip().casefold()
            rows = {item["name"]: (item.get("gender", "unknown"), item.get("voice_id", "")) for item in self.voice_store.characters()}
            aliases = {item["name"]: item.get("aliases", []) for item in self.voice_store.characters()}
            for name, profile_id in self.voice_store.assignments().items():
                rows.setdefault(self.voice_store.canonical_name(name), ("custom", profile_id))
            for name in self.detected_speakers:
                rows.setdefault(self.voice_store.canonical_name(name), ("detected", self.voice_store.assigned_profile_id(name)))
            for name, (gender, _default_id) in sorted(rows.items(), key=lambda entry: entry[0].casefold()):
                profile = self.voice_store.get(self.voice_store.assigned_profile_id(name))
                label = f"{profile.name} · {profile.style}" if profile else ""
                if query and query not in " ".join((name, *aliases.get(name, []), label)).casefold():
                    continue
                iid = roster.insert("", "end", text=name, values=(gender, label))
                roster_names[iid] = name
            speaker_box.configure(values=tuple(sorted(rows, key=str.casefold)))
        def select_character(_event=None) -> None:
            selected = roster.selection()
            if selected:
                name = roster_names.get(selected[0], "")
                speaker_var.set(name)
                wanted = self.voice_store.assigned_profile_id(name)
                for group, labels in library_groups.items():
                    voice_vars[group].set(next((label for label, profile_id in labels.items() if profile_id == wanted), ""))
                show_reference()
        roster.bind("<<TreeviewSelect>>", select_character)
        character_search.trace_add("write", refresh_roster)
        for group, labels in library_groups.items():
            if labels:
                voice_vars[group].set(next(iter(labels)))
                break
        show_reference()
        refresh_mapping_summary()
        refresh_roster()

    def _play_voice_preview(self, engine: JaiTtsEngine, profile_id: str) -> None:
        try:
            engine.preview_reference(profile_id, self._speech_preview_stop)
        except Exception as error:
            self.events.put(("error", error))
        finally:
            self._speech_preview_active.clear()

    def _preview_dictionary_text(self, text: str) -> None:
        if self._stopping or self._speech_preview_active.is_set():
            return
        engine = self._configure_engine()
        self._speech_preview_stop.clear()
        self._speech_preview_active.set()
        self.status.set("กำลังสร้างเสียงตัวอย่างคำอ่าน…")

        def play() -> None:
            try:
                if not self._closing.is_set():
                    engine.preview_text(text, self._speech_preview_stop)
                    self.events.put(("progress", "หยุดเสียงตัวอย่างแล้ว" if self._speech_preview_stop.is_set() else "เล่นตัวอย่างคำอ่านเสร็จแล้ว"))
            except Exception as error:
                self.events.put(("error", error))
            finally:
                self._speech_preview_active.clear()

        Thread(target=play, name="dictionary-preview", daemon=True).start()

    def open_dictionary(self) -> None:
        window = tk.Toplevel(self.root)
        window.title("Pronunciation dictionary")
        window.geometry("760x600")
        window.minsize(640, 500)
        window.transient(self.root)
        window.columnconfigure(0, weight=1)
        window.rowconfigure(2, weight=1)
        ttk.Label(window, text="คำในซับ → คำอ่านที่ส่งให้ TTS", font=(self.font_family, 12, "bold")).grid(row=0, column=0, sticky="w", padx=12, pady=10)
        search = _search_row(window, 1, 12, "ค้นหาคำ")
        tree = _scrollable_tree(window, 2, 12, columns=("spoken",), show="tree headings")
        tree.heading("#0", text="คำต้นฉบับ")
        tree.heading("spoken", text="คำอ่าน")
        tree.column("#0", width=280)
        tree.column("spoken", width=340)
        form = ttk.Frame(window, padding=12)
        form.grid(row=3, column=0, sticky="ew")
        form.columnconfigure(0, weight=1)
        form.columnconfigure(1, weight=1)
        original_var, spoken_var = tk.StringVar(), tk.StringVar()
        ttk.Label(form, text="คำต้นฉบับ").grid(row=0, column=0, sticky="w")
        ttk.Entry(form, textvariable=original_var, width=26).grid(row=1, column=0, padx=(0, 8), sticky="ew")
        ttk.Label(form, text="คำอ่าน (ใส่ - เพื่อข้าม)").grid(row=0, column=1, sticky="w")
        ttk.Entry(form, textvariable=spoken_var, width=26).grid(row=1, column=1, padx=(0, 8), sticky="ew")
        def refresh(*_args) -> None:
            tree.delete(*tree.get_children())
            query = search.get().strip().casefold()
            for term, spoken in sorted(self.pronunciation_dictionary.entries().items(), key=lambda pair: pair[0].casefold()):
                if query and query not in term.casefold() and query not in spoken.casefold():
                    continue
                tree.insert("", "end", text=term, values=(spoken,))
        def choose(_event=None) -> None:
            selected = tree.selection()
            if selected:
                original_var.set(tree.item(selected[0], "text"))
                spoken_var.set(tree.item(selected[0], "values")[0])
        tree.bind("<<TreeviewSelect>>", choose)
        def save() -> None:
            try:
                self.pronunciation_dictionary.set_entry(original_var.get(), spoken_var.get())
                refresh()
            except ValueError as error:
                messagebox.showerror("Dictionary", str(error), parent=window)
        def delete() -> None:
            if original_var.get().strip():
                self.pronunciation_dictionary.delete_entry(original_var.get())
                refresh()
        def preview() -> None:
            text = spoken_var.get().strip() or original_var.get().strip()
            if not text:
                messagebox.showinfo("ฟังคำอ่าน", "พิมพ์คำอ่านหรือคำต้นฉบับก่อนครับ", parent=window)
                return
            if spoken_var.get().strip() == SKIP_PRONUNCIATION:
                messagebox.showinfo("ฟังคำอ่าน", "คำนี้จะถูกข้ามและไม่มีเสียงอ่านครับ", parent=window)
                return
            self._preview_dictionary_text(text)
        actions = ttk.Frame(form)
        actions.grid(row=2, column=0, columnspan=2, sticky="e", pady=(8, 0))
        ttk.Button(actions, text="ฟังคำอ่าน", command=preview).pack(side="left", padx=(0, 8))
        ttk.Button(actions, text="Stop", command=self._speech_preview_stop.set).pack(side="left", padx=(0, 8))
        ttk.Button(actions, text="Add / update", command=save).pack(side="left", padx=(0, 8))
        ttk.Button(actions, text="Delete", command=delete).pack(side="left")
        search.trace_add("write", refresh)
        refresh()

    def close(self) -> None:
        self._closing.set()
        self._speech_preview_stop.set()
        self.stop()


def main() -> None:
    root = tk.Tk()
    ThaiSubtitleReaderApp(root)
    root.mainloop()
