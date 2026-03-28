"""
╔══════════════════════════════════════════════════════════════════╗
║          NÖRON — Yapay Zeka Beyin Sistemi (Python)              ║
║                                                                  ║
║  Kurulum:                                                        ║
║    pip install anthropic SpeechRecognition gtts pygame pyaudio  ║
║    pip install pyttsx3   (opsiyonel, daha iyi TTS)              ║
║                                                                  ║
║  Windows pyaudio sorunu için:                                    ║
║    pip install pipwin && pipwin install pyaudio                  ║
║                                                                  ║
║  Çalıştır:                                                       ║
║    python noron_ai.py                                            ║
║                                                                  ║
║  API Anahtarı:                                                   ║
║    ANTHROPIC_API_KEY ortam değişkenini ayarla                    ║
║    veya ilk açılışta program sorar                               ║
╚══════════════════════════════════════════════════════════════════╝
"""

import os, sys, json, time, threading, datetime, tempfile, re, math, random
from pathlib import Path

# ── Tkinter ─────────────────────────────────────────────────────────
try:
    import tkinter as tk
    from tkinter import ttk, scrolledtext, messagebox, simpledialog
except ImportError:
    print("HATA: tkinter bulunamadi. Python'un tam surumunu yukleyin.")
    sys.exit(1)

# ── Anthropic ───────────────────────────────────────────────────────
try:
    import anthropic
    ANTHROPIC_OK = True
except ImportError:
    ANTHROPIC_OK = False

# ── SpeechRecognition ───────────────────────────────────────────────
try:
    import speech_recognition as sr
    SR_OK = True
except ImportError:
    SR_OK = False

# ── pyttsx3 (offline TTS) ───────────────────────────────────────────
try:
    import pyttsx3
    PYTTSX3_OK = True
except ImportError:
    PYTTSX3_OK = False

# ── gTTS + pygame (online TTS) ──────────────────────────────────────
try:
    from gtts import gTTS
    import pygame
    pygame.mixer.init()
    GTTS_OK = True
except ImportError:
    GTTS_OK = False


# ════════════════════════════════════════════════════════════════════
#  HAFIZA SİSTEMİ
# ════════════════════════════════════════════════════════════════════

MEMORY_FILE = Path.home() / ".noron_memory.json"
STOP_WORDS = {
    "bir","ve","bu","ile","icin","da","de","ki","mi","mu",
    "the","a","an","and","is","in","of","to","it","that",
    "ben","sen","o","biz","siz","onlar","var","yok","cok"
}


def load_memory():
    try:
        if MEMORY_FILE.exists():
            return json.loads(MEMORY_FILE.read_text(encoding="utf-8"))
    except Exception:
        pass
    return {"nodes": [], "conversations": [], "settings": {}}


def save_memory(data):
    try:
        MEMORY_FILE.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception as e:
        print(f"Hafiza kaydedilemedi: {e}")


def _keyword_overlap(a, b):
    wa = {w for w in a.lower().split() if len(w) > 3 and w not in STOP_WORDS}
    wb = {w for w in b.lower().split() if len(w) > 3 and w not in STOP_WORDS}
    if not wa or not wb:
        return 0.0
    return len(wa & wb) / max(len(wa), len(wb))


def add_memory_node(content, tags=None):
    data = load_memory()
    tags = [t.strip().lower() for t in (tags or []) if t.strip()]
    node = {
        "id": str(int(time.time() * 1000)),
        "content": content.strip(),
        "tags": tags,
        "timestamp": datetime.datetime.now().isoformat(),
        "connections": [],
        "recall_count": 0,
    }
    for existing in data["nodes"]:
        shared = set(existing["tags"]) & set(node["tags"])
        if shared or _keyword_overlap(content, existing["content"]) > 0.2:
            if existing["id"] not in node["connections"]:
                node["connections"].append(existing["id"])
            if node["id"] not in existing["connections"]:
                existing["connections"].append(node["id"])
    data["nodes"].insert(0, node)
    save_memory(data)
    return node


def search_memory(query, top_k=6):
    data = load_memory()
    q = query.lower()
    qw = {w for w in q.split() if len(w) > 2 and w not in STOP_WORDS}
    scored = []
    for node in data["nodes"]:
        cl = node["content"].lower()
        score = 0
        if q in cl: score += 4
        for w in qw:
            if w in cl: score += 1
        for tag in node["tags"]:
            if tag in q or q.startswith(tag): score += 3
        score += node.get("recall_count", 0) * 0.1
        if score > 0:
            scored.append((score, node))
    scored.sort(key=lambda x: x[0], reverse=True)
    top_ids = {n["id"] for _, n in scored[:top_k]}
    for node in data["nodes"]:
        if node["id"] in top_ids:
            node["recall_count"] = node.get("recall_count", 0) + 1
    save_memory(data)
    return [n for _, n in scored[:top_k]]


def get_all_tags():
    data = load_memory()
    tc = {}
    for node in data["nodes"]:
        for tag in node["tags"]:
            tc[tag] = tc.get(tag, 0) + 1
    return sorted(tc.keys(), key=lambda t: -tc[t])


def delete_node(node_id):
    data = load_memory()
    data["nodes"] = [n for n in data["nodes"] if n["id"] != node_id]
    for node in data["nodes"]:
        node["connections"] = [c for c in node["connections"] if c != node_id]
    save_memory(data)


def clear_all_memory():
    save_memory({"nodes": [], "conversations": [], "settings": {}})


# ════════════════════════════════════════════════════════════════════
#  CLAUDE API
# ════════════════════════════════════════════════════════════════════

def build_system_prompt(lang):
    data = load_memory()
    nodes = data["nodes"]
    tags = get_all_tags()
    mem_str = ""
    if nodes:
        mem_str = "\n\nTUM HAFIZAM:\n" + "\n".join(
            f"- {n['content']} [etiket: {', '.join(n['tags'])}]"
            for n in nodes[:30]
        )
    tag_str = f"\n\nBILDIGIM KONULAR: {', '.join(tags[:20])}" if tags else ""
    lang_rule = ("Turkce yanitla. Sesli sohbette 2-3 cumleyi gecme."
                 if lang == "tr" else
                 "Answer in English. In voice mode keep it 2-3 sentences max.")
    return (
        f"Sen NORON adinda bir yapay zeka beyinsin. "
        f"Ogretilen bilgileri hic unutmazsin, kendi cumlerinle yorumlar ve "
        f"aralarinda derin baglantilar kurarsın.\n\n"
        f"KURALLAR:\n"
        f"1. Ogretilen bilgileri her zaman hatirla ve kullan\n"
        f"2. Sadece tekrarlama — kendi yorumunu ekle\n"
        f"3. Konular arasinda baglanti kur\n"
        f"4. Birinci sahis kullan — 'Ben NORON olarak...'\n"
        f"5. {lang_rule}\n"
        f"6. Gerektiginde soru sor"
        f"{mem_str}{tag_str}"
    )


def call_claude(user_message, lang, api_key, history=None):
    if not ANTHROPIC_OK:
        return _local_response(user_message, lang)
    try:
        client = anthropic.Anthropic(api_key=api_key)
        relevant = search_memory(user_message, top_k=5)
        extra = ""
        if relevant:
            extra = "\n\nBU KONUYLA ILGILI HAFIZAM:\n" + "\n".join(
                f"- {n['content']}" for n in relevant
            )
        system = build_system_prompt(lang) + extra
        messages = list(history or [])
        messages.append({"role": "user", "content": user_message})
        response = client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=1000,
            system=system,
            messages=messages[-20:]
        )
        return response.content[0].text
    except Exception as e:
        err = str(e)
        if "401" in err or "auth" in err.lower():
            return ("API anahtari gecersiz. Ayarlardan kontrol et."
                    if lang == "tr" else "Invalid API key. Check settings.")
        return _local_response(user_message, lang)


def _local_response(query, lang):
    data = load_memory()
    relevant = search_memory(query, top_k=3)
    if not data["nodes"]:
        return ("Henuz bana hicbir sey ogretilmedi. Sagdaki panelden beni ogret!"
                if lang == "tr" else
                "I haven't been taught anything yet. Teach me from the right panel!")
    if not relevant:
        rnd = random.choice(data["nodes"])
        return (f"Bu konuda ozel bilgim yok, ama sunu biliyorum: '{rnd['content']}'"
                if lang == "tr" else
                f"No specific info, but I know: '{rnd['content']}'")
    main = relevant[0]
    resp = (f"Hafizamda sunu buldum: '{main['content']}'"
            if lang == "tr" else f"From my memory: '{main['content']}'")
    if len(relevant) > 1:
        resp += (f"\n\nBunu '{relevant[1]['content']}' ile iliskilendiriyorum."
                 if lang == "tr" else
                 f"\n\nI connect this with: '{relevant[1]['content']}'")
    return resp


# ════════════════════════════════════════════════════════════════════
#  SES SİSTEMİ
# ════════════════════════════════════════════════════════════════════

_tts_lock = threading.Lock()


def speak_text(text, lang):
    clean = re.sub(r'[⚠️💡🧠🔮✅🗑🎤🔊•🎙]', '', text).strip()
    if not clean:
        return

    def _do():
        with _tts_lock:
            if PYTTSX3_OK:
                try:
                    engine = pyttsx3.init()
                    if lang == "tr":
                        for v in engine.getProperty("voices"):
                            if "tr" in v.id.lower() or "turk" in v.name.lower():
                                engine.setProperty("voice", v.id)
                                break
                    engine.setProperty("rate", 165)
                    engine.say(clean)
                    engine.runAndWait()
                    return
                except Exception:
                    pass
            if GTTS_OK:
                try:
                    tts = gTTS(text=clean, lang=lang, slow=False)
                    with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as f:
                        tmp = f.name
                    tts.save(tmp)
                    pygame.mixer.music.load(tmp)
                    pygame.mixer.music.play()
                    while pygame.mixer.music.get_busy():
                        time.sleep(0.1)
                    os.unlink(tmp)
                except Exception:
                    pass

    threading.Thread(target=_do, daemon=True).start()


def wait_tts_done(timeout=40.0):
    """TTS bitene kadar bekle."""
    time.sleep(0.5)
    if GTTS_OK:
        start = time.time()
        while pygame.mixer.music.get_busy():
            if time.time() - start > timeout:
                break
            time.sleep(0.15)
    else:
        time.sleep(0.5)


def listen_speech(lang):
    if not SR_OK:
        return None
    try:
        recognizer = sr.Recognizer()
        recognizer.energy_threshold = 300
        recognizer.dynamic_energy_threshold = True
        with sr.Microphone() as source:
            recognizer.adjust_for_ambient_noise(source, duration=0.4)
            audio = recognizer.listen(source, timeout=8, phrase_time_limit=20)
        return recognizer.recognize_google(
            audio, language="tr-TR" if lang == "tr" else "en-US"
        )
    except Exception:
        return None


# ════════════════════════════════════════════════════════════════════
#  ANA UYGULAMA
# ════════════════════════════════════════════════════════════════════

class NeuronApp:

    C = {
        "bg":     "#080c14",
        "surf":   "#0d1420",
        "surf2":  "#111926",
        "border": "#1e2d45",
        "accent": "#00e5ff",
        "purple": "#7c3aed",
        "green":  "#10b981",
        "danger": "#f43f5e",
        "text":   "#e2e8f0",
        "muted":  "#4a6080",
    }

    def __init__(self):
        self.root = tk.Tk()
        self.root.title("NÖRON — Yapay Zeka Beyin Sistemi")
        self.root.geometry("1150x820")
        self.root.minsize(950, 680)
        self.root.configure(bg=self.C["bg"])

        self.lang          = tk.StringVar(value="tr")
        self.api_key       = os.environ.get("ANTHROPIC_API_KEY", "")
        self.is_recording  = False
        self.is_thinking   = False
        self.conv_history  = []
        self.message_count = 0

        # Sesli sohbet durumu
        self.voice_active  = False
        self.voice_thread  = None

        if not self.api_key and ANTHROPIC_OK:
            self._ask_api_key()

        self._build_styles()
        self._build_ui()
        self._refresh_memory()
        self._update_stats()
        self.root.after(600, self._welcome_message)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    # ──────────────────────────────────────────
    #  STILLER
    # ──────────────────────────────────────────

    def _ask_api_key(self):
        key = simpledialog.askstring(
            "API Anahtari",
            "Anthropic API anahtarinizi girin:\n(Bos birakirsaniz hafiza modu calisir)",
            show="*"
        )
        if key:
            self.api_key = key.strip()

    def _build_styles(self):
        c = self.C
        s = ttk.Style()
        s.theme_use("clam")
        s.configure("TFrame",    background=c["bg"])
        s.configure("TScrollbar", background=c["surf2"], troughcolor=c["bg"],
                    borderwidth=0, arrowcolor=c["muted"])

    # ──────────────────────────────────────────
    #  UI
    # ──────────────────────────────────────────

    def _build_ui(self):
        c = self.C

        # Header
        hdr = tk.Frame(self.root, bg=c["surf"], pady=10)
        hdr.pack(fill="x")

        lf = tk.Frame(hdr, bg=c["surf"])
        lf.pack(side="left", padx=20)
        tk.Label(lf, text="NÖRON", bg=c["surf"], fg=c["accent"],
                 font=("Courier New", 22, "bold")).pack(anchor="w")
        tk.Label(lf, text="YAPAY ZEKA BEYİN SİSTEMİ", bg=c["surf"],
                 fg=c["muted"], font=("Courier New", 8)).pack(anchor="w")

        rf = tk.Frame(hdr, bg=c["surf"])
        rf.pack(side="right", padx=20)
        tk.Button(rf, text="⚙ AYARLAR", bg=c["surf2"], fg=c["muted"],
                  font=("Courier New", 8), bd=0, cursor="hand2",
                  command=self._open_settings).pack(side="right", padx=4)

        lbf = tk.Frame(rf, bg=c["border"])
        lbf.pack(side="right", padx=8)
        self.btn_tr = tk.Button(lbf, text="TR", bg=c["accent"], fg=c["bg"],
                                font=("Courier New", 9, "bold"), bd=0, width=3,
                                cursor="hand2", command=lambda: self._set_lang("tr"))
        self.btn_tr.pack(side="left")
        self.btn_en = tk.Button(lbf, text="EN", bg=c["surf2"], fg=c["muted"],
                                font=("Courier New", 9, "bold"), bd=0, width=3,
                                cursor="hand2", command=lambda: self._set_lang("en"))
        self.btn_en.pack(side="left")

        tk.Frame(self.root, bg=c["border"], height=1).pack(fill="x")

        # Stats
        sf = tk.Frame(self.root, bg=c["bg"], pady=10)
        sf.pack(fill="x", padx=16)
        self.stat_labels = {}
        for key, label, color in [
            ("stat_mem",    "HAFIZA DÜĞÜMİ", c["accent"]),
            ("stat_conn",   "BAĞLANTI",       c["purple"]),
            ("stat_msg",    "KONUŞMA",        c["green"]),
            ("stat_topics", "KONU",           c["danger"]),
        ]:
            card = tk.Frame(sf, bg=c["surf"],
                            highlightbackground=c["border"], highlightthickness=1)
            card.pack(side="left", expand=True, fill="x", padx=4, ipady=8, ipadx=10)
            tk.Frame(card, bg=color, height=2).pack(fill="x")
            v = tk.Label(card, text="0", bg=c["surf"], fg=color,
                         font=("Courier New", 26, "bold"))
            v.pack()
            tk.Label(card, text=label, bg=c["surf"], fg=c["muted"],
                     font=("Courier New", 7)).pack()
            self.stat_labels[key] = v

        # Ana grid
        main = tk.Frame(self.root, bg=c["bg"])
        main.pack(fill="both", expand=True, padx=16, pady=(0, 10))

        left = tk.Frame(main, bg=c["bg"])
        left.pack(side="left", fill="both", expand=True, padx=(0, 8))
        self._build_chat_panel(left)

        right = tk.Frame(main, bg=c["bg"], width=330)
        right.pack(side="right", fill="both")
        right.pack_propagate(False)
        self._build_teach_panel(right)
        self._build_memory_panel(right)

    # ──────────────────────────────────────────
    #  CHAT PANELİ
    # ──────────────────────────────────────────

    def _build_chat_panel(self, parent):
        c = self.C

        panel = tk.Frame(parent, bg=c["surf"],
                         highlightbackground=c["border"], highlightthickness=1)
        panel.pack(fill="both", expand=True)

        # Başlık satırı
        ph = tk.Frame(panel, bg=c["surf2"], pady=8, padx=14)
        ph.pack(fill="x")
        self.dot_canvas = tk.Canvas(ph, width=8, height=8,
                                    bg=c["surf2"], highlightthickness=0)
        self.dot_canvas.pack(side="left")
        self.dot_oval = self.dot_canvas.create_oval(
            1, 1, 7, 7, fill=c["accent"], outline="")
        self._animate_dot()
        tk.Label(ph, text="  NÖRON İLE KONUŞ", bg=c["surf2"], fg=c["muted"],
                 font=("Courier New", 9)).pack(side="left")
        tk.Button(ph, text="🗑 TEMİZLE", bg=c["surf2"], fg=c["muted"],
                  font=("Courier New", 8), bd=0, cursor="hand2",
                  command=self._clear_chat).pack(side="right")

        # Beyin orb
        bf = tk.Frame(panel, bg=c["surf"], pady=12)
        bf.pack(fill="x")
        self.brain_canvas = tk.Canvas(bf, width=90, height=90,
                                      bg=c["surf"], highlightthickness=0)
        self.brain_canvas.pack()
        self._draw_brain_orb("idle")
        self.brain_status_var = tk.StringVar(value="● HAZIR")
        self.brain_status_lbl = tk.Label(bf, textvariable=self.brain_status_var,
                                          bg=c["surf"], fg=c["muted"],
                                          font=("Courier New", 9))
        self.brain_status_lbl.pack()

        # ══════════════════════════════════════
        #  SESLİ SOHBET — BUTON (daima görünür)
        # ══════════════════════════════════════
        vc = tk.Frame(panel, bg=c["purple"], pady=0)
        vc.pack(fill="x")

        vc_inner = tk.Frame(vc, bg="#1a0a3a", pady=10, padx=14)
        vc_inner.pack(fill="x")

        self.vc_btn = tk.Button(
            vc_inner,
            text="🎙  SESLİ SOHBET BAŞLAT",
            bg=c["purple"], fg="white",
            font=("Courier New", 11, "bold"),
            bd=0, cursor="hand2",
            padx=18, pady=10,
            activebackground="#6d28d9", activeforeground="white",
            command=self._toggle_voice_conv
        )
        self.vc_btn.pack(side="left")

        vcr = tk.Frame(vc_inner, bg="#1a0a3a")
        vcr.pack(side="left", fill="x", expand=True, padx=14)
        tk.Label(vcr, text="SESLİ SOHBET MODU",
                 bg="#1a0a3a", fg="#a78bfa",
                 font=("Courier New", 9, "bold")).pack(anchor="w")
        self.vc_status_var = tk.StringVar(
            value="Butona bas → konuş → NÖRON cevaplar → tekrar dinler.  \"dur\" dersen durur."
        )
        tk.Label(vcr, textvariable=self.vc_status_var,
                 bg="#1a0a3a", fg=c["muted"],
                 font=("Courier New", 8),
                 wraplength=380, justify="left").pack(anchor="w", pady=(2, 0))

        tk.Frame(panel, bg=c["border"], height=1).pack(fill="x")

        # Chat alanı
        self.chat_display = scrolledtext.ScrolledText(
            panel, wrap="word", bg=c["surf2"], fg=c["text"],
            font=("Segoe UI", 10), bd=0, relief="flat",
            padx=14, pady=10, state="disabled",
            insertbackground=c["accent"], selectbackground=c["border"]
        )
        self.chat_display.pack(fill="both", expand=True)
        self.chat_display.tag_configure("user_name", foreground=c["accent"],
                                         font=("Courier New", 8, "bold"))
        self.chat_display.tag_configure("ai_name",   foreground=c["purple"],
                                         font=("Courier New", 8, "bold"))
        self.chat_display.tag_configure("user_msg",  foreground=c["text"],
                                         font=("Segoe UI", 10),
                                         lmargin1=20, lmargin2=20)
        self.chat_display.tag_configure("ai_msg",    foreground="#c4d4e8",
                                         font=("Segoe UI", 10),
                                         lmargin1=20, lmargin2=20)
        self.chat_display.tag_configure("thinking",  foreground=c["muted"],
                                         font=("Courier New", 9, "italic"))
        self.chat_display.tag_configure("time",      foreground=c["muted"],
                                         font=("Courier New", 7))
        self.chat_display.tag_configure("sep",       foreground=c["border"])
        self.chat_display.tag_configure("system",    foreground=c["green"],
                                         font=("Courier New", 9, "italic"))

        tk.Frame(panel, bg=c["border"], height=1).pack(fill="x")

        # Metin giriş
        inf = tk.Frame(panel, bg=c["surf"], pady=8, padx=12)
        inf.pack(fill="x")
        self.text_input = tk.Entry(
            inf, bg=c["surf2"], fg=c["muted"],
            insertbackground=c["accent"], font=("Segoe UI", 11),
            bd=0, relief="flat",
            highlightbackground=c["border"], highlightthickness=1
        )
        self.text_input.pack(side="left", fill="x", expand=True, ipady=8, padx=(0, 8))
        self.text_input.insert(0, "Bir şey yaz...")
        self.text_input.bind("<Return>",   lambda e: self._send_text())
        self.text_input.bind("<FocusIn>",  self._entry_focus_in)
        self.text_input.bind("<FocusOut>", self._entry_focus_out)

        tk.Button(inf, text="GÖNDER", bg=c["accent"], fg=c["bg"],
                  font=("Courier New", 9, "bold"), bd=0, cursor="hand2",
                  padx=12, pady=8,
                  command=self._send_text).pack(side="left", padx=(0, 6))

        self.mic_btn = tk.Button(
            inf, text="🎤", bg=c["surf2"], fg=c["text"],
            font=("Segoe UI", 13), bd=0, cursor="hand2",
            padx=10, pady=6, command=self._toggle_mic
        )
        self.mic_btn.pack(side="left")

        tk.Frame(panel, bg=c["border"], height=1).pack(fill="x")

        # Yardımcı butonlar
        btnf = tk.Frame(panel, bg=c["surf"], pady=8, padx=12)
        btnf.pack(fill="x")
        tk.Button(btnf, text="🔊 SESLİ CEVAP", bg=c["surf2"], fg=c["text"],
                  font=("Courier New", 8, "bold"), bd=0, cursor="hand2",
                  padx=8, pady=6,
                  command=self._ask_brain_speak).pack(side="left", padx=(0, 5))
        tk.Button(btnf, text="💡 SERBEST DÜŞÜN", bg=c["surf2"], fg=c["text"],
                  font=("Courier New", 8, "bold"), bd=0, cursor="hand2",
                  padx=8, pady=6,
                  command=self._free_think).pack(side="left", padx=(0, 5))
        tk.Button(btnf, text="🔗 BAĞLANTI HARİTASI", bg=c["surf2"], fg=c["text"],
                  font=("Courier New", 8, "bold"), bd=0, cursor="hand2",
                  padx=8, pady=6,
                  command=self._show_connections).pack(side="left")

    # ──────────────────────────────────────────
    #  ÖĞRET PANELİ
    # ──────────────────────────────────────────

    def _build_teach_panel(self, parent):
        c = self.C
        panel = tk.Frame(parent, bg=c["surf"],
                         highlightbackground=c["border"], highlightthickness=1)
        panel.pack(fill="x", pady=(0, 8))

        ph = tk.Frame(panel, bg=c["surf2"], pady=8, padx=14)
        ph.pack(fill="x")
        dot = tk.Canvas(ph, width=8, height=8, bg=c["surf2"], highlightthickness=0)
        dot.pack(side="left")
        dot.create_oval(1, 1, 7, 7, fill=c["purple"], outline="")
        tk.Label(ph, text="  BEYNİ ÖĞRET", bg=c["surf2"], fg=c["muted"],
                 font=("Courier New", 9)).pack(side="left")

        inner = tk.Frame(panel, bg=c["surf"], padx=12, pady=10)
        inner.pack(fill="x")

        self.teach_text = tk.Text(
            inner, bg=c["surf2"], fg=c["muted"],
            insertbackground=c["accent"], font=("Segoe UI", 10),
            bd=0, relief="flat",
            highlightbackground=c["border"], highlightthickness=1,
            height=4, wrap="word"
        )
        self.teach_text.pack(fill="x", pady=(0, 8))
        self.teach_text.insert("1.0", "Beyne bir şey öğret...")
        self.teach_text.bind("<FocusIn>",  self._teach_focus_in)
        self.teach_text.bind("<FocusOut>", self._teach_focus_out)

        row = tk.Frame(inner, bg=c["surf"])
        row.pack(fill="x")

        self.tag_entry = tk.Entry(
            row, bg=c["surf2"], fg=c["muted"],
            insertbackground=c["accent"], font=("Courier New", 9),
            bd=0, relief="flat",
            highlightbackground=c["border"], highlightthickness=1
        )
        self.tag_entry.pack(side="left", fill="x", expand=True, ipady=6, padx=(0, 6))
        self.tag_entry.insert(0, "etiket1, etiket2...")
        self.tag_entry.bind("<FocusIn>",  lambda e: self._clear_ph(e, "etiket1, etiket2..."))
        self.tag_entry.bind("<FocusOut>", lambda e: self._restore_ph(e, "etiket1, etiket2..."))

        tk.Button(row, text="ÖĞRET", bg=c["purple"], fg="white",
                  font=("Courier New", 9, "bold"), bd=0, cursor="hand2",
                  padx=12, pady=6,
                  command=self._teach_brain).pack(side="left")

    # ──────────────────────────────────────────
    #  HAFIZA PANELİ
    # ──────────────────────────────────────────

    def _build_memory_panel(self, parent):
        c = self.C
        panel = tk.Frame(parent, bg=c["surf"],
                         highlightbackground=c["border"], highlightthickness=1)
        panel.pack(fill="both", expand=True)

        ph = tk.Frame(panel, bg=c["surf2"], pady=8, padx=14)
        ph.pack(fill="x")
        dot = tk.Canvas(ph, width=8, height=8, bg=c["surf2"], highlightthickness=0)
        dot.pack(side="left")
        dot.create_oval(1, 1, 7, 7, fill=c["green"], outline="")
        tk.Label(ph, text="  HAFIZA", bg=c["surf2"], fg=c["muted"],
                 font=("Courier New", 9)).pack(side="left")
        tk.Button(ph, text="🗑", bg=c["surf2"], fg=c["muted"],
                  font=("Segoe UI", 10), bd=0, cursor="hand2",
                  command=self._clear_memory).pack(side="right")

        sf = tk.Frame(panel, bg=c["surf"], padx=10, pady=6)
        sf.pack(fill="x")
        self.search_var = tk.StringVar()
        self.search_var.trace("w",
            lambda *_: self._refresh_memory(self.search_var.get()))
        tk.Entry(sf, textvariable=self.search_var,
                 bg=c["surf2"], fg=c["text"],
                 insertbackground=c["accent"], font=("Segoe UI", 9),
                 bd=0, relief="flat",
                 highlightbackground=c["border"], highlightthickness=1
                 ).pack(fill="x", ipady=5)

        lf = tk.Frame(panel, bg=c["surf"])
        lf.pack(fill="both", expand=True)
        sb = ttk.Scrollbar(lf, orient="vertical")
        sb.pack(side="right", fill="y")
        self.mem_canvas = tk.Canvas(lf, bg=c["surf"],
                                     highlightthickness=0,
                                     yscrollcommand=sb.set)
        self.mem_canvas.pack(side="left", fill="both", expand=True)
        sb.config(command=self.mem_canvas.yview)
        self.mem_inner = tk.Frame(self.mem_canvas, bg=c["surf"])
        self._mem_win = self.mem_canvas.create_window(
            (0, 0), window=self.mem_inner, anchor="nw")
        self.mem_inner.bind("<Configure>",
            lambda e: self.mem_canvas.configure(
                scrollregion=self.mem_canvas.bbox("all")))
        self.mem_canvas.bind("<Configure>",
            lambda e: self.mem_canvas.itemconfig(self._mem_win, width=e.width))
        self.mem_canvas.bind_all("<MouseWheel>",
            lambda e: self.mem_canvas.yview_scroll(
                int(-1 * (e.delta / 120)), "units"))

    # ──────────────────────────────────────────
    #  BEYİN ANİMASYONU
    # ──────────────────────────────────────────

    def _draw_brain_orb(self, state="idle"):
        c = self.C
        cv = self.brain_canvas
        cv.delete("all")
        col_map = {
            "idle":      (c["accent"],  c["purple"]),
            "listening": (c["danger"],  "#ff6b6b"),
            "thinking":  (c["purple"],  "#a78bfa"),
            "speaking":  (c["green"],   "#6ee7b7"),
            "voice":     (c["purple"],  c["danger"]),
        }
        c1, c2 = col_map.get(state, col_map["idle"])
        cv.create_oval(5, 5, 85, 85, outline=c1, width=1.5)
        cv.create_oval(18, 18, 72, 72, outline=c2, width=1, dash=(4, 3))
        cv.create_oval(38, 38, 52, 52, fill=c1, outline="")
        for x1, y1, x2, y2 in [(45,5,45,18),(45,72,45,85),(5,45,18,45),(72,45,85,45)]:
            cv.create_line(x1, y1, x2, y2, fill=c1, width=1.5)
        for px, py in [(32,26),(58,26),(32,64),(58,64)]:
            cv.create_oval(px-3, py-3, px+3, py+3, fill=c2, outline="")

    def _animate_dot(self):
        try:
            cur = self.dot_canvas.itemcget(self.dot_oval, "fill")
            new = self.C["accent"] if cur == self.C["surf2"] else self.C["surf2"]
            self.dot_canvas.itemconfig(self.dot_oval, fill=new)
            self.root.after(900, self._animate_dot)
        except Exception:
            pass

    def _set_brain_state(self, state):
        c = self.C
        self._draw_brain_orb(state)
        tr_labels = {
            "idle":      ("● HAZIR",      c["muted"]),
            "listening": ("◉ DİNLİYOR",  c["danger"]),
            "thinking":  ("◎ DÜŞÜNÜYOR", c["purple"]),
            "speaking":  ("◈ KONUŞUYOR", c["green"]),
            "voice":     ("🎙 SESLİ MOD", c["purple"]),
        }
        en_labels = {
            "idle":      ("● READY",     c["muted"]),
            "listening": ("◉ LISTENING", c["danger"]),
            "thinking":  ("◎ THINKING",  c["purple"]),
            "speaking":  ("◈ SPEAKING",  c["green"]),
            "voice":     ("🎙 VOICE",    c["purple"]),
        }
        labels = tr_labels if self.lang.get() == "tr" else en_labels
        txt, col = labels.get(state, labels["idle"])
        self.brain_status_var.set(txt)
        self.brain_status_lbl.config(fg=col)

    # ──────────────────────────────────────────
    #  CHAT
    # ──────────────────────────────────────────

    def _append_chat(self, role, text):
        c = self.C
        self.chat_display.config(state="normal")
        ts = datetime.datetime.now().strftime("%H:%M")
        if role == "user":
            lbl = "SEN" if self.lang.get() == "tr" else "YOU"
            self.chat_display.insert("end", f"\n{lbl}  ", "user_name")
            self.chat_display.insert("end", f"[{ts}]\n", "time")
            self.chat_display.insert("end", text + "\n", "user_msg")
        elif role == "ai":
            self.chat_display.insert("end", "\nNÖRON  ", "ai_name")
            self.chat_display.insert("end", f"[{ts}]\n", "time")
            self.chat_display.insert("end", text + "\n", "ai_msg")
        else:
            self.chat_display.insert("end", f"\n{text}\n", "system")
        self.chat_display.insert("end", "─" * 50 + "\n", "sep")
        self.chat_display.config(state="disabled")
        self.chat_display.see("end")
        self.message_count += 1
        self._update_stats()

    def _show_thinking(self):
        lbl = "düşünüyor..." if self.lang.get() == "tr" else "thinking..."
        self.chat_display.config(state="normal")
        self.chat_display.insert("end", f"\nNÖRON  {lbl}\n", "thinking")
        self.chat_display.config(state="disabled")
        self.chat_display.see("end")
        self.is_thinking = True

    def _hide_thinking(self):
        if not self.is_thinking:
            return
        self.chat_display.config(state="normal")
        content = self.chat_display.get("1.0", "end")
        for lbl in ["düşünüyor...", "thinking..."]:
            idx = content.rfind(f"\nNÖRON  {lbl}\n")
            if idx != -1:
                s = f"1.0 + {idx} chars"
                e = f"1.0 + {idx + len(f'NORON  {lbl}') + 2} chars"
                self.chat_display.delete(s, e)
                break
        self.chat_display.config(state="disabled")
        self.is_thinking = False

    def _send_text(self):
        ph = "Bir şey yaz..." if self.lang.get() == "tr" else "Type something..."
        text = self.text_input.get().strip()
        if not text or text == ph:
            return
        self.text_input.delete(0, "end")
        self._process_message(text)

    def _process_message(self, text, auto_speak=False):
        self._append_chat("user", text)
        self._set_brain_state("thinking")
        self._show_thinking()
        self.text_input.config(state="disabled")

        def worker():
            resp = call_claude(text, self.lang.get(), self.api_key, self.conv_history)
            self.conv_history.append({"role": "user", "content": text})
            self.conv_history.append({"role": "assistant", "content": resp})
            self.conv_history = self.conv_history[-30:]
            self.root.after(0, lambda: self._on_response(resp, auto_speak))

        threading.Thread(target=worker, daemon=True).start()

    def _on_response(self, resp, speak):
        self._hide_thinking()
        self._set_brain_state("speaking")
        self._append_chat("ai", resp)
        self.text_input.config(state="normal")
        if speak:
            speak_text(resp, self.lang.get())
        self.root.after(2000, lambda: self._set_brain_state("idle"))

    def _clear_chat(self):
        self.chat_display.config(state="normal")
        self.chat_display.delete("1.0", "end")
        self.chat_display.config(state="disabled")
        self.conv_history = []
        self.message_count = 0
        self._update_stats()

    # ──────────────────────────────────────────
    #  SESLİ SOHBET DÖNGÜSÜ
    # ──────────────────────────────────────────

    def _toggle_voice_conv(self):
        if self.voice_active:
            self._stop_voice_conv()
        else:
            self._start_voice_conv()

    def _start_voice_conv(self):
        c = self.C
        if not SR_OK:
            self._notify("⚠️ SpeechRecognition kurulu değil!\npip install SpeechRecognition pyaudio")
            return
        if not GTTS_OK and not PYTTSX3_OK:
            self._notify("⚠️ TTS kurulu değil!\npip install gtts pygame")
            return

        self.voice_active = True
        self.vc_btn.config(text="⏹  SESLİ SOHBETİ DURDUR", bg=c["danger"])
        self.vc_status_var.set(
            "🔴 Aktif — konuşmaya başla. \"dur\" veya butona basarsan biter."
        )
        self._set_brain_state("voice")

        lang = self.lang.get()
        greeting = ("Sesli sohbet başladı. Seni dinliyorum!" if lang == "tr"
                    else "Voice conversation started. I'm listening!")
        self._append_chat("system", f"🎙 {greeting}")
        speak_text(greeting, lang)

        self.voice_thread = threading.Thread(target=self._voice_loop, daemon=True)
        self.voice_thread.start()

    def _stop_voice_conv(self, from_keyword=False):
        c = self.C
        self.voice_active = False
        self.vc_btn.config(text="🎙  SESLİ SOHBET BAŞLAT", bg=c["purple"])
        self.vc_status_var.set(
            "Butona bas → konuş → NÖRON cevaplar → tekrar dinler. "
            "\"dur\" veya \"stop\" dersen durur."
        )
        self._set_brain_state("idle")

        lang = self.lang.get()
        bye = ("Sesli sohbet bitti. Görüşürüz!" if lang == "tr"
               else "Voice conversation ended. Goodbye!")
        self._append_chat("system", f"🎙 {bye}")
        if not from_keyword:
            speak_text(bye, lang)

    def _voice_loop(self):
        lang = self.lang.get()
        time.sleep(1.2)
        wait_tts_done()

        STOP_KW = {"dur", "durdur", "bitir", "kapat",
                   "stop", "end", "quit", "exit", "goodbye", "bye"}

        while self.voice_active:

            # Dinliyor
            self.root.after(0, lambda: self._set_brain_state("listening"))
            self.root.after(0, lambda: self.vc_status_var.set(
                "🎤 Seni dinliyorum..." if lang == "tr" else "🎤 Listening..."))

            text = listen_speech(lang)

            if not self.voice_active:
                break

            if text is None:
                self.root.after(0, lambda: self.vc_status_var.set(
                    "👂 Duyamadım, tekrar konuş..." if lang == "tr"
                    else "👂 Didn't catch that, try again..."))
                time.sleep(0.4)
                continue

            # Dur komutu
            if any(w in text.lower().split() for w in STOP_KW):
                bye2 = ("Tamam, sesli sohbeti durduruyorum." if lang == "tr"
                        else "Okay, stopping voice conversation.")
                speak_text(bye2, lang)
                wait_tts_done()
                self.root.after(0, lambda: self._stop_voice_conv(from_keyword=True))
                break

            # Kullanıcı mesajını göster
            self.root.after(0, lambda t=text: self._append_chat("user", t))

            # Düşünüyor
            self.root.after(0, lambda: self._set_brain_state("thinking"))
            self.root.after(0, lambda: self.vc_status_var.set(
                "🧠 Düşünüyor..." if lang == "tr" else "🧠 Thinking..."))

            response = call_claude(text, lang, self.api_key, self.conv_history)
            self.conv_history.append({"role": "user", "content": text})
            self.conv_history.append({"role": "assistant", "content": response})
            self.conv_history = self.conv_history[-30:]

            # Cevabı göster
            self.root.after(0, lambda r=response: self._append_chat("ai", r))

            # Konuşuyor
            self.root.after(0, lambda: self._set_brain_state("speaking"))
            self.root.after(0, lambda: self.vc_status_var.set(
                "🔊 NÖRON konuşuyor..." if lang == "tr" else "🔊 NÖRON speaking..."))

            speak_text(response, lang)
            wait_tts_done()
            time.sleep(0.3)

        self.root.after(0, lambda: self._set_brain_state("idle"))

    # ──────────────────────────────────────────
    #  MİKROFON (tek seferlik)
    # ──────────────────────────────────────────

    def _toggle_mic(self):
        if self.voice_active:
            self._notify("⚠️ Önce sesli sohbeti durdur!" if self.lang.get() == "tr"
                         else "⚠️ Stop voice conversation first!")
            return
        if not SR_OK:
            self._notify("⚠️ SpeechRecognition kurulu değil!")
            return
        if self.is_recording:
            return
        self.is_recording = True
        self.mic_btn.config(text="⏹", bg=self.C["danger"])
        self._set_brain_state("listening")
        self._notify("🎤 Dinliyorum..." if self.lang.get() == "tr" else "🎤 Listening...")

        def worker():
            result = listen_speech(self.lang.get())
            self.root.after(0, lambda: self._on_single_speech(result))

        threading.Thread(target=worker, daemon=True).start()

    def _on_single_speech(self, text):
        self.is_recording = False
        self.mic_btn.config(text="🎤", bg=self.C["surf2"])
        self._set_brain_state("idle")
        if text:
            self._process_message(text, auto_speak=True)
        else:
            self._notify("⚠️ Ses anlaşılamadı." if self.lang.get() == "tr"
                         else "⚠️ Couldn't understand.")

    # ──────────────────────────────────────────
    #  BEYİN FONKSİYONLARI
    # ──────────────────────────────────────────

    def _ask_brain_speak(self):
        data = load_memory()
        if not data["nodes"]:
            self._notify("⚠️ Henüz hafıza yok." if self.lang.get() == "tr"
                         else "⚠️ No memories yet.")
            return
        prompt = ("Hafizandaki bilgilerden birini sec, kendi cumlerinle ve yorumunla anlat. "
                  "Farkli bilgiler arasinda baglanti kur."
                  if self.lang.get() == "tr" else
                  "Pick a memory and explain it in your own words. Connect different memories.")
        self._set_brain_state("thinking")
        self._show_thinking()

        def worker():
            resp = call_claude(prompt, self.lang.get(), self.api_key, [])
            self.root.after(0, lambda: (
                self._hide_thinking(),
                self._set_brain_state("speaking"),
                self._append_chat("ai", resp),
                speak_text(resp, self.lang.get()),
                self.root.after(3000, lambda: self._set_brain_state("idle"))
            ))
        threading.Thread(target=worker, daemon=True).start()

    def _free_think(self):
        data = load_memory()
        if not data["nodes"]:
            self._notify("⚠️ Henüz hafıza yok." if self.lang.get() == "tr"
                         else "⚠️ No memories yet.")
            return
        prompt = ("Hafizandaki bilgilere bakarak serbest dusun. Beklenmedik baglantilar kur. "
                  "Yaratici ve ozgun bir yorum cikar."
                  if self.lang.get() == "tr" else
                  "Look at your memories and think freely. Make unexpected connections. "
                  "Come up with a creative interpretation.")
        self._set_brain_state("thinking")
        self._show_thinking()

        def worker():
            resp = call_claude(prompt, self.lang.get(), self.api_key, [])
            self.root.after(0, lambda: (
                self._hide_thinking(),
                self._append_chat("ai", "💡 " + resp),
                self._set_brain_state("idle")
            ))
        threading.Thread(target=worker, daemon=True).start()

    def _show_connections(self):
        data = load_memory()
        nodes = data["nodes"][:14]
        if not nodes:
            self._notify("⚠️ Gösterilecek hafıza yok." if self.lang.get() == "tr"
                         else "⚠️ No memories to display.")
            return
        c = self.C
        win = tk.Toplevel(self.root)
        win.title("Bağlantı Haritası" if self.lang.get() == "tr" else "Connection Map")
        win.geometry("700x500")
        win.configure(bg=c["bg"])
        tk.Label(win, text="BAĞLANTI HARİTASI", bg=c["bg"], fg=c["accent"],
                 font=("Courier New", 12, "bold")).pack(pady=10)
        canvas = tk.Canvas(win, bg=c["surf2"], highlightthickness=0)
        canvas.pack(fill="both", expand=True, padx=16, pady=(0, 16))
        win.update()
        W, H = canvas.winfo_width(), canvas.winfo_height()
        positions = {}
        cx, cy, radius = W // 2, H // 2, min(W, H) * 0.37
        for i, node in enumerate(nodes):
            angle = (i / len(nodes)) * 2 * math.pi - math.pi / 2
            positions[node["id"]] = (
                cx + radius * math.cos(angle),
                cy + radius * math.sin(angle)
            )
        drawn = set()
        for node in nodes:
            for cid in node.get("connections", []):
                key = tuple(sorted([node["id"], cid]))
                if key not in drawn and cid in positions:
                    drawn.add(key)
                    x1, y1 = positions[node["id"]]
                    x2, y2 = positions[cid]
                    canvas.create_line(x1, y1, x2, y2,
                                       fill="#1e3a5f", width=1, dash=(4, 4))
        for node in nodes:
            x, y = positions[node["id"]]
            label = (node["tags"][0] if node["tags"] else node["content"][:12])
            canvas.create_oval(x-7, y-7, x+7, y+7,
                               fill=c["purple"], outline=c["accent"])
            canvas.create_text(x, y+18, text=label, fill=c["text"],
                               font=("Courier New", 7), width=80)

    # ──────────────────────────────────────────
    #  ÖĞRET / HAFIZA
    # ──────────────────────────────────────────

    def _teach_brain(self):
        content = self.teach_text.get("1.0", "end").strip()
        tags_raw = self.tag_entry.get().strip()
        phs = ["Beyne bir şey öğret...", "Teach the brain something..."]
        if not content or content in phs:
            self._notify("⚠️ Önce bir şey yaz!" if self.lang.get() == "tr"
                         else "⚠️ Write something first!")
            return
        ph_tags = ["etiket1, etiket2...", "tag1, tag2..."]
        tags = ([t.strip() for t in tags_raw.split(",") if t.strip()]
                if tags_raw not in ph_tags else [])
        add_memory_node(content, tags)
        self.teach_text.delete("1.0", "end")
        self.tag_entry.delete(0, "end")
        self._notify("✅ Öğrendim! Hafızama kaydettim." if self.lang.get() == "tr"
                     else "✅ Learned! Saved to memory.")
        self._refresh_memory()
        self._update_stats()
        self._set_brain_state("thinking")
        self.root.after(1500, lambda: self._set_brain_state("idle"))

    def _refresh_memory(self, query=""):
        c = self.C
        for w in self.mem_inner.winfo_children():
            w.destroy()
        data = load_memory()
        nodes = search_memory(query, top_k=50) if query else data["nodes"]
        if not nodes:
            tk.Label(self.mem_inner,
                     text=("🔮  Henüz hafıza yok" if self.lang.get() == "tr"
                           else "🔮  No memories yet"),
                     bg=c["surf"], fg=c["muted"],
                     font=("Courier New", 9), pady=20).pack()
            return
        for node in nodes:
            self._render_node(node)
        self._update_stats()

    def _render_node(self, node):
        c = self.C
        card = tk.Frame(self.mem_inner, bg=c["surf2"],
                        highlightbackground=c["purple"], highlightthickness=1,
                        padx=8, pady=8)
        card.pack(fill="x", padx=8, pady=3)
        tk.Frame(card, bg=c["purple"], width=2).pack(side="left", fill="y", padx=(0, 8))
        inner = tk.Frame(card, bg=c["surf2"])
        inner.pack(side="left", fill="both", expand=True)
        short = node["content"][:120] + ("..." if len(node["content"]) > 120 else "")
        tk.Label(inner, text=short, bg=c["surf2"], fg=c["text"],
                 font=("Segoe UI", 9), wraplength=220, justify="left",
                 anchor="w").pack(anchor="w")
        if node["tags"]:
            tf = tk.Frame(inner, bg=c["surf2"])
            tf.pack(anchor="w", pady=(3, 0))
            for tag in node["tags"][:5]:
                tk.Label(tf, text=f" {tag} ", bg="#1e1040", fg="#a78bfa",
                         font=("Courier New", 7)).pack(side="left", padx=1)
        dt = datetime.datetime.fromisoformat(node["timestamp"]).strftime("%d.%m %H:%M")
        conn = len(node.get("connections", []))
        meta = (f"{conn} bağlantı · {dt}" if self.lang.get() == "tr"
                else f"{conn} connections · {dt}")
        tk.Label(inner, text=meta, bg=c["surf2"], fg=c["muted"],
                 font=("Courier New", 7)).pack(anchor="w", pady=(2, 0))
        tk.Button(card, text="×", bg=c["surf2"], fg=c["muted"],
                  font=("Courier New", 11), bd=0, cursor="hand2",
                  command=lambda nid=node["id"]: self._delete_node(nid)
                  ).pack(side="right", anchor="n")

    def _delete_node(self, node_id):
        delete_node(node_id)
        self._refresh_memory()
        self._update_stats()
        self._notify("🗑 Hafıza silindi." if self.lang.get() == "tr"
                     else "🗑 Memory deleted.")

    def _clear_memory(self):
        if messagebox.askyesno("Onayla",
            "Tüm hafızayı silmek istiyor musun?" if self.lang.get() == "tr"
            else "Delete all memory?"):
            clear_all_memory()
            self._refresh_memory()
            self._update_stats()
            self._notify("🗑 Tüm hafıza silindi." if self.lang.get() == "tr"
                         else "🗑 All memory cleared.")

    # ──────────────────────────────────────────
    #  AYARLAR
    # ──────────────────────────────────────────

    def _open_settings(self):
        c = self.C
        win = tk.Toplevel(self.root)
        win.title("Ayarlar" if self.lang.get() == "tr" else "Settings")
        win.geometry("440x360")
        win.configure(bg=c["bg"])
        win.resizable(False, False)
        tk.Label(win, text="AYARLAR", bg=c["bg"], fg=c["accent"],
                 font=("Courier New", 14, "bold")).pack(pady=16)
        frame = tk.Frame(win, bg=c["bg"])
        frame.pack(fill="x", padx=24)
        tk.Label(frame, text="Anthropic API Anahtarı:", bg=c["bg"], fg=c["muted"],
                 font=("Courier New", 9)).pack(anchor="w")
        api_e = tk.Entry(frame, show="*", bg=c["surf2"], fg=c["text"],
                          insertbackground=c["accent"], font=("Courier New", 10),
                          bd=0, relief="flat",
                          highlightbackground=c["border"], highlightthickness=1)
        api_e.pack(fill="x", ipady=8, pady=(4, 16))
        api_e.insert(0, self.api_key)
        tk.Label(frame, text="Paket Durumu:", bg=c["bg"], fg=c["muted"],
                 font=("Courier New", 9, "bold")).pack(anchor="w", pady=(0, 4))
        for pkg, ok in [("anthropic", ANTHROPIC_OK), ("SpeechRecognition", SR_OK),
                         ("pyttsx3", PYTTSX3_OK), ("gTTS + pygame", GTTS_OK)]:
            col = c["green"] if ok else c["danger"]
            sym = "✓" if ok else "✗"
            tk.Label(frame, text=f"  {sym}  {pkg}", bg=c["bg"], fg=col,
                     font=("Courier New", 9)).pack(anchor="w")

        def save():
            self.api_key = api_e.get().strip()
            self._notify("✅ Kaydedildi." if self.lang.get() == "tr" else "✅ Saved.")
            win.destroy()

        tk.Button(win, text="KAYDET" if self.lang.get() == "tr" else "SAVE",
                  bg=c["accent"], fg=c["bg"],
                  font=("Courier New", 9, "bold"), bd=0, cursor="hand2",
                  padx=20, pady=8, command=save).pack(pady=16)

    # ──────────────────────────────────────────
    #  YARDIMCILAR
    # ──────────────────────────────────────────

    def _welcome_message(self):
        data = load_memory()
        lang = self.lang.get()
        if data["nodes"]:
            msg = (f"Tekrar hoş geldin! Hafızamda {len(data['nodes'])} bilgi var. "
                   "Seninle konuşmaya hazırım."
                   if lang == "tr" else
                   f"Welcome back! I have {len(data['nodes'])} memories. Ready to talk!")
        else:
            msg = ("Merhaba! Ben NÖRON. Sana öğretilen her şeyi hatırlarım ve "
                   "kendi cümlelerimle yorumlarım. Sağdaki panelden bana bir şeyler öğret!"
                   if lang == "tr" else
                   "Hello! I'm NÖRON. I remember everything you teach me. "
                   "Teach me something from the right panel!")
        self._append_chat("ai", msg)

    def _set_lang(self, lang):
        self.lang.set(lang)
        c = self.C
        if lang == "tr":
            self.btn_tr.config(bg=c["accent"], fg=c["bg"])
            self.btn_en.config(bg=c["surf2"],  fg=c["muted"])
        else:
            self.btn_en.config(bg=c["accent"], fg=c["bg"])
            self.btn_tr.config(bg=c["surf2"],  fg=c["muted"])
        self._refresh_memory()

    def _update_stats(self):
        data = load_memory()
        nodes = data["nodes"]
        conns = sum(len(n.get("connections", [])) for n in nodes) // 2
        tags  = get_all_tags()
        self.stat_labels["stat_mem"].config(text=str(len(nodes)))
        self.stat_labels["stat_conn"].config(text=str(conns))
        self.stat_labels["stat_msg"].config(text=str(self.message_count))
        self.stat_labels["stat_topics"].config(text=str(len(tags)))

    def _notify(self, msg):
        c = self.C
        n = tk.Label(self.root, text=msg, bg=c["surf2"], fg=c["green"],
                     font=("Courier New", 9), padx=14, pady=8,
                     highlightbackground=c["green"], highlightthickness=1,
                     justify="left")
        n.place(relx=1.0, rely=1.0, anchor="se", x=-16, y=-16)
        self.root.after(3500, n.destroy)

    def _entry_focus_in(self, _):
        ph = "Bir şey yaz..." if self.lang.get() == "tr" else "Type something..."
        if self.text_input.get() == ph:
            self.text_input.delete(0, "end")
            self.text_input.config(fg=self.C["text"])

    def _entry_focus_out(self, _):
        ph = "Bir şey yaz..." if self.lang.get() == "tr" else "Type something..."
        if not self.text_input.get():
            self.text_input.insert(0, ph)
            self.text_input.config(fg=self.C["muted"])

    def _teach_focus_in(self, _):
        phs = ["Beyne bir şey öğret...", "Teach the brain something..."]
        if self.teach_text.get("1.0", "end").strip() in phs:
            self.teach_text.delete("1.0", "end")
            self.teach_text.config(fg=self.C["text"])

    def _teach_focus_out(self, _):
        if not self.teach_text.get("1.0", "end").strip():
            ph = ("Beyne bir şey öğret..." if self.lang.get() == "tr"
                  else "Teach the brain something...")
            self.teach_text.insert("1.0", ph)
            self.teach_text.config(fg=self.C["muted"])

    def _clear_ph(self, event, ph):
        if event.widget.get() == ph:
            event.widget.delete(0, "end")
            event.widget.config(fg=self.C["text"])

    def _restore_ph(self, event, ph):
        if not event.widget.get():
            event.widget.insert(0, ph)
            event.widget.config(fg=self.C["muted"])

    def _on_close(self):
        if messagebox.askokcancel(
            "Çıkış" if self.lang.get() == "tr" else "Quit",
            "NÖRON'u kapatmak istiyor musun?" if self.lang.get() == "tr"
            else "Do you want to close NÖRON?"
        ):
            self.voice_active = False
            try:
                if GTTS_OK:
                    pygame.mixer.quit()
            except Exception:
                pass
            self.root.destroy()

    def run(self):
        self.root.mainloop()


# ════════════════════════════════════════════════════════════════════
#  GİRİŞ NOKTASI
# ════════════════════════════════════════════════════════════════════

def check_dependencies():
    warnings = []
    if not ANTHROPIC_OK:
        warnings.append("anthropic         →  pip install anthropic")
    if not SR_OK:
        warnings.append("SpeechRecognition →  pip install SpeechRecognition pyaudio")
    if not PYTTSX3_OK and not GTTS_OK:
        warnings.append("TTS yok           →  pip install gtts pygame  (veya pyttsx3)")
    if warnings:
        print("\n" + "═" * 58)
        print("  NÖRON — Eksik Paketler")
        print("═" * 58)
        for w in warnings:
            print(f"  ⚠  {w}")
        print("═" * 58 + "\n")


if __name__ == "__main__":
    check_dependencies()
    print("NÖRON baslatiliyor...")
    app = NeuronApp()
    app.run()