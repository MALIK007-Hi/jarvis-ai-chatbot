import asyncio
import json
import os
import re
import time
import urllib.parse
import requests
import gradio as gr
import speech_recognition as sr
import edge_tts
from pypdf import PdfReader

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()
HISTORY_FILE = "chat_history.json"
CURRENT_LANG = {"code": "en", "name": "English", "voice": "en-GB-RyanNeural"}


def load_chat_history():
    if os.path.exists(HISTORY_FILE):
        try:
            with open(HISTORY_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
                if isinstance(data, list):
                    return data
        except Exception:
            pass
    return []


def save_chat_history(history):
    try:
        with open(HISTORY_FILE, "w", encoding="utf-8") as f:
            json.dump(history, f, ensure_ascii=False, indent=2)
    except Exception:
        pass


CHAT_HISTORY = load_chat_history()

NEURAL_VOICES = {
    "english": ("en", "en-GB-RyanNeural"),
    "telugu": ("te", "te-IN-MohanNeural"),
    "hindi": ("hi", "hi-IN-MadhurNeural"),
    "tamil": ("ta", "ta-IN-ValluvarNeural"),
    "kannada": ("kn", "kn-IN-GaganNeural"),
    "malayalam": ("ml", "ml-IN-MidhunNeural"),
    "marathi": ("mr", "mr-IN-ManoharNeural"),
    "bengali": ("bn", "bn-IN-BashkarNeural"),
}

PDF_CACHE = {"path": None, "text": ""}


def detect_language_switch(query):
    lower_q = query.lower()
    for lang_name, (lang_code, voice_id) in NEURAL_VOICES.items():
        if f"in {lang_name}" in lower_q or f"speak {lang_name}" in lower_q:
            CURRENT_LANG.update({"code": lang_code, "name": lang_name.title(), "voice": voice_id})
            return
    if re.search(r"[\u0C00-\u0C7F]", query):
        CURRENT_LANG.update({"code": "te", "name": "Telugu", "voice": "te-IN-MohanNeural"})
    elif re.search(r"[\u0900-\u097F]", query):
        CURRENT_LANG.update({"code": "hi", "name": "Hindi", "voice": "hi-IN-MadhurNeural"})


async def _generate_tts_file(text, voice_id):
    clean = re.sub(r"[*#`>_•-]", " ", text)
    clean = re.sub(r"\s+", " ", clean).strip()[:1200]
    if not clean:
        return None
    out_file = f"reply_{int(time.time() * 1000)}.mp3"
    communicate = edge_tts.Communicate(clean, voice_id, rate="+10%")
    await communicate.save(out_file)
    return out_file


def make_voice_reply(text, voice_override=None):
    voice_id = voice_override or CURRENT_LANG["voice"]
    try:
        return asyncio.run(_generate_tts_file(text, voice_id))
    except Exception:
        return None


def speech_to_text(audio_path):
    if not audio_path or not os.path.exists(audio_path):
        return ""
    recognizer = sr.Recognizer()
    stt_lang = "te-IN" if CURRENT_LANG["code"] == "te" else ("hi-IN" if CURRENT_LANG["code"] == "hi" else "en-IN")
    try:
        with sr.AudioFile(audio_path) as source:
            audio_data = recognizer.record(source)
        return recognizer.recognize_google(audio_data, language=stt_lang).strip()
    except Exception:
        return ""


def get_relevant_pdf_text(file_obj, query):
    if file_obj is None:
        return ""
    path = file_obj if isinstance(file_obj, str) else getattr(file_obj, "name", "")
    if not path:
        return ""
    if PDF_CACHE["path"] != path:
        try:
            if path.lower().endswith(".pdf"):
                reader = PdfReader(path)
                PDF_CACHE["text"] = "\n".join(page.extract_text() or "" for page in reader.pages)
            else:
                with open(path, "r", encoding="utf-8", errors="ignore") as f:
                    PDF_CACHE["text"] = f.read()
            PDF_CACHE["path"] = path
        except Exception:
            return ""
    return PDF_CACHE["text"][:3000]


def ask_ai(full_prompt):
    if not GROQ_API_KEY:
        return "Sir, please add GROQ_API_KEY in Render Environment Variables."
    lang_name = CURRENT_LANG["name"]
    system_prompt = (
        f"You are JARVIS, Malik's personal AI assistant. Respond completely in {lang_name} "
        f"(address him as 'Sir' when speaking English)."
    )
    headers = {"Authorization": f"Bearer {GROQ_API_KEY}"}
    messages = [{"role": "system", "content": system_prompt}]
    for item in CHAT_HISTORY[-8:]:
        messages.append({"role": item["role"], "content": item["content"]})
    messages.append({"role": "user", "content": full_prompt})

    res = requests.post(
        "https://api.groq.com/openai/v1/chat/completions",
        headers=headers,
        json={"model": "openai/gpt-oss-20b", "messages": messages, "max_tokens": 1024},
        timeout=12,
    )
    res.raise_for_status()
    return res.json()["choices"][0]["message"]["content"].strip()


def clean_media_query(text, platform_words):
    cleaned = re.sub(r"^(play|open|search|find)\s+", "", text, flags=re.IGNORECASE)
    for word in platform_words:
        cleaned = re.sub(rf"\b(on|in)?\s*{word}\b", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\bsong\b", "", cleaned, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", cleaned).strip()


def get_top_youtube_url(search_term):
    q = urllib.parse.quote_plus(search_term)
    search_url = f"https://www.youtube.com/results?search_query={q}"
    try:
        yt_html = requests.get(
            search_url,
            headers={"User-Agent": "Mozilla/5.0"},
            timeout=6,
        ).text
        match = re.search(r'"videoId":"([a-zA-Z0-9_-]{11})"', yt_html)
        if match:
            return f"https://www.youtube.com/watch?v={match.group(1)}"
    except Exception:
        pass
    return search_url


def jarvis_turn(voice_audio, text_input, uploaded_file):
    voice_text = speech_to_text(voice_audio)
    user_query = voice_text if voice_text else (text_input or "").strip()
    if not user_query:
        return CHAT_HISTORY, "", None, ""

    detect_language_switch(user_query)
    lower_q = user_query.lower()
    redirect_url = ""

    if "spotify" in lower_q:
        song = clean_media_query(user_query, ["spotify"])
        if song:
            redirect_url = f"https://open.spotify.com/search/{urllib.parse.quote(song)}"
            reply = f"Opening Spotify for {song}, Sir: {redirect_url}"
        else:
            redirect_url = "https://open.spotify.com"
            reply = f"Opening Spotify, Sir: {redirect_url}"
    elif any(w in lower_q for w in ["image", "images", "picture", "photo"]):
        q = urllib.parse.quote_plus(user_query)
        redirect_url = f"https://www.google.com/search?tbm=isch&q={q}"
        reply = f"Opening Google Images, Sir: {redirect_url}"
    elif lower_q.startswith("play ") or "youtube" in lower_q or "you tube" in lower_q:
        song = clean_media_query(user_query, ["youtube", "you tube"])
        search_term = song if song else user_query
        redirect_url = get_top_youtube_url(search_term)
        reply = f"Playing {search_term} on YouTube, Sir: {redirect_url}"
    else:
        pdf_ctx = get_relevant_pdf_text(uploaded_file, user_query)
        prompt = user_query + (f"\n\nPDF Context:\n{pdf_ctx}" if pdf_ctx else "")
        try:
            reply = ask_ai(prompt)
        except Exception as e:
            reply = f"Sir, connection issue: {e}"

    audio_out = make_voice_reply(reply)
    CHAT_HISTORY.append({"role": "user", "content": user_query})
    CHAT_HISTORY.append({"role": "assistant", "content": reply})
    save_chat_history(CHAT_HISTORY)
    trigger_url = f"{redirect_url}#{int(time.time() * 1000)}" if redirect_url else ""
    return CHAT_HISTORY, "", audio_out, trigger_url


def reset_chat():
    global CHAT_HISTORY
    CHAT_HISTORY = []
    save_chat_history(CHAT_HISTORY)
    return [], "", None, ""


with gr.Blocks(title="J.A.R.V.I.S. AI Assistant") as demo:
    gr.Markdown("# J.A.R.V.I.S. — Multilingual Voice & Document AI Assistant")
    open_url = gr.Textbox(visible=False)
    with gr.Row():
        with gr.Column(scale=1):
            voice_in = gr.Audio(sources=["microphone"], type="filepath", label="1. Speak Voice Command")
            text_in = gr.Textbox(label="2. Or Type Message", placeholder="Ask anything...")
            file_in = gr.File(label="3. Upload PDF / TXT [Optional]")
            voice_out = gr.Audio(label="J.A.R.V.I.S. Voice Reply", autoplay=True)
            with gr.Row():
                send_btn = gr.Button("Send", variant="primary")
                clear_btn = gr.Button("New Chat")
        with gr.Column(scale=2):
            chat_ui = gr.Chatbot(value=CHAT_HISTORY, height=520)

    text_in.submit(jarvis_turn, [voice_in, text_in, file_in], [chat_ui, text_in, voice_out, open_url])
    send_btn.click(jarvis_turn, [voice_in, text_in, file_in], [chat_ui, text_in, voice_out, open_url])
    clear_btn.click(reset_chat, None, [chat_ui, text_in, voice_out, open_url])

    open_url.change(
        fn=None,
        inputs=open_url,
        js="(url) => { if (url && url.startsWith('http')) { const clean = url.split('#')[0]; const w = window.open(clean, '_blank'); if (!w) { window.location.href = clean; } } }",
    )

demo.launch(server_name="0.0.0.0", server_port=int(os.getenv("PORT", 7860)))
