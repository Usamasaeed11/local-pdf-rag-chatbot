"""Look and feel of the chat page (CSS and small HTML pieces)."""
from __future__ import annotations

import html
from pathlib import Path

LOGO_PATH = Path(__file__).resolve().parent.parent / "static" / "logo.svg"

CSS = """
<style>
:root {
  --bg: #070a14;
  --accent: #8b5cf6;
  --accent-2: #6366f1;
  --accent-3: #22d3ee;
  --card: rgba(255,255,255,0.05);
  --card-strong: rgba(255,255,255,0.08);
  --border: rgba(255,255,255,0.11);
  --muted: #9aa4bb;
  --text: #e9ecf6;
}
html, body, [class*="css"], .stApp {
  font-family: "Inter", "Segoe UI", system-ui, -apple-system, "Helvetica Neue", Arial, sans-serif;
}

/* ---------- animated aurora background ---------- */
.stApp { background: var(--bg); color: var(--text); }
.stApp::before, .stApp::after, [data-testid="stAppViewContainer"]::before {
  content: ""; position: fixed; z-index: 0; pointer-events: none; border-radius: 50%;
  filter: blur(90px); opacity: .5; will-change: transform;
}
.stApp::before {
  width: 560px; height: 560px; left: -160px; top: -180px;
  background: radial-gradient(circle, #6366f1 0%, transparent 65%);
  animation: drift-a 20s ease-in-out infinite alternate;
}
.stApp::after {
  width: 620px; height: 620px; right: -200px; top: 18%;
  background: radial-gradient(circle, #a855f7 0%, transparent 65%);
  animation: drift-b 24s ease-in-out infinite alternate;
}
[data-testid="stAppViewContainer"]::before {
  width: 460px; height: 460px; left: 28%; bottom: -220px; opacity: .32;
  background: radial-gradient(circle, #22d3ee 0%, transparent 65%);
  animation: drift-a 26s ease-in-out infinite alternate-reverse;
}
@keyframes drift-a { from { transform: translate(0, 0) scale(1); } to { transform: translate(90px, 70px) scale(1.15); } }
@keyframes drift-b { from { transform: translate(0, 0) scale(1.1); } to { transform: translate(-100px, 60px) scale(.95); } }

#MainMenu, footer, [data-testid="stDecoration"], [data-testid="stStatusWidget"],
[data-testid="stSidebar"], [data-testid="collapsedControl"], [data-testid="stSidebarCollapsedControl"],
[data-testid="stToolbar"] { display: none !important; }
header[data-testid="stHeader"] { background: transparent; }
[data-testid="stMain"], [data-testid="stMainBlockContainer"] { position: relative; z-index: 1; }
.block-container { max-width: 840px; padding-top: 1.6rem; padding-bottom: 9rem; }

/* thin scrollbar */
* { scrollbar-width: thin; scrollbar-color: rgba(139,92,246,.45) transparent; }
::-webkit-scrollbar { width: 8px; }
::-webkit-scrollbar-thumb { background: rgba(139,92,246,.4); border-radius: 8px; }

/* ---------- welcome hero ---------- */
.hero-wrap { text-align: center; margin: 3.2rem 0 1.4rem; }
.hero-logo { position: relative; width: 92px; height: 92px; margin: 0 auto 1.1rem; }
.hero-logo svg { position: relative; z-index: 2; width: 100%; height: 100%; filter: drop-shadow(0 10px 30px rgba(99,102,241,.6)); }
.hero-logo .ring {
  position: absolute; inset: -10px; z-index: 1; border-radius: 30px;
  border: 2px solid rgba(139,92,246,.55); animation: ring 2.8s ease-out infinite;
}
.hero-logo .ring.two { animation-delay: 1.4s; }
@keyframes ring { 0% { transform: scale(.92); opacity: .9; } 100% { transform: scale(1.35); opacity: 0; } }
.hero-title {
  margin: 0; font-size: 2.5rem; font-weight: 800; letter-spacing: -0.03em; line-height: 1.1;
  background: linear-gradient(90deg, #ffffff, #c4b5fd, #67e8f9, #ffffff); background-size: 250% 100%;
  -webkit-background-clip: text; background-clip: text; color: transparent;
  animation: shimmer 7s linear infinite;
}
@keyframes shimmer { from { background-position: 0% 0; } to { background-position: 250% 0; } }
.hero-sub { margin: .7rem auto 0; max-width: 34rem; color: var(--muted); font-size: 1.05rem; line-height: 1.55; }
.welcome-ask { text-align: center; font-size: 1.25rem; font-weight: 600; margin: 1.8rem 0 1rem; letter-spacing: -0.01em; }

.chips { display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; margin: 0.6rem 0 0; }
.chip {
  background: var(--card); border: 1px solid var(--border); border-radius: 16px; padding: 14px 16px;
  backdrop-filter: blur(10px); transition: transform .18s ease, border-color .18s ease, background .18s ease;
}
.chip:hover { transform: translateY(-3px); border-color: rgba(139,92,246,.6); background: var(--card-strong); }
.chip b { display: block; font-size: .95rem; margin-bottom: 4px;
  background: linear-gradient(90deg, #c4b5fd, #67e8f9); -webkit-background-clip: text; background-clip: text; color: transparent; }
.chip span { color: var(--muted); font-size: .85rem; line-height: 1.45; }

/* ---------- compact header (during a conversation) ---------- */
.topbar { display: flex; align-items: center; gap: 14px; }
.topbar .logo { width: 44px; height: 44px; flex: none; filter: drop-shadow(0 6px 18px rgba(99,102,241,.55)); }
.topbar .logo svg { width: 100%; height: 100%; }
.topbar h1 {
  margin: 0; padding: 0; font-size: 1.35rem; font-weight: 750; letter-spacing: -0.02em;
  background: linear-gradient(90deg, #fff, #c4b5fd); -webkit-background-clip: text; background-clip: text; color: transparent;
}
.topbar p { margin: 1px 0 0; color: var(--muted); font-size: .85rem; }

/* ---------- optional example questions and other buttons ---------- */
.stButton > button {
  width: 100%; border-radius: 14px; border: 1px solid var(--border); background: var(--card);
  color: var(--text); font-weight: 500; transition: all .16s ease; padding: .6rem 1rem;
}
.stButton > button:hover { border-color: var(--accent); background: rgba(139,92,246,.14); color: #fff; transform: translateY(-1px); }
.stButton > button:focus:not(:active) { border-color: var(--accent); color: #fff; box-shadow: 0 0 0 3px rgba(139,92,246,.28); }

/* ---------- chat messages ---------- */
[data-testid="stChatMessage"] {
  background: var(--card); border: 1px solid var(--border); border-radius: 20px;
  padding: 1rem 1.2rem; margin-bottom: .9rem; backdrop-filter: blur(10px);
  margin-right: 6%;
}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
  margin-right: 0; margin-left: 14%;
  background: linear-gradient(135deg, rgba(99,102,241,.30), rgba(168,85,247,.22));
  border-color: rgba(139,92,246,.45);
}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"]) {
  border-left: 3px solid rgba(139,92,246,.85);
}
[data-testid="stChatMessageAvatarUser"], [data-testid="stChatMessageAvatarAssistant"] {
  background: linear-gradient(135deg, #6366f1, #a855f7) !important; color: #fff !important; border-radius: 12px !important;
}
[data-testid="stChatMessage"] p { line-height: 1.7; }
[data-testid="stChatMessage"] code { background: rgba(255,255,255,.09); border-radius: 6px; padding: 1px 6px; }

/* ---------- input ---------- */
[data-testid="stBottom"], [data-testid="stBottom"] > div { background: transparent !important; }
[data-testid="stBottom"] { background: linear-gradient(to top, rgba(7,10,20,.96) 55%, rgba(7,10,20,0)) !important; padding-top: 1.2rem; }
[data-testid="stChatInput"] {
  border-radius: 999px; border: 1px solid var(--border); background: rgba(19,26,43,.78);
  backdrop-filter: blur(14px); transition: border-color .16s ease, box-shadow .16s ease;
}
[data-testid="stChatInput"]:focus-within { border-color: var(--accent); box-shadow: 0 0 0 4px rgba(139,92,246,.22), 0 10px 40px rgba(99,102,241,.25); }
[data-testid="stChatInputSubmitButton"] { background: linear-gradient(135deg, #6366f1, #a855f7) !important; color: #fff !important; border-radius: 999px !important; }
[data-testid="stChatInputSubmitButton"]:hover { filter: brightness(1.12); }

/* ---------- sources ---------- */
[data-testid="stExpander"] { border: 1px solid var(--border); border-radius: 14px; background: rgba(255,255,255,.03); margin-top: .5rem; }
[data-testid="stExpander"] summary { color: var(--muted); font-size: .88rem; }
.source-line { color: #cdd3e4; font-size: .9rem; margin: .2rem 0; }
.source-line b { color: #fff; }
.source-line .num { display: inline-block; min-width: 1.5rem; text-align: center; margin-right: 6px; border-radius: 8px;
  background: rgba(139,92,246,.25); color: #ddd6fe; font-weight: 600; font-size: .8rem; padding: 1px 4px; }

/* ---------- states ---------- */
.notice { border: 1px solid rgba(139,92,246,.4); background: var(--card); border-radius: 18px; padding: 1.2rem 1.4rem; margin: 1.4rem 0; color: #e4e8f5; backdrop-filter: blur(10px); }
.muted { color: var(--muted); font-size: .8rem; text-align: center; margin-top: 1rem; }
.no-result { color: #cbd1e2; }
.stopped-note { color: #fda4af; font-size: .82rem; margin-top: .5rem; }
.queued { display: inline-flex; align-items: center; gap: 10px; color: #c4b5fd; font-size: .92rem; }
.queued::before { content: ""; width: 9px; height: 9px; border-radius: 50%; background: #a78bfa; animation: pulse 1.4s ease-in-out infinite; }
@keyframes pulse { 0%, 100% { transform: scale(.7); opacity: .5; } 50% { transform: scale(1.15); opacity: 1; } }

.thinking { display: inline-flex; align-items: center; gap: 12px; }
.dots { display: inline-flex; gap: 6px; }
.dots i { width: 8px; height: 8px; border-radius: 50%; background: linear-gradient(135deg, #8b5cf6, #22d3ee); opacity: .35; animation: blink 1.2s infinite ease-in-out; }
.dots i:nth-child(2) { animation-delay: .2s; } .dots i:nth-child(3) { animation-delay: .4s; }
@keyframes blink { 0%, 80%, 100% { opacity: .25; transform: translateY(0); } 40% { opacity: 1; transform: translateY(-4px); } }
.thinking .label {
  font-size: .92rem; background: linear-gradient(90deg, #7c86a2 20%, #ffffff 50%, #7c86a2 80%); background-size: 220% 100%;
  -webkit-background-clip: text; background-clip: text; color: transparent; animation: shimmer 2s linear infinite;
}

@media (max-width: 700px) {
  .block-container { padding-left: 1rem; padding-right: 1rem; }
  .hero-title { font-size: 1.9rem; }
  .chips { grid-template-columns: 1fr; }
  [data-testid="stChatMessage"], [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) { margin-left: 0; margin-right: 0; }
}
@media (prefers-reduced-motion: reduce) { *, *::before, *::after { animation: none !important; transition: none !important; } }
</style>
"""


def logo_svg() -> str:
    try:
        return LOGO_PATH.read_text(encoding="utf-8")
    except OSError:
        return ""


def hero_html(title: str, tagline: str) -> str:
    return (
        '<div class="hero-wrap">'
        f'<div class="hero-logo"><span class="ring"></span><span class="ring two"></span>{logo_svg()}</div>'
        f'<h1 class="hero-title">{html.escape(title)}</h1>'
        f'<p class="hero-sub">{html.escape(tagline)}</p>'
        "</div>"
    )


FEATURE_CHIPS_HTML = (
    '<div class="chips">'
    '<div class="chip"><b>Grounded answers</b><span>Replies come from your documents and show the source and page.</span></div>'
    '<div class="chip"><b>Private</b><span>It runs on this computer with Ollama. Nothing is sent to a cloud service.</span></div>'
    '<div class="chip"><b>Honest</b><span>If the answer is not in the documents, it says so instead of guessing.</span></div>'
    "</div>"
)

WELCOME_ASK_HTML = '<div class="welcome-ask">How can I help you today?</div>'


def header_html(title: str, tagline: str) -> str:
    return (
        f'<div class="topbar"><div class="logo">{logo_svg()}</div>'
        f"<div><h1>{html.escape(title)}</h1><p>{html.escape(tagline)}</p></div></div>"
    )


def notice_html(message: str) -> str:
    return f'<div class="notice">{html.escape(message)}</div>'


def thinking_html(label: str) -> str:
    return f'<div class="thinking"><span class="dots"><i></i><i></i><i></i></span><span class="label">{html.escape(label)}</span></div>'


def queued_html(ahead: int) -> str:
    text = "Waiting for its turn (next up)" if ahead <= 1 else f"Waiting for its turn ({ahead} questions ahead)"
    return f'<div class="queued">{text}</div>'


def stopped_html() -> str:
    return '<div class="stopped-note">Stopped</div>'
