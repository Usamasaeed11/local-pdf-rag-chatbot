"""Chat page. Start it with:  python -m streamlit run app/main.py"""
from __future__ import annotations

import logging
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from app.catalog import Database  # noqa: E402
from app.config import get_settings  # noqa: E402
from app.health import check_ollama  # noqa: E402
from app.index import get_collection, open_client  # noqa: E402
from app.jobs import (  # noqa: E402
    DONE,
    ERROR,
    NO_KNOWLEDGE,
    NO_RESULT,
    NOT_READY,
    QUEUED,
    RUNNING,
    SEARCHING,
    STOPPED,
    ChatSession,
    Turn,
)
from app.logging_setup import setup_logging  # noqa: E402
from app.models import warm_up_models  # noqa: E402
from app.rag import NO_RESULT_MESSAGE, clean_answer  # noqa: E402
from app.sync import SyncAborted, needs_sync, sync  # noqa: E402
from app.ui_style import (  # noqa: E402
    CSS,
    FEATURE_CHIPS_HTML,
    WELCOME_ASK_HTML,
    header_html,
    hero_html,
    notice_html,
    queued_html,
    stopped_html,
    thinking_html,
)

settings = get_settings()
setup_logging(settings)
log = logging.getLogger("app.main")

NOT_READY_MESSAGE = "The assistant isn't ready yet. Please try again in a moment."
ERROR_MESSAGE = "Something went wrong on our side. Please try again."
NO_KNOWLEDGE_MESSAGE = "This assistant has no knowledge to share yet. Please check back soon."
USER_AVATAR = ":material/person:"
BOT_AVATAR = ":material/auto_awesome:"

st.set_page_config(
    page_title=settings.app_title,
    page_icon="💬",
    layout="centered",
    initial_sidebar_state="collapsed",
)
st.markdown(CSS, unsafe_allow_html=True)


@st.cache_resource
def runtime():
    """Shared by every browser session: one database, one Chroma client, and the locks."""
    return {
        "db": Database(settings.db_path),
        "client": open_client(settings),
        "lock": threading.Lock(),  # only one session updates the index at a time
        "gate": threading.Lock(),  # only one answer is written at a time (Ollama does one at a time anyway)
        "warm": threading.Event(),
    }


def start_warm_up(rt: dict) -> None:
    """Load the models in the background once, so the first question does not wait for them."""
    if settings.warm_up and not rt["warm"].is_set():
        rt["warm"].set()
        threading.Thread(target=warm_up_models, args=(settings,), name="warm-up", daemon=True).start()


def prepare() -> str:
    """Checks Ollama and brings the index up to date. Details go to the log, not to the page."""
    rt = runtime()
    health = check_ollama(settings)
    if not health.ok:
        log.warning("Not ready: %s", health.detail)
        return "not_ready"

    if needs_sync(settings, rt["db"]):
        with st.spinner("Getting things ready..."):
            with rt["lock"]:
                if needs_sync(settings, rt["db"]):
                    try:
                        report = sync(settings, db=rt["db"], client=rt["client"])
                        log.info("Documents updated: %s", report.summary())
                    except SyncAborted as exc:
                        log.error("Could not update the documents: %s", exc)

    info = rt["db"].get_index_info()
    if info is None:
        return "empty"
    try:
        return "ready" if get_collection(rt["client"], info.collection).count() > 0 else "empty"
    except Exception:  # noqa: BLE001
        log.exception("Could not open the index")
        return "not_ready"


# ----------------------------------------------------------------------------- drawing the conversation
def render_sources(sources: list[dict]) -> None:
    if not (settings.show_sources and sources):
        return
    with st.expander("Sources"):
        for s in sources:
            st.markdown(
                f'<div class="source-line"><span class="num">{s["number"]}</span><b>{s["source"]}</b> &middot; page {s["page"]}</div>',
                unsafe_allow_html=True,
            )


def render_turn(turn: Turn, ahead: int) -> None:
    with st.chat_message("user", avatar=USER_AVATAR):
        st.markdown(turn.question)

    with st.chat_message("assistant", avatar=BOT_AVATAR):
        if turn.status == QUEUED:
            st.markdown(queued_html(ahead), unsafe_allow_html=True)
            return
        if turn.status == RUNNING:
            if turn.text:
                st.markdown(clean_answer(turn.text) + " ▌")
            else:
                label = "Searching the documents..." if turn.phase == SEARCHING else "Writing the answer..."
                st.markdown(thinking_html(label), unsafe_allow_html=True)
            return

        # finished (done or stopped)
        if turn.kind == NO_RESULT:
            st.markdown(f'<span class="no-result">{NO_RESULT_MESSAGE}</span>', unsafe_allow_html=True)
        elif turn.kind == NOT_READY:
            st.markdown(NOT_READY_MESSAGE)
        elif turn.kind == ERROR:
            st.markdown(ERROR_MESSAGE)
        elif turn.kind == NO_KNOWLEDGE:
            st.markdown(NO_KNOWLEDGE_MESSAGE)
        elif turn.text:
            st.markdown(clean_answer(turn.text))
        if turn.status == STOPPED:
            st.markdown(stopped_html(), unsafe_allow_html=True)
        elif turn.status == DONE:
            render_sources(turn.sources)


ACTIVE = (QUEUED, RUNNING)


@st.fragment(run_every=0.5)
def refresh_when_idle(chat: ChatSession) -> None:
    """An invisible helper that redraws the finished conversation.

    When someone presses the Stop button (the send arrow), Streamlit ends the page run and will not let it draw
    anything else. This helper keeps ticking in the browser and, once the answer is over, redraws the page so it
    shows the final state ("Stopped") instead of a half-written answer.
    """
    chat.touch()
    if not chat.busy():
        st.rerun()


def show_conversation(chat: ChatSession) -> None:
    """Draw the conversation. While an answer is being written, keep drawing it until it is finished.

    The page run stays alive for the whole answer. That is what turns the chat box's send arrow into a Stop button
    and locks the text box until the answer is done or stopped.
    """
    chat.touch()
    turns = chat.snapshot()
    split = next((i for i, t in enumerate(turns) if t.status in ACTIVE), len(turns))
    for turn in turns[:split]:
        render_turn(turn, ahead=0)
    if split == len(turns):
        return

    refresh_when_idle(chat)
    slot = st.empty()
    try:
        while True:
            chat.touch()
            tail = chat.snapshot()[split:]
            with slot.container():
                unfinished = 0
                for turn in tail:
                    render_turn(turn, ahead=unfinished)
                    if turn.status in ACTIVE:
                        unfinished += 1
            if not unfinished:
                break
            time.sleep(0.15)
    except BaseException:
        # The Stop button (or a page reload) ends this run with an exception: stop writing the answer too.
        chat.stop()
        raise


def start_example(text: str) -> None:
    st.session_state.pending = text


# ----------------------------------------------------------------------------- the page
st.session_state.setdefault("pending", None)
st.session_state.setdefault("boot", None)

if st.session_state.boot != "ready":
    st.session_state.boot = prepare()
state = st.session_state.boot

if state in ("not_ready", "empty"):
    st.markdown(header_html(settings.app_title, settings.app_tagline), unsafe_allow_html=True)
    st.markdown(notice_html(NOT_READY_MESSAGE if state == "not_ready" else NO_KNOWLEDGE_MESSAGE), unsafe_allow_html=True)
    st.button("Try again" if state == "not_ready" else "Check again", key="retry")  # a click reruns the page
    if state == "empty":
        st.session_state.boot = None
    st.stop()

rt = runtime()
start_warm_up(rt)

chat: ChatSession | None = st.session_state.get("chat")
if chat is None:
    chat = ChatSession(settings, rt["db"], rt["client"], gate=rt["gate"])
    st.session_state.chat = chat
chat.touch()

# While an answer is written the send arrow turns into a Stop button and the text box is locked.
question = st.chat_input("Ask a question...", submit_mode="stop")
if question:
    chat.submit(question)
if st.session_state.pending:
    chat.submit(st.session_state.pending)
    st.session_state.pending = None

turns = chat.snapshot()

if not turns:
    st.markdown(hero_html(settings.app_title, settings.app_tagline), unsafe_allow_html=True)
    st.markdown(FEATURE_CHIPS_HTML, unsafe_allow_html=True)
    st.markdown(WELCOME_ASK_HTML, unsafe_allow_html=True)
    if settings.examples:
        columns = st.columns(2)
        for i, example in enumerate(settings.examples):
            with columns[i % 2]:
                st.button(example, key=f"example_{i}", on_click=start_example, args=(example,))
else:
    left, right = st.columns([5, 1])
    with left:
        st.markdown(header_html(settings.app_title, settings.app_tagline), unsafe_allow_html=True)
    with right:
        st.button("New chat", key="new_chat", on_click=chat.clear)

    show_conversation(chat)
    turns = chat.snapshot()

    st.markdown(
        '<div class="muted">Answers come from the available documents and may contain mistakes.</div>',
        unsafe_allow_html=True,
    )
    if turns and turns[-1].status == DONE and turns[-1].kind == NOT_READY:
        st.session_state.boot = None  # check Ollama again on the next run
