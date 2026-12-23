# Knowledge Assistant: a local PDF chatbot powered by Ollama

Chat with your own PDFs, privately, on your own computer. You put PDFs in a folder, start the app, and ask
questions in a clean chat page. Answers come from your documents and show the file name and page they came from.

Everything runs locally with [Ollama](https://ollama.com) and [Chroma](https://www.trychroma.com) (both open
source). No API key, no account, no cloud.

<!-- Add screenshots here after your first run, for example:
![Welcome page](docs/welcome.png)
![An answer with sources](docs/answer.png)
-->

## What you need

| You need | Which one |
|---|---|
| **Python** | **3.12**, 64-bit. 3.10 and 3.11 should also work. Newer than 3.12 is not tested |
| **Ollama** | The **latest** version, from <https://ollama.com/download> |
| **Chat model** | `qwen3.5:2b` (about 2.7 GB). Fast on a laptop without a graphics card. Bigger choices are listed below |
| **Search model** | `nomic-embed-text` (about 274 MB) |
| **Git** (optional) | Only for `git clone`. You can download a ZIP instead |
| **Free disk space** | About **5 GB**: roughly 3 GB for the two models and about 1 GB for the Python packages (measured on Linux; Windows may differ a little) |
| **Memory** | 8 GB RAM minimum, 16 GB is comfortable. A graphics card is optional but makes answers faster |
| **Internet** | Only for the one-time downloads. After that, everything works offline |

You do **not** need VS Code, an account, an API key or administrator rights. A normal terminal is enough.

**Tested so far:** developed and tested with Python 3.12. The automated tests run on Linux with fake models, so
they do not need Ollama. The Windows and macOS steps below are written carefully but are less tested. If something
does not work for you, please open an Issue (see [Reporting a problem](#reporting-a-problem)).

## Features

- **Folder-based knowledge.** You choose the PDFs by putting them in the `documents/` folder. People who chat
  with the assistant only ask questions; there is no upload box in the chat.
- **Automatic, safe updates.** New PDFs are indexed, changed PDFs are re-indexed, removed PDFs are forgotten,
  unchanged PDFs are skipped. A change of embedding model builds a new index and swaps it in only when it is
  finished, so a failed rebuild never leaves you with a broken index.
- **Handles as many PDFs as you like.** Only what changed is processed. Embedding runs in batches, and there
  are size and page limits so one huge file cannot freeze the app.
- **Clean text in.** Repeated headers, footers and page numbers are removed from PDFs, and words broken across
  lines are joined, so they do not pollute the search.
- **Best passage first.** The closest matches are re-sorted (meaning plus the question's important words), and
  overlapping pieces from the same page are merged into one clean passage.
- **Honest answers.** Weak matches are filtered out by a distance limit. When nothing relevant is found, the
  chat simply says **No result found.**
- **Sources.** A small, collapsed "Sources" line under each answer lists the PDF and page.
- **Modern, polished chat page.** Animated dark theme, glowing logo, chat bubbles, answers that appear word by
  word, mobile friendly. No indexing details, chunk counts or settings are shown to chat users.
- **The send arrow becomes a Stop button.** While an answer is being written, the arrow in the chat box turns into
  a stop button. Press it to end the answer: the part already written stays on the screen, marked "Stopped", and
  the box unlocks so you can ask the next question. The text box is locked while an answer is being written.
- **Quick to respond.** The models stay loaded in memory (30 minutes by default) and are loaded in the background
  when the app starts, so the first question does not wait for them. Every question writes a timing line to the
  log, so you can see where the time goes.
- **Friendly status.** If Ollama is not running or a model is missing, the page says it isn't ready yet. The
  exact reason and the fix go to the terminal and the log file.
- **Private by default.** Chroma's telemetry is switched off, and so is Streamlit's usage tracking. Chat history
  is **off** unless you turn it on.

## How it works

This follows the standard RAG (retrieval-augmented generation) design:

```
PREPARE (once, and again only for PDFs that changed)
  documents/*.pdf -> read text per page -> CLEAN -> split into chunks -> embeddings (Ollama) -> Chroma index

ASK (every question)
  question -> embedding -> closest chunks (Top K candidates) -> drop weak matches -> RERANK -> MERGE
           -> prompt (question + passages) -> chat model (Ollama) -> answer + sources
```

| Step | What the app does |
|---|---|
| External knowledge | PDFs in `documents/` |
| Document preparation | Text is cleaned (headers, footers, page numbers, broken words) and split into overlapping chunks; every chunk keeps its file name and page |
| Embeddings and indexing | `nomic-embed-text` turns each chunk into a vector, stored in Chroma; only changed PDFs are re-processed |
| User query processing | The question (plus the previous question for short follow-ups) is embedded with the same model |
| Retrieval | Chroma returns the closest chunks; three times `TOP_K` candidates are fetched, and matches beyond `MAX_DISTANCE` are dropped |
| Reranking | Candidates are re-sorted by meaning plus how many of the question's important words they contain, then cut to `TOP_K` |
| Aggregation | Overlapping chunks from the same page are merged and duplicates removed |
| Augmented generation | Question and passages go into one prompt (passages are treated as reference text, not instructions) |
| Output | A streamed answer with a Sources line, or **No result found.** |

Each answer is written by a background worker while the page shows it live, so pressing Stop takes effect
at once, even while the model is still reading your question.

The PDFs are the source of truth. The index in `chroma_db/` is generated from them and can be deleted and
rebuilt at any time.

## Commands, part by part

Each part below is separate: one purpose, its command, what you should see, and what to do if you see an error.
Run them in order, one part at a time, from inside the project folder, and wait for each command to finish.
Parts 1 to 4 and Part 6 are done once. Parts 5, 7 and 8 are what you run every time you open a new terminal:
activate, check, start.

**Windows:** use PowerShell (normal, not "as administrator"). **macOS / Linux:** use the Terminal.
Parts 1 to 3 only check what you already have, so nothing is installed unless a check shows an error.

### Part 1: Check Python

**Windows**

```powershell
py -3.12 --version
```

**macOS / Linux**

```bash
python3 --version
```

You should see `Python 3.12.x` (3.10 or 3.11 is also fine).

If you see an error, install Python, then close the terminal, open a new one in the project folder, and run this
part again:

- **Windows:** `winget install --id Python.Python.3.12 -e` (or download it from <https://www.python.org/downloads/>
  and tick "Add Python to PATH")
- **macOS / Linux:** see [Setup, step 1](#1-python)

### Part 2: Check Ollama

```
ollama --version
```

You should see a version number.

If you see an error, install Ollama, then close the terminal, open a new one, and run this part again:

- **Windows:** `winget install --id Ollama.Ollama -e` (or download it from <https://ollama.com/download>)
- **macOS / Linux:** see [Setup, step 2](#2-ollama)

### Part 3: Check the two models

```
ollama list
```

You should see both `qwen3.5:2b` and `nomic-embed-text` in the list.

Download only the one(s) that are missing:

```
ollama pull qwen3.5:2b
ollama pull nomic-embed-text
```

If `ollama list` says it cannot connect, Ollama is not running. Open the Ollama app, wait a few seconds, and try again.

### Part 4: Create the project's private environment (once)

**Windows**

```powershell
py -3.12 -m venv .venv
```

**macOS / Linux**

```bash
python3 -m venv .venv
```

You should see a new `.venv` folder in the project. It stays on your computer and does not go to GitHub.

If `py -3.12` says Python 3.12 was not found, run `py --list` and use a version from 3.10 to 3.12 instead.

### Part 5: Activate the environment (every new terminal)

Activating tells the terminal to use the project's private Python (the one in `.venv`). After this, the commands in
Parts 6, 7 and 8 work with just `python`.

**Windows (PowerShell)**

```powershell
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux**

```bash
source .venv/bin/activate
```

You should see **`(.venv)`** at the start of the line in your terminal. That means you are inside the environment.

If PowerShell says "running scripts is disabled on this system", allow scripts for this window only (no administrator
needed), then run the activate command again:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

Using Command Prompt (cmd) instead of PowerShell? Activate with `.venv\Scripts\activate.bat`.

Activation lasts only for that one terminal window. Whenever you open a new terminal, go to the project folder and run
this part again. To leave the environment, type `deactivate`.

If you would rather not activate, put `.\.venv\Scripts\python.exe` (Windows) or `.venv/bin/python` (macOS and Linux)
in place of `python` in the commands below.

### Part 6: Install the project's packages (once)

Check that your prompt starts with `(.venv)` first. This downloads about 1 GB and takes a few minutes. The commands
are the same on Windows, macOS and Linux:

```
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

You should see "Successfully installed ..." at the end.

### Part 7: Check that everything is ready (every time)

```
python -m app.health
```

You should see **"OK: everything is ready."** If not, it prints exactly what is missing and the command to fix it.

### Part 8: Start the chatbot and open localhost (every time)

```
python -m streamlit run app/main.py
```

After a few seconds the terminal prints `Local URL: http://localhost:8501`. Open that address in your browser if it
does not open by itself. Leave the terminal open while you use the chatbot. Press **Ctrl+C** in it to stop, and type
`deactivate` if you want to leave the environment.

**Next time:** open a terminal in the project folder, run Part 5 (activate), then Parts 7 and 8.

## Setup

Do these six steps once. Afterwards you only need to activate the environment (the activate line from step 5) and
then [Start the chatbot](#6-check-and-start-the-chatbot). If you only
want the commands, see [Commands, part by part](#commands-part-by-part).

**How it works:** every step starts with a **check** command. If the check shows what the step says it should,
you already have that part and can skip to the next step. Only if the check shows an error, do the install
commands under it.

**How to read the commands:** on **Windows** they are for PowerShell (press the Windows key, type `powershell`,
press Enter; normal, not "as administrator"). On **macOS and Linux** use the Terminal. Where the two differ,
both versions are shown. Run one command at a time and wait for it to finish.

### 1. Python

**Check:**

- **Windows:** `py -3.12 --version`
- **macOS / Linux:** `python3 --version`

You should see `Python 3.12.x` (3.10 or 3.11 is also fine). If so, go to step 2. If you see an error such as
`'py' is not recognized` or `No suitable Python runtime found`, install Python:

- **Windows:** either download the 64-bit installer for **Python 3.12** from <https://www.python.org/downloads/>
  and tick **"Add Python to PATH"** on the first screen of the installer, or run
  `winget install --id Python.Python.3.12 -e`
- **macOS:** use the installer from the same website (or `brew install python@3.12`).
- **Linux:** use your package manager, for example `sudo apt install python3 python3-venv python3-pip`.

After installing, **close the terminal, open a new one**, and run the check again.

Several Python versions installed? That is fine, as long as you create the project's environment with the
right one (step 5 does that with `py -3.12`). To see them all on Windows, run `py --list`. Extra versions can be
removed in **Settings > Apps > Installed apps**.

### 2. Ollama

Ollama is the program that runs the AI models on your computer.

**Check:**

```
ollama --version
```

If it prints a version number, go to step 3. If you see an error such as `'ollama' is not recognized`, install it:

- **Windows:** download the installer from <https://ollama.com/download> and run it, or in PowerShell run
  `winget install --id Ollama.Ollama -e`. Afterwards Ollama runs in the background (look for its icon near the clock).
- **macOS:** download the app from <https://ollama.com/download> and open it.
- **Linux:** run `curl -fsSL https://ollama.com/install.sh | sh`

After installing, **close the terminal, open a new one**, and run the check again.

**Which version?** Always the **latest**. New models need a recent Ollama, and there is no special number to look
for. If a download later says a model "requires a newer version", update Ollama and try again (on Windows:
`winget upgrade --id Ollama.Ollama -e`, or install the newest installer over the old one).

### 3. The two models

**Check:**

```
ollama list
```

Look in the list for both `qwen3.5:2b` and `nomic-embed-text`. If both are there, go to step 4. Download only
the one(s) that are missing:

```
ollama pull qwen3.5:2b
ollama pull nomic-embed-text
```

If a download stops halfway, run the same command again and it resumes. If `ollama list` says it cannot
connect, Ollama is not running: open the **Ollama** app from the Start menu (macOS: from Applications; Linux:
run `ollama serve` in another terminal), wait a few seconds and try again.

(`ollama ps` shows what is loaded in memory right now; an empty list is normal until you ask a question.)

**Which chat model?** `nomic-embed-text` (274 MB) is always needed for searching. For the chat model:

| Your computer | Pick | Notes |
|---|---|---|
| 4 to 8 GB RAM, or you want the fastest answers | `qwen3.5:0.8b` | About 1.3 GB. Very fast, basic answers |
| 8 GB RAM or more, no graphics card (default) | `qwen3.5:2b` | About 2.7 GB. Fast, a good everyday balance |
| 8 to 16 GB RAM and you want better answers | `qwen3.5:4b` | About 3.3 GB. Better answers, slower on a CPU |
| 16 GB RAM and a graphics card | `qwen3.5:9b` | About 6.6 GB. Better answers again |

No graphics card? Everything still works on the CPU, but answers come out more slowly. If you choose a model
other than `qwen3.5:2b`, put its name in `.env` as `OLLAMA_LLM_MODEL` (see [Settings](#settings)). More options:
[Choosing a chat model](#choosing-a-chat-model).

### 4. The project files

You can get the files with Git or as a ZIP.

**Option A: with Git.** On this repository page click the green **Code** button and copy the address shown
under **HTTPS**. Then check that Git is installed:

```
git --version
```

If it prints a version, run this, pasting your copied address after `git clone`:

```
git clone PASTE-THE-ADDRESS-HERE
```

Then go into the new folder with `cd` followed by its name (it is named after the repository). If `git --version`
shows an error, install Git (Windows: `winget install --id Git.Git -e` or download it from
<https://git-scm.com/downloads>; macOS: running `git --version` offers to install Apple's command line tools,
accept; Linux: `sudo apt install git`), then close and reopen the terminal, or use Option B.

**Option B: without Git (Download ZIP).** On this repository page click **Code > Download ZIP** and unzip it.
On Windows, open the unzipped folder in File Explorer, click the address bar, type `powershell` and press Enter:
a terminal opens in the right folder. (You can also open the folder in VS Code and use its terminal.)

All the following commands are run inside this project folder.

### 5. Create the environment, activate it, and install the packages

This creates a private environment in a folder called `.venv`, so nothing mixes with your other projects. Always use
the name `.venv` (with the dot), on every system, and keep only one such folder. The packages are about 1 GB and take
a few minutes to download.

**Windows (PowerShell)**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If `py -3.12` says Python 3.12 was not found, run `py --list` and use any version from 3.10 to 3.12 instead,
for example `py -3.11`.

> **Note for all later commands.** The activate line puts you inside the environment, and your prompt then starts with
> `(.venv)`. Run that activate line again **in every new terminal** before the commands below, which all use plain
> `python`. If PowerShell says "running scripts is disabled", run
> `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` and then the activate line again. If you would rather not
> activate, write `.\.venv\Scripts\python.exe` (Windows) or `.venv/bin/python` (macOS and Linux) instead of `python`.

### 6. Check and start the chatbot

Make sure the environment is active (your prompt starts with `(.venv)`). First check that Ollama and both models
are ready:

```
python -m app.health
```

It should end with **"OK: everything is ready."** If not, it tells you exactly what is missing.

Then start the chatbot:

```
python -m streamlit run app/main.py
```

After a few seconds the terminal prints `Local URL: http://localhost:8501`. Your browser usually opens it by
itself; if not, copy that address into your browser. Leave the terminal open while you use the chatbot, and press
**Ctrl+C** in it to stop.

**What to expect on the first run**

- The first start reads the demo PDF, which takes a few seconds ("Getting things ready...").
- The app loads both models in the background when it starts, so the first question is usually only a little
  slower. On a computer without a graphics card an answer still takes a while to write. It is not frozen.
- Type a question in the box. Answers appear word by word, with a **Sources** line. To try the demo PDF, ask:
  *What is retrieval-augmented generation?*, *Why would someone run an AI model locally?*,
  *What is an embedding?* or *How should I choose a chunk size?*
  A question the PDFs cannot answer gives **No result found.**
- While an answer is being written, the send arrow is a **Stop** button and the text box is locked. Press the
  arrow to stop the answer, then type your next question.

**Next time:** open a terminal in the project folder, activate the environment again (the activate line from
step 5), then run step 6. Ollama must be running.

## Using your own PDFs

1. Delete `documents/Introduction-to-AI-Demo.pdf` (it is only a demo) and copy your PDFs into `documents/`.
2. Go to the chat page in your browser and **reload it (F5)**. The app compares the folder with what it has
   indexed and updates only what changed. You may briefly see "Getting things ready...". There is no need to stop
   the app. Only if a reload does not update: press Ctrl+C, start the app again, and reload the page.
3. Optional: set your own title and tagline in `.env`, and, if you like, clickable example questions with
   `EXAMPLE_QUESTIONS` (see [Settings](#settings)). There are none by default.

| What you do in the folder | What happens at the next update |
|---|---|
| Add a PDF | It is read, cleaned, chunked, embedded and added. |
| Replace or edit a PDF | Its old chunks are removed and the new version is indexed. |
| Delete a PDF | Its chunks are removed, so it can never be quoted again. |
| Nothing | Nothing is re-processed. |

PDFs that cannot be used are skipped with a clear reason (see `--status` below): scanned pictures with no
text, password-protected files, damaged files, and files over the size or page limits. The other PDFs keep
working.

### Owner commands (optional)

Chat users never see these. Run them in a second terminal from the project folder:

```
python -m app.sync                  # update the index now
python -m app.sync --status         # show every PDF: ready, needs_ocr, failed, skipped
python -m app.sync --rebuild        # build a fresh index and swap it in when it is finished
python -m app.sync --clear-history  # delete saved chat history (if you enabled it)
python -m app.health                # is Ollama running, are the models installed?
```

(Activate the environment first, as in step 5, so that `python` is the project's Python.) Tip: run `--rebuild` while
the chat app is stopped, to avoid two programs writing to the index at once.

## Settings

Everything works without any configuration. To change something, copy `.env.example` to `.env`
(Windows: `copy .env.example .env`; macOS and Linux: `cp .env.example .env`) and edit it. Restart the app
afterwards. `.env.example` explains every option; the main ones are:

| Setting | Default | Meaning |
|---|---|---|
| `OLLAMA_LLM_MODEL` | `qwen3.5:2b` | Model that writes the answers |
| `OLLAMA_EMBED_MODEL` | `nomic-embed-text` | Model used for searching |
| `OLLAMA_THINKING` | `off` | `off`, `on` or `auto`: whether the model "thinks" before answering (off is faster) |
| `OLLAMA_NUM_CTX` | `4096` | How much text the chat model reads at once |
| `KEEP_ALIVE_MINUTES` | `30` | How long Ollama keeps the models loaded after a question (`0` = unload at once, `-1` = keep) |
| `WARM_UP` | `true` | Load the models in the background when the app starts |
| `MAX_DISTANCE` | `0.7` | Search strictness. Lower gives more "No result found" |
| `TOP_K` | `3` | How many passages are sent to the model. Fewer is faster |
| `RERANK` | `true` | Re-sort the closest matches so the best passage goes first |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `900` / `150` | How PDFs are split (changing them re-indexes) |
| `APP_TITLE`, `APP_TAGLINE` | Knowledge Assistant | Header of the chat page |
| `EXAMPLE_QUESTIONS` | none | Optional: up to 4 clickable questions on the welcome screen, separated by `\|` |
| `SHOW_SOURCES` | `true` | Show the Sources line under answers |
| `SAVE_CHAT_HISTORY` | `false` | Keep questions and answers in `data/app.db` |
| `DEBUG_LOGGING` | `false` | Write retrieved passages to the log |

To use your own logo, replace `static/logo.svg`. Colors and the dark theme are in `.streamlit/config.toml`.

**About `MAX_DISTANCE`:** it decides what counts as "close enough". Every question writes its best distance to
the log (`Search: best_distance=...`), so you can see real numbers for your documents. If relevant questions
get "No result found", raise the value. If unrelated questions still get answers, lower it. The default is a
starting point that has not been tuned for every model and document type.

## Choosing a chat model

Any chat model from the [Ollama library](https://ollama.com/library) can be used. These are the newest open
models I found there when this was written (December 2026); pick by how much memory your computer has:

| Your computer | Chat model | Download | Notes |
|---|---|---|---|
| Very light laptop, 4 to 8 GB RAM | `qwen3.5:0.8b` | about 1.3 GB | Very fast, basic answers |
| 8 GB RAM or more, no graphics card (default) | `qwen3.5:2b` | about 2.7 GB | Fast, a good everyday balance |
| 8 to 16 GB RAM, better answers | `qwen3.5:4b` | about 3.3 GB | Better answers, slower on a CPU |
| 16 GB RAM or a modest GPU | `qwen3.5:9b` | about 6.6 GB | Better answers |
| 32 GB RAM or a 24 GB GPU | `qwen3.8:27b` | about 18 GB | Newer and stronger |
| 36 GB or more (large Mac, big GPU) | `qwen4:35b-a3b` | about 36 GB | Newest (December 2026); needs Ollama 0.40.21 or later |

Qwen3.5 and Qwen4 are released under the Apache 2.0 license. Download sizes are approximate and can change.
Models appear in Ollama all the time, so check <https://ollama.com/library> for newer ones; the steps below
work for any of them.

## Changing models

- **New chat model:** run `ollama pull <model>`, set `OLLAMA_LLM_MODEL=<model>` in `.env`, restart. No
  re-indexing is needed. Run `python -m app.health` to confirm Ollama sees it.
- **New embedding model:** run `ollama pull <model>`, set `OLLAMA_EMBED_MODEL=<model>` in `.env`, restart. The
  app notices the change and builds a new index with the new model next to the old one. The old index keeps
  working until the new one is complete, then it is removed. Different embedding models give different distance
  values, so you may need to re-tune `MAX_DISTANCE`.
- Bigger models give better answers but need more memory and are slower. If your laptop struggles, try a
  smaller chat model; if you have a GPU, try a larger one. The chat model only needs to be installed in Ollama.

## Performance tips

If answers feel slow, try these in order. They are listed from the biggest effect to the smallest.

1. **Use a smaller chat model.** `qwen3.5:2b` is the default; `qwen3.5:0.8b` is faster still. This is the biggest
   speed-up on a computer without a graphics card. Set it with `OLLAMA_LLM_MODEL` in `.env`.
2. **Read less text per question.** `TOP_K=3` is the default. `2` is faster; raise it to `4` or `5` if answers
   miss details.
3. **Keep the models loaded.** `KEEP_ALIVE_MINUTES=30` (the default) stops the next question from waiting for the
   model to load again. Loaded models use memory, so lower it if your computer has little free RAM.
4. **Close heavy programs,** such as many browser tabs, to free memory and processor time.
5. **Leave `OLLAMA_THINKING=off`** (the default). Thinking makes some models much slower.
6. **Use a graphics card** if you have one. Ollama uses it automatically when it can.

A smaller model and fewer passages are faster but can be less accurate. If answers get worse, try `qwen3.5:4b`.

### Where does the time go?

Every question writes one timing line to `logs/app.log`, for example:

```
Timing: search=0.02s first_word=4.10s writing=7.80s total=11.90s | done, 3 passages, 590 chars | model=qwen3.5:2b
```

- `search`: finding the passages in your PDFs. This is normally a fraction of a second.
- `first_word`: time until the first word appeared. A large number means the model was loading or reading the
  passages.
- `writing`: time spent writing the rest of the answer. A large number means the model is slow on this computer.

Two Ollama commands help: `ollama ps` shows whether the model runs on the CPU or the GPU and how long it stays
loaded, and `ollama run qwen3.5:2b` followed by `/set verbose` shows how many words per second the model writes.

## Where things are stored

| Folder / file | Contents | In Git? |
|---|---|---|
| `documents/` | Your PDFs | No (only the demo PDF) |
| `chroma_db/` | The search index (generated) | No |
| `data/app.db` | PDF status, and chat history if enabled | No |
| `logs/app.log` | Startup checks, indexing results, search distances and a timing line for every question (size-limited) | No |
| `.env` | Your settings (no secrets) | No |

`chroma_db/`, `data/` and `logs/` do not exist when you first download the project. The app creates them the
first time it runs, so you never have to make them yourself.

Questions and answers never leave your computer as long as Ollama runs locally. If you point
`OLLAMA_BASE_URL` at another machine, your text is sent to that machine. To remove everything the app
generated, stop it and delete `chroma_db/`, `data/` and `logs/`; they are rebuilt from your PDFs.

Upgrading from an older copy of this project: install the new `requirements.txt` and start the app. The existing
index opens as it is. If anything looks wrong, delete `chroma_db/` and `data/`.

## Troubleshooting

| What you see | What it means | Fix |
|---|---|---|
| `'py' is not recognized` or `python: command not found` | Python is not installed, or it was installed without "Add Python to PATH" | Install Python 3.12 (step 1) and tick "Add Python to PATH", then **close and reopen** the terminal |
| `'ollama' is not recognized` | Ollama is not installed, or the terminal was opened before installing it | Install Ollama (step 2), then close and reopen the terminal |
| `'git' is not recognized` | Git is not installed | Install Git (step 4), or use **Download ZIP** instead |
| A package fails to install | Often a wrong Python version, or an old pip | Use 64-bit Python 3.12, run the `pip install --upgrade pip` command again, then retry. If it still fails, open an Issue and paste the red error text |
| "Port 8501 is already in use" | The chatbot is already running in another terminal | Close the other one (Ctrl+C), or start on another port by adding `--server.port 8502` to the start command |
| PowerShell says "running scripts is disabled" | PowerShell blocks `.venv\Scripts\Activate.ps1` | Run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` in that window (no administrator needed, it only affects that window), then run the activate line again. Or skip activation and use `.\.venv\Scripts\python.exe` in place of `python` |
| `No module named 'streamlit'` (or `'app'`, `'chromadb'`) | The environment is not active, or you are not in the project folder | Go to the project folder, run the activate line from step 5 (your prompt should start with `(.venv)`), and try again |
| A model download stops halfway | Network interruption | Run the same `ollama pull` command again; it resumes |
| "The assistant isn't ready yet" | Ollama is not running or a model is missing | Run `python -m app.health`; it prints the exact problem and the fix. Start Ollama or run the `ollama pull` command shown, then click **Try again** |
| The first answer takes a long time | Ollama is loading the model into memory (warm-up may have been switched off, or the model was unloaded after a long break) | Normal. Wait; later answers are faster. Keep `WARM_UP=true` and `KEEP_ALIVE_MINUTES=30`, and see [Performance tips](#performance-tips) |
| "This assistant has no knowledge to share yet" | No readable PDFs | Put PDFs in `documents/`; run `python -m app.sync --status` to see why a file was skipped |
| "No result found." for everything | `MAX_DISTANCE` too strict, or the answer is not in the PDFs | Check `best_distance` in `logs/app.log` and raise `MAX_DISTANCE` |
| A PDF shows `needs_ocr` | It is a scan (pictures of text) | OCR is not built in; convert it to a text PDF first |
| Slow answers | Model too big for your computer | See [Performance tips](#performance-tips): smaller model, `TOP_K=3`, keep `OLLAMA_THINKING=off`, close heavy programs |
| The text box is greyed out | An answer is being written; the box is locked until it finishes | Wait, or press the arrow (now a **Stop** button) to end the answer |
| I pressed Stop and the page still shows the half-written answer for a moment | The page redraws itself about half a second after the answer stops | Wait a moment; it shows "Stopped" |
| Ollama says a model "requires a newer version" | Your Ollama is too old for that model | Update Ollama (step 2) |
| The answer shows the model's reasoning text | `OLLAMA_THINKING=auto` with a thinking model | Set `OLLAMA_THINKING=off` |
| Answers ignore parts of long passages | Model's reading limit too small | Raise `OLLAMA_NUM_CTX` if your RAM allows |

### Reporting a problem

Open an Issue on the GitHub repository and include: your operating system, the output of `python -m app.health`,
the last lines of `logs/app.log`, and what you clicked or typed.

## Limits and known gaps

- Scanned PDFs need OCR first (not built in). Tables and multi-column layouts may be read in a jumbled order.
- Cleaning removes headers and footers that repeat at the very top or bottom of at least half of the pages (and
  at least 3). Documents with only 1 or 2 pages keep them. A real line that repeats in exactly the same spot on
  most pages, for example a table heading row, can be removed by mistake.
- The reranker is a light one (meaning plus word matching, no extra model); it is not a neural reranking model.
- Answers are generated by a language model and can still be wrong. Check the sources for anything important.
- You cannot type the next question while an answer is being written (Streamlit locks the box so the arrow can be
  a Stop button). Press Stop first, or wait for the answer. If several people use the same app at once, their
  answers are written one after another, because Ollama on a laptop does one at a time.
- This is a single-owner local app. It has no login, so do not expose it to the internet as it is.
- Documents are treated as reference text, not as instructions, but only index PDFs you trust.
- Not built yet: OCR for scanned PDFs, a copy button on answers, a neural reranking model.

## Tests

```
python -m pip install -r requirements-dev.txt
python -m pytest
```

The tests use fake embedding and chat models, so they run without Ollama. They cover adding, changing and
removing PDFs, text cleaning, reranking and merging, failed rebuilds, unreadable PDFs, "no result" behaviour,
sources, the Stop button, and the chat page itself. A fake Ollama server also checks what is
really sent to Ollama and that Stop really disconnects from it.

## Project layout

```
app/
  main.py          chat page (Streamlit)
  ui_style.py      look and feel (animated dark theme)
  jobs.py          writes each answer in the background so Stop works at once
  rag.py           search, prompt, streaming answers, sources
  sync.py          keeps the index in step with documents/  (also the owner commands)
  documents.py     reads and splits PDFs
  cleaning.py      removes headers, footers, page numbers; joins broken words
  postprocess.py   reranks the closest chunks and merges overlapping ones
  index.py         Chroma wrapper
  catalog.py       local SQLite: PDF status, index info, optional chat history
  health.py        checks Ollama and the installed models (python -m app.health)
  models.py        creates the Ollama clients; keep-alive and warm-up
  config.py        settings
documents/         your PDFs (includes a demo PDF)
static/logo.svg    logo shown in the header
tests/
```

## Uninstall

1. Stop the chatbot (Ctrl+C) and delete the project folder. The packages live inside it (`.venv`).
2. Remove the models if you no longer need them: `ollama rm qwen3.5:2b` and `ollama rm nomic-embed-text`.
3. Optional: uninstall Ollama and Python like any other program (Windows: **Settings > Apps > Installed apps**).

## License

MIT, see [LICENSE](LICENSE).
