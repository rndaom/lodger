# lodger

Local AI that lives on your PC as a **guest**. Your apps come first.

Most tools for running AI models on your own computer act as if the computer belongs to the AI: they fill the
graphics card and use every core. That is fine on a dedicated AI box. On the PC you also browse, chat, work and
game on, it ends with a frozen game, a crashed desktop, or a model you have to remember to switch off.

lodger assumes the opposite. The model is a lodger in a house that belongs to you. It lives in the room that is
free, keeps to itself, steps aside when you need the space, and never takes the house down with it.

- **It watches what every app really uses** on the graphics card (memory and busy time). It knows no app
  names: a game, a browser drawing 3D, a video editor and another AI tool are all treated the same.
- **When an app needs the card, the model steps aside to the processor in the middle of an answer**, and the
  answer carries on where it stopped. The app talking to lodger sees one answer, not an error.
- **When the card is quiet again, the model grows back onto it**, while the processor keeps answering until
  the swap is done.

Nothing else I could find does this. Other tools either use lists of game names or kill the answer when the
card is needed.

> **Status: early, Linux only.** lodger has been tested on AMD desktop cards (**RX 7800 XT** and
> **Radeon AI PRO R9700**). See [supported hardware](#supported-hardware) for what that means for yours.

## The four promises

When two of them disagree, the earlier one wins.

1. **Never crash the desktop.** Before loading, lodger looks at how much graphics memory (VRAM) and normal
   memory (RAM) is free *right now*, keeps a safety margin for everything else (a desktop reserve of VRAM it learns,
   capped by `desktop_reserve_max_mib`), and refuses rather than guesses. While running it keeps watching and stops
   the model at once if memory gets too low, the card overheats, or a driver reset happens.
2. **Share.** It never competes with the apps you have open. When one needs the card or memory, the model
   shrinks or steps aside. When the PC is quiet again, it grows back.
3. **Fast on ordinary hardware.** Models bigger than your card still run: lodger keeps the parts used for every
   word on the card (plus an automatic MoE expert cache when experts overflow) and lets the rest wait in RAM.
4. **Sets itself up.** It measures the PC it is on and picks its own settings—context length, layer/FFN offload,
   `q8_0` KV fallback when `f16` barely misses, and safe reasoning-effort clamping. Nobody should need to know what
   `-ngl` or `--n-cpu-moe` means.

## How it differs from Ollama and llama.cpp

lodger does not replace them. It is built on [llama.cpp](https://github.com/ggml-org/llama.cpp) and runs
llama.cpp's own `llama-server` as its engine, so it reads the same GGUF model files and speaks OpenAI,
Anthropic, Google Gemini, LM Studio, and Ollama APIs. What lodger adds around the engine:

| | Ollama / plain llama.cpp | lodger |
|---|---|---|
| Where the model goes | Wherever it fits at start-up | Planned from what is free *now*, with margins kept for your desktop |
| An app needs the card | Both fight; one loses, often your app or the whole desktop | The model steps aside to the processor, mid-answer, without losing the answer |
| The card is free again | You restart the model yourself | The model grows back onto the card by itself |
| If the model misbehaves | It can take the card or all of RAM | It runs in a fence (own cgroup with a RAM cap and no swap, low priority, crash dumps off), watched ten times a second |
| Idle | Stays loaded | Optional: unloads after N idle minutes, loads on the next request (`--idle`) |

## Supported hardware

| Hardware | Status |
|---|---|
| AMD Radeon, discrete (tested: **RX 7800 XT** 16 GB, **Radeon AI PRO R9700** 32 GB; ROCm & Vulkan) | Works. Tested live with stress tests, mid-answer moves, and games. |
| AMD Radeon, other discrete cards | Expected to work, **not tested**. Reports welcome. |
| NVIDIA | Written (memory, per-app use, utilization, and Xid fault checks through NVML), **not tested on a real card yet**. Reports wanted. |
| Intel integrated graphics | Written (budgets from shared RAM, per-app use via fdinfo), **not tested**. Reports wanted. |
| Intel Arc (discrete) | Per-app use written, **not tested**. Arc's free VRAM isn't read yet without CAP_PERFMON or waking the card, so lodger stays on the processor next to Arc for now. Help wanted. |
| AMD APUs / laptops with shared memory | Written (budgets from shared RAM + substantial UMA carve-outs; no card work on battery; a sleeping card is never woken), **not tested**. Reports wanted. |
| Processor only | Works (`--cpu-only` or `--backend cpu`), without the stepping aside. |
| Windows, macOS | Not planned for now. Contributions welcome, see [CONTRIBUTING](CONTRIBUTING.md). |

"Works" means tested on real hardware with stress tests that grab graphics memory and start games while the model
is answering (see [Safety](#safety)). It is not a guarantee for your setup. If you try it on other hardware, please
file a [hardware report](https://github.com/rndaom/lodger/issues/new?template=hardware_report.yml), whether it worked
or not.

## Requirements

- **Linux.** With a systemd user session lodger fences the model with `systemd-run --user`; without one it uses
  a cgroup v2 folder it may write to, or else runs unfenced but still watched (`lodger doctor` says which).
  Flatpak is not supported: its private `/proc` hides what other apps use, and lodger needs to see that.
- **Python 3.11 or newer**, with **zero extra Python packages** (pure standard library; lodger reads GGUF model
  files itself). [uv](https://docs.astral.sh/uv/) brings its own Python.
- **llama.cpp**: `lodger setup` downloads a ready-made build (Vulkan by default, or ROCm/CUDA/CPU) and checks it.
  Your own build works too: set `llama_cpp` in `~/.config/lodger/config.toml` or `LODGER_LLAMA_CPP`.
- **A model** as a `.gguf` file, from [Hugging Face](https://huggingface.co/models?library=gguf) for example.
  Check the model's licence yourself. lodger downloads a model only when you ask (`lodger models get`, below)
  and never redistributes one.
- **RAM:** 16 GB or more is comfortable. 8 GB works for small models on the processor, but is untested.

## Quickstart

```bash
uv tool install lodger        # or: pipx install lodger
lodger doctor                 # what lodger sees on this PC, and what will work
lodger setup                  # download llama.cpp (Vulkan by default)
lodger models                 # no models yet? see which of lodger's list fit this PC
lodger models get qwen3.5-9b  # download one (size and licence shown first, SHA-256 checked)
lodger serve --allow-gpu      # keep a model ready for apps on this PC
```

Not on PyPI yet? Install from source instead:

```bash
uv tool install git+https://github.com/rndaom/lodger
```

On Arch Linux (and Omarchy, Manjaro, EndeavourOS): an AUR package, [`lodger-git`](packaging/aur/lodger-git/PKGBUILD),
is ready and checked in CI, but not on the AUR yet. Until it is, `makepkg -si` in that folder builds and installs it.

lodger serves every model it finds in the folders listed in `~/.config/lodger/models.toml`, or, without that
file, the models `lodger models get` downloaded. Already have models? Copy
[`systemd/models.example.toml`](systemd/models.example.toml) there and point `folders` at them. You can also
name files directly: `lodger serve ~/models/MyModel.gguf --allow-gpu`.

Without `--allow-gpu` lodger runs on the processor only. With it, lodger uses the card while it is free and
steps aside when it is not. Defaults for `lodger serve` (`allow_gpu`, `idle`, `backend`, `default`, `threads`,
`leave_gpu`, `pause`, ports, API key) can also live in `[serve]` in `~/.config/lodger/config.toml` (see
[`systemd/config.example.toml`](systemd/config.example.toml)).

Then connect an app at **`http://127.0.0.1:8181/v1`** (see below), or just try it:

```bash
lodger ask "Why is the sky blue?"
```

To start lodger at login:

```bash
lodger service install        # a systemd user unit for this lodger: enabled and started, holds no memory until asked
```

It runs `lodger serve --allow-gpu --idle 10` (`--no-gpu`, `--idle MIN`, `--ollama`, `--port`, `--ollama-port`,
`--api-key-file`, and `--pause` change that), and leaves a `lodger.service` it didn't write alone.
`lodger service status` and `lodger service remove` do what they say; logs are in `journalctl --user -u lodger`.
The AUR package brings the unit with it: `systemctl --user enable --now lodger`.

## Models to start with

No models yet? `lodger models` shows a short built-in list and what fits this PC right now:

```
  NAME                   KIND         SIZE  LICENCE     FITS
  qwen3.5-9b             dense     5.3 GiB  Apache-2.0  yes: all on the graphics card, 128K context
  gpt-oss-20b            MoE      11.3 GiB  Apache-2.0  yes: on the graphics card, experts of 5 of 24 layers in RAM, 128K context
  qwen3.8-27b            dense    17.7 GiB  Apache-2.0  slowly: 36 of 64 layers on the graphics card, but RAM can't hold the rest ...
```

- **The list**: ten general chat models from about 2 to 18 GiB, for roughly 4 to 24 GiB of free graphics memory
  and RAM, dense and mixture of experts (MoE), from IBM Granite, Qwen, Gemma, Mistral, Ling and gpt-oss. Every
  one is under the **Apache-2.0 or MIT** licence (checked on its repository and on the model it was made from),
  pinned to one file on Hugging Face by commit, size and SHA-256.
- **Does it fit**: the same plan `lodger plan` makes, for the memory free right now (a model lodger is already
  serving counts as used). To plan before downloading, lodger fetches only each file's header, a few MB, into
  `~/.cache/lodger/headers`. Without llama.cpp or the network you get a rough guess, marked as one.
- **Download**: only when you run `lodger models get NAME` (`lodger models info NAME` shows the details first).
  It lands in `~/.local/share/lodger/models` as `NAME.gguf`, so `lodger serve` serves it as NAME. An interrupted
  download continues when you run the command again, and the file counts as downloaded only once its SHA-256
  matches. If your `models.toml` lists its own `folders`, lodger adds that folder to them.
- **Remove**: `lodger models rm NAME` moves the file to the Trash (`gio trash` when available).

`lodger serve` watches `models.toml` and `config.toml` and reloads automatically when they change; after dropping
a new file into an existing folder, run `lodger reload` (or `systemctl --user reload lodger` / `POST /lodger/reload`)
to rescan right away.

## Connect an app

Every AI API below runs on **`127.0.0.1:8181`** (localhost only). When you switch models, lodger saves the
previous model's conversation cache ("slot") to disk and restores it when you switch back, so long chats don't
have to re-process from scratch. An answer being written when a model steps aside continues where it stopped
across OpenAI Chat, OpenAI Responses, Anthropic Messages, Google Gemini, LM Studio, and Ollama (the exception is
mid-tool-call or structured-JSON moves, which return a clean error so the client can retry).

### OpenAI-compatible apps (Chat Completions & Responses)

| | |
|---|---|
| Base URL | `http://127.0.0.1:8181/v1` |
| API key | none needed (type `lodger` if the app insists, or your `--api-key-file` key) |
| Model name | any name from `GET /v1/models`; asking for another switches models (~5–20 s) |

```bash
curl http://127.0.0.1:8181/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model": "qwen3.5-9b", "messages": [{"role": "user", "content": "Hello!"}]}'
```

Works with any app or library that accepts an OpenAI base URL (Open WebUI, OpenCode, Continue, Cline, Zed,
etc.). Supports `/v1/chat/completions`, OpenAI's `/v1/responses` (for Codex and newer OpenAI clients),
`/v1/models`, `/v1/models/<id>`, `/health`, and passes `/v1/completions`, `/v1/embeddings` (when enabled in
`models.toml`), `/v1/rerank`, `/infill`, `/completion`, `/tokenize`, `/detokenize`, and `/apply-template` to
llama.cpp.

### Anthropic Messages API (Claude Code)

Tools that speak Anthropic's Messages API (`/v1/messages`, `/v1/messages/count_tokens`, `x-api-key`) work out
of the box:

```bash
ANTHROPIC_BASE_URL=http://127.0.0.1:8181 ANTHROPIC_AUTH_TOKEN=lodger \
ANTHROPIC_MODEL=qwen3.6-35b ANTHROPIC_DEFAULT_HAIKU_MODEL=qwen3.6-35b claude
```

### Google Gemini REST API

Apps and SDKs that speak Google Gemini's REST API (`google-genai`, Gemini CLI, custom integrations) can point
at `http://127.0.0.1:8181`:

- Endpoints: `GET /v1beta/models`, `GET /v1beta/models/<id>`, and `POST /v1beta/models/<id>:<action>` for
  `generateContent`, `streamGenerateContent` (both `?alt=sse` and JSON array streaming), `countTokens`,
  `embedContent`, and `batchEmbedContents`.
- Auth (when an API key is enabled): `x-goog-api-key: KEY` header or `?key=KEY` query parameter.
- Supports `systemInstruction`, multi-turn `contents` (text, `inlineData` images, thinking parts),
  `functionDeclarations` / `functionCall` / `functionResponse`, `responseMimeType` / `responseSchema`, and
  `thinkingConfig` (`includeThoughts`, `thinkingBudget`, `thinkingLevel`).

```bash
curl 'http://127.0.0.1:8181/v1beta/models/qwen3.5-9b:generateContent' \
  -H 'Content-Type: application/json' \
  -d '{"contents": [{"role": "user", "parts": [{"text": "Hello!"}]}]}'
```

### LM Studio REST API

Apps targeting LM Studio's `/api/v0` endpoints work on `http://127.0.0.1:8181`:

- `GET /api/v0/models` and `GET /api/v0/models/<id>` (includes model `type`, `quantization`, `state` as
  `loaded` / `not-loaded`, `max_context_length`, and `loaded_context_length`).
- `POST /api/v0/chat/completions`, `POST /api/v0/completions`, and `POST /api/v0/embeddings`.

### Apps that only speak Ollama

Raycast, Home Assistant, Open WebUI's Ollama connection and many editor plugins talk only Ollama's API. Start
lodger with `--ollama` (or set `ollama = true` in `~/.config/lodger/config.toml`) and it answers that API too,
at Ollama's usual address:

| | |
|---|---|
| Ollama URL | `http://127.0.0.1:11434` (`--ollama-port` for another) |
| Model name | any name from `GET /api/tags`, with or without `:latest` |

```bash
curl http://127.0.0.1:11434/api/chat \
  -d '{"model": "qwen3.5-9b", "messages": [{"role": "user", "content": "Hello!"}]}'
```

It has `/api/chat` and `/api/generate` (streamed or with `"stream": false`; `format` as `"json"` or a schema,
tools, images for models with a vision projector, `think`), `/api/embed` and `/api/embeddings`, `/api/show`,
`/api/tags`, `/api/ps` and `/api/version`, plus all port 8181 APIs above. What lodger decides itself is left out:
`num_ctx` and memory options are ignored (`/api/show` reports the context lodger gives the model), as is
`keep_alive` (use `--idle`); embedding input longer than the model's context gets an error rather than being
cut short; and `/api/pull`, `/api/push`, `/api/create`, `/api/copy` and `/api/delete` answer that lodger doesn't
do them (add GGUF files to `models.toml` instead).

If Ollama itself already uses port 11434, lodger leaves it alone and says so in its log and in `/lodger/status`.
The same localhost, Origin, and optional API key rules apply as on port 8181.

### `pi` and lodger control endpoints

If you use [pi](https://github.com/earendil-works/pi), `lodger pi` adds lodger as a provider listing every model
(including `thinkingLevelMap` derived from each model's GGUF template) and opens pi while keeping your other
providers.

lodger's own control endpoints on `127.0.0.1:8181`:

- `GET /lodger/status`: where the model is (`card` or `processor`) and why, the engine and its log, waiting
  requests, retries, and recent events.
- `POST /lodger/move`: move the model off the card now. It grows back later as usual.
- `POST /lodger/unload`: unload the active model until the next request.
- `POST /lodger/reload`: read `models.toml` and live `[serve]` settings in `config.toml` again.

## Commands

| Command | What it does |
|---|---|
| `lodger serve [MODEL.gguf ...]` | Keep models ready for apps on this PC. Steps aside, grows back. `--allow-gpu`, `--idle MIN`, `--port`, `--ollama`, `--backend` |
| `lodger ask "question"` | Ask the model lodger is serving |
| `lodger pi` | Open [pi](https://github.com/earendil-works/pi) with lodger's models |
| `lodger status` | Show where the served model is, memory use, and recent events |
| `lodger move` | Move the served model off the graphics card now |
| `lodger reload` | Reload `models.toml` and live `config.toml` settings in a running `lodger serve` |
| `lodger unload` | Unload the served model until the next request |
| `lodger plan MODEL` | Show what would go where and why, without running anything |
| `lodger run MODEL` | Run one model once, fenced in and watched |
| `lodger measure` | Log what each app uses, read-only |
| `lodger unpause` | Start again any service lodger paused, after a crash |
| `lodger stress MODEL`, `lodger stress-serve MODEL` | Tests that grab the card on purpose. See [Safety](#safety) |
| `lodger service install` | Start `lodger serve` with your desktop session (systemd user unit); `status`, `remove` |
| `lodger doctor` | What lodger sees on this PC (cards, power, memory, llama.cpp and its libraries, fence, running server), read-only, with `~` redacted |
| `lodger setup` | Download a llama.cpp release (Vulkan, ROCm, CUDA or CPU) into `~/.local/share/lodger`, checksum checked (`--list` / `--use BUILD` to switch installed builds) |
| `lodger models` | Models to start with and which fit this PC; `get NAME` downloads one (checked), `rm NAME` moves it to the Trash |
| `lodger --version` | Print lodger's version |

`lodger <command> --help` shows the options. `lodger plan` is the safest first step: it only reads and prints.

## Safety

lodger is built so that a model cannot take your desktop down, because that has happened: a model started by
hand filled a 16 GB card, and the desktop crashed with everything open.

- It keeps a **desktop reserve of graphics memory free**: 1/8 of the card, kept between 1 and 2 GiB, or more once
  it has seen how much your desktop really uses and how much it jumps (`desktop_reserve_mib` and
  `desktop_reserve_max_mib` in `config.toml` configure the floor and cap). And 4 GiB (or 15%) of RAM.
- It refuses to start rather than guess, and says why in plain words.
- The model runs in a **fence**: its own cgroup with a RAM cap and no swap, low CPU and disk priority, fewer
  threads than the processor has, and crash dumps off.
- A **watchdog** checks memory ten times a second while loading and four times a second after, and stops the
  model at once if free graphics memory or RAM gets too low, the card hits critical temperature, or the driver resets.
- The server listens on **127.0.0.1 only**. See [SECURITY.md](SECURITY.md).

What lodger cannot promise: a bug in a graphics driver can still hang a card, and lodger is early software
tested on AMD desktop cards so far. **Do not run `lodger stress` or `lodger stress-serve` while you have unsaved
work.** They grab graphics memory and start games on purpose to check that nothing crashes. Run them when you are away.

## Help wanted

lodger is for everyone's ordinary Linux PC, and needs real-world testing beyond AMD desktop cards. The most useful
things you can do:

- **Try it and file a [hardware report](https://github.com/rndaom/lodger/issues/new?template=hardware_report.yml)**,
  especially on NVIDIA, Intel, an APU or laptop, or an 8 GB card.
- **Add a graphics-card backend** for your vendor (or Intel Arc free VRAM support). [CONTRIBUTING.md](CONTRIBUTING.md) explains how.
- Fix a bug, improve these docs, or port the idea to another OS.

Please read [CONTRIBUTING.md](CONTRIBUTING.md) and the [Code of Conduct](CODE_OF_CONDUCT.md) first.

## Licence

[MIT](LICENSE). Models you run with it have their own licences.
