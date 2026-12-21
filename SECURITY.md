# Security

## Reporting a vulnerability

Please report security problems **privately**, not in a public issue.

Open this repository's **Security** tab, choose **Report a vulnerability**, and describe what you found, how to
reproduce it, and what you think the impact is. Only the maintainers can see the report. You will get a reply as
soon as the maintainer can manage; lodger is a small volunteer project, so there is no guaranteed turnaround, but
reports are taken seriously and fixes for real problems come first. Credit in the release notes is given unless
you would rather stay unnamed.

## Supported versions

lodger is pre-1.0. Only the **latest release** gets security fixes.

| Version | Supported |
|---|---|
| latest 0.x release | yes |
| older releases | no, please upgrade |

## The localhost-only stance

lodger is meant to run on your own PC, for apps on that same PC.

- The server binds to **127.0.0.1 only** (plus `[::1]` when available). There is no option to listen on network
  interfaces, and there should not be one. Do not put lodger behind a reverse proxy or port forward on the open
  internet.
- Every request checks the `Host` header (`127.0.0.1`, `localhost`, or `[::1]`, blocking DNS rebinding) and the
  `Origin` header (allowing only pages on this PC or desktop app schemes such as `app://`, `file://`, `tauri://`,
  `vscode-webview://`, and browser extensions, while blocking external websites and `"null"` origins).
- By default there is **no API key**, so any local process running on this PC can talk to it. You can require a key
  with `--api-key-file PATH` (or `serve.api_key_file` in `config.toml`, or `LODGER_API_KEY`); every path except
  `/health` and `OPTIONS` preflight then requires `Authorization: Bearer KEY`, `x-api-key: KEY`, `x-goog-api-key: KEY`,
  or `?key=KEY`.
- The `llama-server` engine lodger starts listens on a random private port on `127.0.0.1` only, locked with its own
  per-process random API key passed through a `0600` key file that is deleted once the engine is up.
- lodger does not send your prompts or answers anywhere. Requests stay on your machine.

## What counts as a vulnerability

Examples worth reporting:

- A web page, or another user on the machine, getting the server to do something it should not (DNS rebinding,
  cross-site requests, reading other users' prompts).
- The server listening on an address other than 127.0.0.1.
- A crafted model name, request, `models.toml` or model file making lodger run commands, or read or write files,
  that it should not.
- Ways around the fence (RAM cap, no swap, low priority) that a request can trigger.

Not vulnerabilities in lodger itself (report them to the project that owns them):

- Bugs in llama.cpp, graphics drivers, systemd or the models you run.
- Anything that needs you to expose the server to a network on purpose.
- A model saying something you dislike.

A bug that makes lodger take the graphics card or RAM from your apps is not a security issue, but it is the
most serious kind of bug the project has: please file it as a normal bug report.
