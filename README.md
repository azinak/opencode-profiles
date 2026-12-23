# opencode-profiles

**Manage OpenCode v2 configurations and provider profiles safely from a lightweight desktop app.**

`opencode-profiles` stores reusable providers and model setups as named profiles, previews
masked diffs against your `opencode.json`, and applies changes without dropping unrelated
settings. It is designed to keep API keys out of previews, exports, and logs.

## Features

- **Profile store** under `~/.config/opencode-profiles/profiles/` with atomic writes,
  `0700` directories, and `0600` files.
- **Safe apply with preview**: inspect a unified diff with every API key masked before
  writing; unrelated settings (`mcp`, `permissions`, `skills`, …) are preserved.
- **Target selection**: manage either the global config
  (`~/.config/opencode/opencode.json`) or a project-local `opencode.json`.
- **Model discovery and probing**: discovers models from `/models` and `/v1/models`, then
  streams a minimal probe over both `openai-compatible` and `openai/responses` to report
  status, latency, TTFT, and a recommended package.
- **Sanitized profile export/import**: exported profiles replace API keys with
  `<API_KEY>`; importing validates the file and prompts for any missing keys.
- **Legacy v1 migration**: detects legacy `"provider"` entries (`@ai-sdk/...` packages
  with `options.baseURL` / `options.apiKey` / `models`), shows a banner and a masked-diff
  review dialog, and migrates only the selected entries to v2 `"providers"`. Legacy
  entries are never deleted automatically.
- **Corrupted config recovery**: invalid target JSON opens a clear error dialog offering
  to restore the latest backup (the corrupted file is backed up first).
- **Backup rotation**: only the newest 10 timestamped backups per file are retained.
- **Flexible UI**: uses `customtkinter` when installed and falls back to a dark
  `tkinter`/`ttk` interface.

## Quick start

Python 3.10+ is required.

```bash
git clone https://github.com/<owner>/opencode-profiles.git
cd opencode-profiles

python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"        # core + test dependencies
# Optional: nicer widgets via customtkinter (falls back to ttk when absent)
.venv/bin/pip install -e ".[gui]"
```

### Run

```bash
.venv/bin/opencode-profiles
# or
.venv/bin/python -m opencode_profiles
```

The console script is `opencode-profiles = "opencode_profiles.gui:main"`.
`opencode-profiles --version` prints the installed version.

On systems without a usable Tk runtime (`python3-tk` / `libtk`), the command prints a
friendly message and exits with code `2`. On Debian/Ubuntu:

```bash
sudo apt-get install python3-tk
```

### Linux desktop shortcut

Create `~/.local/share/applications/opencode-profiles.desktop` and adjust the paths to
your checkout and virtual environment:

```ini
[Desktop Entry]
Type=Application
Name=OpenCode Profiles
Comment=Manage OpenCode v2 profiles and configurations
Exec=/path/to/opencode-profiles/.venv/bin/opencode-profiles
Path=/path/to/opencode-profiles
Icon=utilities-terminal
Terminal=false
Categories=Development;Settings;
StartupNotify=true
```

Then optionally run `update-desktop-database ~/.local/share/applications` and launch
**OpenCode Profiles** from your application menu.

## Usage overview

1. Choose the target scope: **Global** or **Project Local** with a folder.
2. Create or select a profile in the sidebar, then add a provider: Provider ID, display
   name, base URL, API key, and optional headers such as the `User-Agent` preset.
3. Use **Fetch Models** and optionally **Probe Selected** to populate models and get a
   recommended package per model.
4. **Preview Diff** shows the masked changes. **Save & Apply** writes the profile and
   target config, backs up the existing file first, and can run `opencode reload`.
5. Use **Import…** / **Export…** to move profiles between machines without exposing keys.
6. If a legacy `provider` section is present, **Review Migration…** previews and migrates
   selected entries to v2 `providers`.
7. **Restore Backup…** lists recent backups for the target.

## Configuration and safety guarantees

- **Backups before writes**: replacing an existing `opencode.json` or profile creates a
  timestamped `*.bak-YYYYmmdd-HHMMSS` backup first. Backups are rotated to the newest 10.
- **Atomic writes**: files are written to a temporary file in the same directory, fsynced,
  and atomically renamed into place.
- **Strict permissions**: API-key-bearing configs, profiles, exports, and backups are
  created with `0600`; profile storage directories are `0700`.
- **Masked previews and exports**: diffs replace API key values with `prefix...last4` in
  the UI; sanitized exports replace keys and sensitive headers with `<API_KEY>`.
- **Never deletes unrelated settings or legacy entries automatically**: profile merges
  preserve other root sections, and legacy `provider` entries are only removed if you
  explicitly opt in during migration.
- **No silent network calls in tests**: discovery and probe tests use
  `httpx.MockTransport` and temporary directories, never your real config or API keys.

Config files and backups contain API keys. Keep them private and never commit real
`opencode.json`, profile files, or `.env` files.

## Screenshots

> **Screenshot placeholder** — add a screenshot of the main window and migration preview
> here (for example `docs/screenshots/main.png`).

## Testing

Tests are fully offline: `httpx.MockTransport` is used for discovery/probes, and every
profile store and target config lives under pytest's `tmp_path` so the real
`~/.config/opencode/opencode.json` and `~/.config/opencode-profiles` are never touched.

```bash
.venv/bin/python -m pytest
```

GUI smoke tests require Tk and a display (for example Xvfb) and skip automatically when
Tk cannot be imported or no display is available. To include them on a headless Linux
machine:

```bash
xvfb-run -a .venv/bin/python -m pytest
```

CI runs the syntax check and test suite on Python 3.11 and 3.12 via GitHub Actions.

## License

[MIT](LICENSE) © opencode-profiles contributors
