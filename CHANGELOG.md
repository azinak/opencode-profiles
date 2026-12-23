# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-12-23

Initial public release.

### Added

- Desktop GUI (`customtkinter` with a dark `tkinter`/`ttk` fallback) for managing
  OpenCode v2 providers and profiles.
- Named profile store under `~/.config/opencode-profiles/profiles/` with atomic
  writes, `0600` file permissions and timestamped backups.
- Global and project-local `opencode.json` targets with previewable, masked diffs
  and safe merge application that preserves unrelated settings.
- Model discovery and streaming probes for `openai-compatible` and
  `openai/responses` providers, including status, latency, TTFT and a recommended
  package per model.
- Sanitized profile export/import using the `<API_KEY>` placeholder, with prompts
  for missing keys on import.
- Legacy v1 `provider` (`@ai-sdk/...`) detection, banner and masked migration
  dialog that migrates selected entries to v2 `providers` without automatically
  deleting legacy entries.
- Corrupted target JSON detection with an option to restore the latest backup.
- Backup rotation keeping the newest 10 timestamped backups per file.
- `opencode-profiles` console script and `python3 -m opencode_profiles` entry
  point.
- Offline test suite using `httpx.MockTransport` and temporary directories.
- GitHub Actions CI for Python 3.11 and 3.12.
