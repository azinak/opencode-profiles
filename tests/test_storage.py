"""Tests for opencode_profiles.storage.

Every store in these tests lives under pytest's ``tmp_path``; the real
``~/.config/opencode-profiles`` directory is never touched.
"""

from __future__ import annotations

import json
import os
import re
import stat

import pytest

from opencode_profiles import storage
from opencode_profiles.models import (
    PACKAGE_OPENAI_COMPATIBLE,
    PACKAGE_OPENAI_RESPONSES,
    ModelConfig,
    Profile,
    ProviderConfig,
)
from opencode_profiles.storage import (
    ProfileExistsError,
    ProfileNotFoundError,
    ProfileStorageError,
    ProfileStore,
    default_store_dir,
    slugify_profile_name,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def make_provider(
    name: str = "Acme AI",
    *,
    api_key: str = "sk-test-placeholder-0001",
    package: str = PACKAGE_OPENAI_COMPATIBLE,
    model_name: str = "Acme GPT-X",
) -> ProviderConfig:
    return ProviderConfig(
        name=name,
        package=package,
        base_url="https://api.acme.test/v1",
        api_key=api_key,
        headers={"X-Title": "opencode-profiles"},
        models={"gpt-x": ModelConfig(name=model_name, output_limit=16384)},
    )


def make_profile(
    name: str = "Work Setup",
    *,
    api_key: str = "sk-test-placeholder-0001",
    package: str = PACKAGE_OPENAI_COMPATIBLE,
    model_name: str = "Acme GPT-X",
) -> Profile:
    return Profile(
        name=name,
        description="test profile",
        model="acme/gpt-x",
        providers={
            "acme": make_provider(api_key=api_key, package=package, model_name=model_name)
        },
    )


def mode(path) -> int:
    return stat.S_IMODE(path.stat().st_mode)


# ---------------------------------------------------------------------------
# Defaults and slugs
# ---------------------------------------------------------------------------


class TestDefaultsAndSlugs:
    def test_default_store_dir_uses_home_override(self, tmp_path):
        assert default_store_dir(home=tmp_path) == tmp_path / ".config" / "opencode-profiles"

    def test_default_store_dir_follows_home_env(self, tmp_path, monkeypatch):
        monkeypatch.setenv("HOME", str(tmp_path))
        store = ProfileStore()
        assert store.root == tmp_path / ".config" / "opencode-profiles"
        assert store.profiles_dir == tmp_path / ".config" / "opencode-profiles" / "profiles"
        # Saving here only touches the redirected HOME, never the real one.
        path = store.save(make_profile())
        assert path == tmp_path / ".config" / "opencode-profiles" / "profiles" / "work-setup.json"
        assert path.is_file()

    def test_root_and_home_are_mutually_exclusive(self, tmp_path):
        with pytest.raises(ValueError):
            ProfileStore(root=tmp_path, home=tmp_path)

    @pytest.mark.parametrize(
        ("name", "slug"),
        [
            ("Work Setup", "work-setup"),
            ("  My  Profile!! ", "my-profile"),
            ("Büro Setup", "büro-setup"),
            ("a_b", "a-b"),
            ("Already-Slugged", "already-slugged"),
        ],
    )
    def test_slugify(self, name, slug):
        assert slugify_profile_name(name) == slug

    @pytest.mark.parametrize("name", ["", "   ", "!!!", "___"])
    def test_slugify_rejects_names_without_letters_or_digits(self, name):
        with pytest.raises(ProfileStorageError):
            slugify_profile_name(name)


# ---------------------------------------------------------------------------
# Save / load / list
# ---------------------------------------------------------------------------


class TestSaveAndLoad:
    def test_save_creates_private_dirs_and_file(self, tmp_path):
        store = ProfileStore(root=tmp_path / "store")
        profile = make_profile()

        path = store.save(profile)

        assert path == tmp_path / "store" / "profiles" / "work-setup.json"
        assert path.is_file()
        assert mode(path) == 0o600
        assert mode(store.root) == 0o700
        assert mode(store.profiles_dir) == 0o700

        text = path.read_text(encoding="utf-8")
        data = json.loads(text)
        assert data["version"] == 1
        assert data["name"] == "Work Setup"
        assert data["model"] == "acme/gpt-x"
        entry = data["providers"]["acme"]
        assert entry["settings"] == {
            "baseURL": "https://api.acme.test/v1",
            "apiKey": "sk-test-placeholder-0001",
        }
        assert entry["headers"] == {"X-Title": "opencode-profiles"}
        assert "headers" not in entry["settings"]
        assert entry["models"] == {
            "gpt-x": {"name": "Acme GPT-X", "limit": {"output": 16384}}
        }
        assert "max_tokens" not in text
        assert store.load("Work Setup") == profile

    def test_load_accepts_display_name_or_slug(self, tmp_path):
        store = ProfileStore(root=tmp_path / "store")
        profile = make_profile(name="Work Setup")
        store.save(profile)
        assert store.load("Work Setup") == profile
        assert store.load("work-setup") == profile

    def test_list_profiles_is_sorted_and_ignores_backups(self, tmp_path):
        store = ProfileStore(root=tmp_path / "store")
        store.save(make_profile("Zeta"))
        store.save(make_profile("alpha"))
        store.save(make_profile("Beta"))
        store.save(make_profile("Beta", model_name="Beta v2"))  # overwrite -> one backup

        assert store.list_profiles() == ["alpha", "beta", "zeta"]
        assert len(store.backups_for("Beta")) == 1

    def test_list_profiles_empty_before_first_save(self, tmp_path):
        store = ProfileStore(root=tmp_path / "store")
        assert store.list_profiles() == []
        assert store.load_all() == []
        assert not store.root.exists()

    def test_load_all_returns_all_profiles_sorted(self, tmp_path):
        store = ProfileStore(root=tmp_path / "store")
        for name in ("Zeta", "Alpha", "Beta"):
            store.save(make_profile(name))
        profiles = store.load_all()
        assert [p.name for p in profiles] == ["Alpha", "Beta", "Zeta"]

    def test_load_missing_raises_not_found(self, tmp_path):
        store = ProfileStore(root=tmp_path / "store")
        with pytest.raises(ProfileNotFoundError):
            store.load("nobody")

    def test_exists(self, tmp_path):
        store = ProfileStore(root=tmp_path / "store")
        assert store.exists("Work Setup") is False
        store.save(make_profile())
        assert store.exists("Work Setup") is True
        assert store.exists("work-setup") is True


# ---------------------------------------------------------------------------
# Overwriting, backups, atomic writes
# ---------------------------------------------------------------------------


class TestOverwriteAndBackups:
    def test_overwrite_creates_backup_of_previous_version(self, tmp_path):
        store = ProfileStore(root=tmp_path / "store")
        path = store.save(make_profile(api_key="sk-test-placeholder-0002", model_name="v1"))
        first_bytes = path.read_bytes()

        store.save(make_profile(api_key="sk-test-placeholder-0003", model_name="v2"))

        backups = store.backups_for("Work Setup")
        assert len(backups) == 1
        backup = backups[0]
        assert re.fullmatch(r"work-setup\.json\.bak-\d{8}-\d{6}", backup.name), backup.name
        assert backup.read_bytes() == first_bytes
        assert mode(backup) == 0o600
        assert mode(path) == 0o600
        assert store.load("Work Setup") == make_profile(api_key="sk-test-placeholder-0003", model_name="v2")
        assert store.list_profiles() == ["work-setup"]

    def test_repeated_overwrites_keep_distinct_backups(self, tmp_path):
        store = ProfileStore(root=tmp_path / "store")
        store.save(make_profile(model_name="v1"))
        store.save(make_profile(model_name="v2"))
        store.save(make_profile(model_name="v3"))

        backups = store.backups_for("work-setup")
        assert len(backups) == 2
        assert len({b.name for b in backups}) == 2
        assert store.load("Work Setup").providers["acme"].models["gpt-x"].name == "v3"

    def test_same_timestamp_collision_gets_numeric_suffix(self, tmp_path):
        store = ProfileStore(root=tmp_path / "store")
        store.save(make_profile(model_name="v1"))
        store.save(make_profile(model_name="v2"), timestamp="20260101-120000")
        store.save(make_profile(model_name="v3"), timestamp="20260101-120000")

        names = [b.name for b in store.backups_for("Work Setup")]
        assert names == [
            "work-setup.json.bak-20260101-120000",
            "work-setup.json.bak-20260101-120000-1",
        ]

    def test_overwrite_false_refuses_to_replace(self, tmp_path):
        store = ProfileStore(root=tmp_path / "store")
        path = store.save(make_profile(model_name="v1"))
        before = path.read_bytes()

        with pytest.raises(ProfileExistsError):
            store.save(make_profile(model_name="v2"), overwrite=False)

        assert path.read_bytes() == before
        assert store.backups_for("Work Setup") == []

    def test_explicit_backup_helper(self, tmp_path):
        store = ProfileStore(root=tmp_path / "store")
        assert store.backup("missing") is None

        path = store.save(make_profile())
        backup = store.backup("Work Setup", timestamp="20260101-000000")

        assert backup is not None
        assert backup.name == "work-setup.json.bak-20260101-000000"
        assert backup.read_bytes() == path.read_bytes()
        assert mode(backup) == 0o600
        assert store.load("Work Setup") == make_profile()

    def test_failed_atomic_write_keeps_existing_profile_intact(self, tmp_path, monkeypatch):
        store = ProfileStore(root=tmp_path / "store")
        path = store.save(make_profile(model_name="v1"))
        v1_bytes = path.read_bytes()

        def boom(src, dst):
            raise OSError("simulated rename failure")

        monkeypatch.setattr(storage.os, "replace", boom)
        with pytest.raises(ProfileStorageError, match="failed to write"):
            store.save(make_profile(model_name="v2"))
        monkeypatch.undo()

        assert path.read_bytes() == v1_bytes
        assert store.load("Work Setup").providers["acme"].models["gpt-x"].name == "v1"
        names = sorted(p.name for p in store.profiles_dir.iterdir())
        # Current file plus the pre-overwrite backup; no temp files left behind.
        assert len(names) == 2
        assert sum(".bak-" in n for n in names) == 1
        assert not any(n.endswith(".tmp") for n in names)

    def test_existing_directories_are_tightened_to_0700(self, tmp_path):
        root = tmp_path / "store"
        profiles_dir = root / "profiles"
        profiles_dir.mkdir(parents=True)
        os.chmod(root, 0o755)
        os.chmod(profiles_dir, 0o755)

        ProfileStore(root=root).save(make_profile())

        assert mode(root) == 0o700
        assert mode(profiles_dir) == 0o700


# ---------------------------------------------------------------------------
# Validation and corruption
# ---------------------------------------------------------------------------


class TestValidationAndCorruption:
    def test_invalid_profile_is_rejected_before_writing(self, tmp_path):
        store = ProfileStore(root=tmp_path / "store")
        bad = make_profile(package="@ai-sdk/openai-compatible")

        with pytest.raises(ProfileStorageError, match="package"):
            store.save(bad)

        assert store.list_profiles() == []
        assert not store.profiles_dir.exists()

    def test_invalid_profile_does_not_overwrite_existing(self, tmp_path):
        store = ProfileStore(root=tmp_path / "store")
        path = store.save(make_profile(model_name="v1"))
        before = path.read_bytes()

        with pytest.raises(ProfileStorageError):
            store.save(make_profile(model_name="v2", package=PACKAGE_OPENAI_RESPONSES + "-bogus"))

        assert path.read_bytes() == before
        assert store.backups_for("Work Setup") == []
        assert store.load("Work Setup").providers["acme"].models["gpt-x"].name == "v1"

    def test_profile_with_dangling_model_is_rejected(self, tmp_path):
        store = ProfileStore(root=tmp_path / "store")
        bad = Profile(name="Bad", model="acme/missing", providers={"acme": make_provider()})
        with pytest.raises(ProfileStorageError, match="missing"):
            store.save(bad)

    def test_profile_name_without_alphanumerics_is_rejected(self, tmp_path):
        store = ProfileStore(root=tmp_path / "store")
        with pytest.raises(ProfileStorageError):
            store.save(make_profile(name="!!!"))

    def test_save_requires_profile_instance(self, tmp_path):
        store = ProfileStore(root=tmp_path / "store")
        with pytest.raises(ProfileStorageError):
            store.save({"name": "not a profile"})  # type: ignore[arg-type]

    def test_load_corrupt_json_raises_storage_error(self, tmp_path):
        store = ProfileStore(root=tmp_path / "store")
        store.profiles_dir.mkdir(parents=True)
        (store.profiles_dir / "broken.json").write_text("{oops", encoding="utf-8")
        with pytest.raises(ProfileStorageError, match="not valid JSON"):
            store.load("broken")

    def test_load_json_that_is_not_a_profile_raises_storage_error(self, tmp_path):
        store = ProfileStore(root=tmp_path / "store")
        store.profiles_dir.mkdir(parents=True)
        (store.profiles_dir / "bad.json").write_text(json.dumps({"name": "x"}), encoding="utf-8")
        with pytest.raises(ProfileStorageError, match="not a valid profile"):
            store.load("bad")

    def test_load_all_propagates_corrupt_profile(self, tmp_path):
        store = ProfileStore(root=tmp_path / "store")
        store.save(make_profile("Good"))
        (store.profiles_dir / "zz-broken.json").write_text("[]", encoding="utf-8")
        with pytest.raises(ProfileStorageError):
            store.load_all()


# ---------------------------------------------------------------------------
# Delete
# ---------------------------------------------------------------------------


class TestDelete:
    def test_delete_moves_profile_to_timestamped_backup(self, tmp_path):
        store = ProfileStore(root=tmp_path / "store")
        path = store.save(make_profile())
        content = path.read_bytes()

        backup = store.delete("Work Setup", timestamp="20260101-120000")

        assert backup is not None
        assert backup.name == "work-setup.json.bak-20260101-120000"
        assert backup.read_bytes() == content
        assert mode(backup) == 0o600
        assert not path.exists()
        assert store.exists("Work Setup") is False
        assert store.list_profiles() == []

    def test_delete_missing_returns_none(self, tmp_path):
        store = ProfileStore(root=tmp_path / "store")
        assert store.delete("nobody") is None

    def test_can_save_again_after_delete_without_restoring_old_content(self, tmp_path):
        store = ProfileStore(root=tmp_path / "store")
        store.save(make_profile(model_name="v1"))
        store.delete("Work Setup")
        store.save(make_profile(model_name="v2"))

        assert store.load("Work Setup").providers["acme"].models["gpt-x"].name == "v2"
        assert store.list_profiles() == ["work-setup"]
