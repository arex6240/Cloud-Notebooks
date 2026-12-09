"""Tests for plug-and-play setup CLI and kernel metadata fallback."""

from __future__ import annotations

import json
from pathlib import Path

import httpx

from src.manager import _load_kernel_metadata
from src.setup import main, parse_env_file, run_setup


def _clear_kaggle_env(tmp_path: Path, monkeypatch) -> None:
    for var in (
        "KAGGLE_USERNAME",
        "KAGGLE_KEY",
        "KAGGLE_API_TOKEN",
        "KAGGLE_KERNEL_SLUG",
        "KAGGLE_MODEL_SLUG",
        "KAGGLE_ENDPOINT_DATASET",
        "KAGGLE_COLAB_ENDPOINT_DATASET",
        "KAGGLE_KERNEL_REF",
        "HOST",
        "PORT",
    ):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "empty_home")


def test_non_interactive_setup_writes_env_metadata_and_registry(tmp_path: Path, monkeypatch) -> None:
    _clear_kaggle_env(tmp_path, monkeypatch)
    env_path = tmp_path / ".env"
    providers_path = tmp_path / ".local" / "providers.json"
    metadata_path = tmp_path / "kaggle" / "kernel-metadata.json"

    rc = main(
        [
            "--non-interactive",
            "--offline",
            "--username",
            "alice",
            "--token",
            "KGAT_demo_token",
            "--env-path",
            str(env_path),
            "--providers-path",
            str(providers_path),
            "--metadata-path",
            str(metadata_path),
        ]
    )
    assert rc == 0

    parsed = parse_env_file(env_path)
    assert parsed["KAGGLE_USERNAME"] == "alice"
    assert parsed["KAGGLE_API_TOKEN"] == "KGAT_demo_token"
    assert parsed["KAGGLE_KERNEL_SLUG"] == "qwen3-14b-abliterated-server"

    meta = json.loads(metadata_path.read_text(encoding="utf-8"))
    assert meta["id"] == "alice/qwen3-14b-abliterated-server"

    reg = json.loads(providers_path.read_text(encoding="utf-8"))
    assert reg == {"default": "kaggle", "active": "kaggle", "providers": {}}


def test_setup_preserves_existing_providers_and_extra_env_vars(tmp_path: Path, monkeypatch) -> None:
    _clear_kaggle_env(tmp_path, monkeypatch)
    env_path = tmp_path / ".env"
    providers_path = tmp_path / ".local" / "providers.json"
    metadata_path = tmp_path / "kaggle" / "kernel-metadata.json"

    env_path.write_text("PORT=9000\nCUSTOM_FLAG=keep_me\n", encoding="utf-8")
    providers_path.parent.mkdir(parents=True, exist_ok=True)
    existing_reg = {
        "default": "kaggle",
        "active": "colab",
        "providers": {"colab": {"base_url": "https://colab.test/v1", "api_key": "k"}},
    }
    providers_path.write_text(json.dumps(existing_reg), encoding="utf-8")

    rc = main(
        [
            "--non-interactive",
            "--offline",
            "--username",
            "alice",
            "--key",
            "legacy_key_123",
            "--env-path",
            str(env_path),
            "--providers-path",
            str(providers_path),
            "--metadata-path",
            str(metadata_path),
        ]
    )
    assert rc == 0

    parsed = parse_env_file(env_path)
    assert parsed["PORT"] == "9000"
    assert parsed["CUSTOM_FLAG"] == "keep_me"
    assert parsed["KAGGLE_KEY"] == "legacy_key_123"
    assert json.loads(providers_path.read_text(encoding="utf-8")) == existing_reg


def test_interactive_setup_prompts_when_missing(tmp_path: Path, monkeypatch) -> None:
    _clear_kaggle_env(tmp_path, monkeypatch)
    env_path = tmp_path / ".env"
    providers_path = tmp_path / ".local" / "providers.json"
    metadata_path = tmp_path / "kaggle" / "kernel-metadata.json"

    rc = run_setup(
        env_path=env_path,
        providers_path=providers_path,
        metadata_path=metadata_path,
        offline=True,
        input_fn=lambda _prompt: "bob",
        secret_fn=lambda _prompt: "KGAT_interactive_tok",
    )
    assert rc == 0

    parsed = parse_env_file(env_path)
    assert parsed["KAGGLE_USERNAME"] == "bob"
    assert parsed["KAGGLE_API_TOKEN"] == "KGAT_interactive_tok"
    meta = json.loads(metadata_path.read_text(encoding="utf-8"))
    assert meta["id"] == "bob/qwen3-14b-abliterated-server"


def test_non_interactive_fails_without_credentials(tmp_path: Path, monkeypatch) -> None:
    _clear_kaggle_env(tmp_path, monkeypatch)
    rc = main(
        [
            "--non-interactive",
            "--offline",
            "--env-path",
            str(tmp_path / ".env"),
            "--providers-path",
            str(tmp_path / "providers.json"),
            "--metadata-path",
            str(tmp_path / "kernel-metadata.json"),
        ]
    )
    assert rc == 1


def test_check_mode_offline_and_online(tmp_path: Path, monkeypatch) -> None:
    _clear_kaggle_env(tmp_path, monkeypatch)
    env_path = tmp_path / ".env"
    providers_path = tmp_path / "providers.json"
    metadata_path = tmp_path / "kernel-metadata.json"

    assert (
        main(
            [
                "--check",
                "--offline",
                "--env-path",
                str(env_path),
                "--providers-path",
                str(providers_path),
                "--metadata-path",
                str(metadata_path),
            ]
        )
        == 1
    )

    assert (
        main(
            [
                "--non-interactive",
                "--offline",
                "--username",
                "alice",
                "--token",
                "KGAT_demo",
                "--env-path",
                str(env_path),
                "--providers-path",
                str(providers_path),
                "--metadata-path",
                str(metadata_path),
            ]
        )
        == 0
    )

    assert (
        main(
            [
                "--check",
                "--offline",
                "--env-path",
                str(env_path),
                "--providers-path",
                str(providers_path),
                "--metadata-path",
                str(metadata_path),
            ]
        )
        == 0
    )

    def fake_get(url: str, params=None, headers=None, auth=None, timeout=15.0):
        if url.endswith("/kernels/status"):
            return httpx.Response(200, json={"status": "complete"})
        return httpx.Response(200, json=[])

    monkeypatch.setattr(httpx, "get", fake_get)
    assert (
        main(
            [
                "--check",
                "--env-path",
                str(env_path),
                "--providers-path",
                str(providers_path),
                "--metadata-path",
                str(metadata_path),
            ]
        )
        == 0
    )


def test_setup_with_push_calls_kaggle_push_api(tmp_path: Path, monkeypatch) -> None:
    _clear_kaggle_env(tmp_path, monkeypatch)
    pushed: list[dict] = []

    def fake_get(url: str, params=None, headers=None, auth=None, timeout=15.0):
        if url.endswith("/kernels/list"):
            return httpx.Response(200, json=[])
        return httpx.Response(403, json={"code": 403})

    def fake_post(url: str, json=None, headers=None, auth=None, timeout=60.0):
        pushed.append({"url": url, "json": json, "headers": headers})
        return httpx.Response(200, json={"ref": json["slug"]})

    monkeypatch.setattr(httpx, "get", fake_get)
    monkeypatch.setattr(httpx, "post", fake_post)

    rc = main(
        [
            "--non-interactive",
            "--username",
            "alice",
            "--token",
            "KGAT_demo",
            "--push",
            "--env-path",
            str(tmp_path / ".env"),
            "--providers-path",
            str(tmp_path / "providers.json"),
            "--metadata-path",
            str(tmp_path / "kernel-metadata.json"),
        ]
    )
    assert rc == 0
    assert len(pushed) == 1
    assert pushed[0]["url"] == "https://www.kaggle.com/api/v1/kernels/push"
    assert pushed[0]["json"]["slug"] == "alice/qwen3-14b-abliterated-server"
    assert pushed[0]["headers"] == {"Authorization": "Bearer KGAT_demo"}


def test_load_kernel_metadata_falls_back_to_template(tmp_path: Path) -> None:
    tpl = {"id": "your-kaggle-username/qwen3-14b-abliterated-server", "title": "Test"}
    (tmp_path / "kernel-metadata.template.json").write_text(json.dumps(tpl), encoding="utf-8")
    assert _load_kernel_metadata(tmp_path) == tpl
