"""Download pinned RMBG model files with progress and atomic publication."""

from __future__ import annotations

import hashlib
import logging
import math
import os
import re
import ssl
import time
import uuid
from contextlib import ExitStack
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, Callable
from urllib.parse import quote, urlsplit

from .config_schema import ModelName, SDMatteVariant
from .manifests import load_models_lock
from .model_registry import ModelDescriptor
from .model_store import (
    ModelFiles,
    ModelStoreError,
    SDMatteFiles,
    resolve_model_files,
    resolve_sdmatte_files,
    sha256_file,
    verify_model_files,
)
from .progress import ProgressFactory


class ModelDownloadError(RuntimeError):
    """Raised when a pinned model cannot be downloaded safely."""


@dataclass(frozen=True, slots=True)
class ModelEnsureResult:
    files: ModelFiles
    downloaded: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class SDMatteEnsureResult:
    files: SDMatteFiles
    downloaded: tuple[str, ...]


HttpGet = Callable[..., Any]
logger = logging.getLogger(__name__)


def ensure_model_files(
    model_id: ModelName,
    descriptor: ModelDescriptor,
    model_store: Path,
    *,
    progress_factory: ProgressFactory | None = None,
    http_get: HttpGet | None = None,
) -> ModelEnsureResult:
    """Download missing files and return a fully checksum-verified model set."""

    lock = load_models_lock()["models"][model_id.value]
    files = resolve_model_files(model_store.resolve(), descriptor)
    by_name = _files_by_name(files)
    try:
        verify_model_files(model_id, files, require_all=False)
    except ModelStoreError as exc:
        raise ModelDownloadError(
            "Существующие файлы модели повреждены или относятся к другой версии. "
            "Автоматическая перезапись отключена; проверьте model store вручную."
        ) from exc
    missing = tuple(name for name, path in by_name.items() if not path.is_file())
    if not missing:
        return ModelEnsureResult(files=files, downloaded=())

    download = lock.get("download")
    if not isinstance(download, dict):
        raise ModelDownloadError(
            f"Для модели '{model_id.value}' отсутствует проверенный download manifest."
        )
    repository = str(lock.get("repository") or "")
    revision = str(download.get("revision") or "")
    metadata_by_name = download.get("files")
    if not repository or not revision or not isinstance(metadata_by_name, dict):
        raise ModelDownloadError(
            f"Download manifest модели '{model_id.value}' заполнен не полностью."
        )

    _download_missing(
        missing, by_name, metadata_by_name,
        repository=repository, revision=revision, label=descriptor.display_name,
        progress_factory=progress_factory, http_get=http_get,
    )

    try:
        verify_model_files(model_id, files)
    except ModelStoreError as exc:
        raise ModelDownloadError(
            "Скачанные файлы не прошли итоговую проверку модели."
        ) from exc
    return ModelEnsureResult(files=files, downloaded=missing)


def _model_session():
    """Use system roots alongside Requests' CA bundle for this download only."""
    import requests

    context = ssl.create_default_context()

    class SystemTrustAdapter(requests.adapters.HTTPAdapter):
        def build_connection_pool_key_attributes(self, request, verify, cert=None):
            host, options = super().build_connection_pool_key_attributes(request, verify, cert)
            # Respect an explicit REQUESTS_CA_BUNDLE / CURL_CA_BUNDLE.
            if verify is True:
                options["ssl_context"] = context
            return host, options

    session = requests.Session()
    session.mount("https://", SystemTrustAdapter())
    return session


def _download_sources(url: str) -> tuple[str, ...]:
    """Only mirror raw GitHub files from the same immutable SDMatte commit."""
    match = re.fullmatch(
        r"https://raw\.githubusercontent\.com/1038lab/ComfyUI-RMBG/"
        r"([0-9a-f]{40})/(models/SDMatte/[\w/]+\.py)",
        url,
    )
    if not match:
        return (url, url, url)
    commit, path = match.groups()
    return (
        url,
        f"https://api.github.com/repos/1038lab/ComfyUI-RMBG/contents/{path}?ref={commit}",
        f"https://cdn.jsdelivr.net/gh/1038lab/ComfyUI-RMBG@{commit}/{path}",
    )


def _download_missing(
    missing: tuple[str, ...],
    paths: dict[str, Path],
    metadata: dict[str, Any],
    *,
    repository: str,
    revision: str,
    label: str,
    progress_factory: ProgressFactory | None,
    http_get: HttpGet | None,
    allow_runtime_urls: bool = False,
) -> None:
    """Share one verified HTTPS session across the missing files of a model."""
    with ExitStack() as stack:
        if http_get is None:
            try:
                http_get = stack.enter_context(_model_session()).get
            except ImportError as exc:
                raise ModelDownloadError(
                    "Для автоматического скачивания моделей требуется пакет requests."
                ) from exc
        for name in missing:
            entry = metadata.get(name)
            if not isinstance(entry, dict):
                raise ModelDownloadError(f"В download manifest отсутствует файл '{name}'.")
            if len(str(entry.get("sha256") or "")) != 64 or int(entry.get("size") or 0) <= 0:
                raise ModelDownloadError(
                    f"Для файла '{name}' не зафиксированы SHA-256 и размер."
                )
            # Only SDMatte pins runtime scripts outside its Hugging Face repository.
            url = entry.get("url") if allow_runtime_urls else None
            _download_with_retries(
                url or f"https://huggingface.co/{repository}/resolve/{revision}/{quote(name)}",
                paths[name], entry, progress_factory, http_get, label=label,
            )


def _download_with_retries(
    url: str,
    destination: Path,
    metadata: dict[str, Any],
    progress_factory: ProgressFactory | None,
    http_get: HttpGet,
    *,
    label: str,
) -> None:
    """Restart interrupted transfers, never retry integrity or filesystem errors."""
    from requests import exceptions as network

    sources = _download_sources(url)
    for attempt, source in enumerate(sources):
        host = urlsplit(source).hostname
        get = http_get
        if host == "api.github.com":
            get = partial(http_get, headers={"Accept": "application/vnd.github.raw+json"})
        try:
            _download_file(
                url=source,
                destination=destination,
                expected_hash=str(metadata.get("sha256") or "").casefold(),
                expected_size=int(metadata.get("size") or 0),
                progress_factory=progress_factory,
                http_get=get,
            )
            return
        except ModelDownloadError as exc:
            cause = exc.__cause__
            if isinstance(cause, network.SSLError):
                raise ModelDownloadError(
                    f"{label}: ошибка TLS для {host} ({destination.name}). "
                    "Проверьте доверенные сертификаты и настройки прокси."
                ) from exc
            if isinstance(cause, network.HTTPError):
                status = cause.response.status_code
                if status not in (408, 429, 500, 502, 503, 504) and not (
                    host == "api.github.com" and status == 403
                ):
                    raise
                reason = f"HTTP {status}"
            elif isinstance(cause, (network.ConnectionError, network.Timeout, network.ChunkedEncodingError)):
                reason = type(cause).__name__
            else:
                raise
            if attempt + 1 == len(sources):
                raise ModelDownloadError(
                    f"{label}: не удалось скачать {destination.name} за {len(sources)} попытки "
                    f"({host}, {reason}). Повторите запуск для загрузки недостающих файлов."
                ) from exc
            logger.warning(
                "%s: %s на %s при загрузке %s. Следующая попытка через %s.",
                label, reason, host, destination.name, urlsplit(sources[attempt + 1]).hostname,
            )
            time.sleep(2 ** attempt)


def ensure_sdmatte_files(
    variant: SDMatteVariant,
    model_store: Path,
    *,
    progress_factory: ProgressFactory | None = None,
    http_get: HttpGet | None = None,
) -> SDMatteEnsureResult:
    """Download and verify the selected SDMatte checkpoint and pinned runtime."""

    lock = load_models_lock().get("refiners", {}).get("sdmatte")
    if not isinstance(lock, dict):
        raise ModelDownloadError("models.lock.json не содержит SDMatte manifest.")
    files = resolve_sdmatte_files(model_store.resolve(), variant.value)
    metadata = lock.get("files")
    variants = lock.get("variants")
    if not isinstance(metadata, dict) or not isinstance(variants, dict):
        raise ModelDownloadError("SDMatte manifest заполнен не полностью.")
    weight_name = variants.get(variant.value)
    if not isinstance(weight_name, str):
        raise ModelDownloadError(f"Не описан вариант SDMatte: {variant.value}")
    required_metadata = dict(metadata)
    weight_metadata = lock.get("weights", {}).get(weight_name)
    if not isinstance(weight_metadata, dict):
        raise ModelDownloadError(f"Не описаны веса SDMatte: {weight_name}")
    required_metadata[weight_name] = weight_metadata

    by_name = files.by_relative_path()
    _verify_pinned_paths(by_name, required_metadata, require_all=False)
    missing = tuple(name for name, path in by_name.items() if not path.is_file())
    if not missing:
        return SDMatteEnsureResult(files=files, downloaded=())
    _download_missing(
        missing, by_name, required_metadata,
        repository=str(lock.get("repository") or ""), revision=str(lock.get("revision") or ""),
        label="SDMatte", progress_factory=progress_factory, http_get=http_get,
        allow_runtime_urls=True,
    )
    _verify_pinned_paths(by_name, required_metadata, require_all=True)
    return SDMatteEnsureResult(files=files, downloaded=missing)


def _verify_pinned_paths(
    paths: dict[str, Path],
    metadata: dict[str, Any],
    *,
    require_all: bool,
) -> None:
    mismatches: list[str] = []
    for name, path in paths.items():
        expected = metadata.get(name)
        if not isinstance(expected, dict):
            mismatches.append(f"{name}: отсутствует manifest")
            continue
        if not path.is_file():
            if require_all:
                mismatches.append(f"{name}: файл отсутствует")
            continue
        expected_hash = str(expected.get("sha256") or "").casefold()
        expected_size = int(expected.get("size") or 0)
        if path.stat().st_size != expected_size or sha256_file(path) != expected_hash:
            mismatches.append(f"{name}: размер или SHA-256 не совпадает")
    if mismatches:
        raise ModelDownloadError(
            "Проверка SDMatte не пройдена; существующие файлы не перезаписаны:\n- "
            + "\n- ".join(mismatches)
        )


def _download_file(
    *,
    url: str,
    destination: Path,
    expected_hash: str,
    expected_size: int,
    progress_factory: ProgressFactory | None,
    http_get: HttpGet,
) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(
        f".{destination.name}.{os.getpid()}.{uuid.uuid4().hex}.download"
    )
    progress = None
    unit_size = 1024 * 1024 if expected_size >= 1024 * 1024 else 1
    total_units = math.ceil(expected_size / unit_size)
    unit = "MiB" if unit_size > 1 else "B"
    try:
        progress = (
            progress_factory(
                total=total_units,
                desc=f"Загрузка модели: {destination.name}",
                unit=unit,
            )
            if progress_factory is not None
            else None
        )
        digest = hashlib.sha256()
        written = 0
        reported_units = 0
        with http_get(url, stream=True, timeout=(15, 300)) as response:
            response.raise_for_status()
            with temporary.open("xb") as stream:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    if not chunk:
                        continue
                    stream.write(chunk)
                    digest.update(chunk)
                    written += len(chunk)
                    if progress is not None:
                        current_units = min(written // unit_size, total_units)
                        if current_units > reported_units:
                            progress.update(current_units - reported_units)
                            reported_units = current_units
        if written != expected_size:
            raise ModelDownloadError(
                f"Размер '{destination.name}' после скачивания: {written}; "
                f"ожидалось {expected_size}."
            )
        actual_hash = digest.hexdigest()
        if actual_hash.casefold() != expected_hash:
            raise ModelDownloadError(
                f"SHA-256 '{destination.name}' не совпадает с models.lock.json."
            )
        if progress is not None and reported_units < total_units:
            progress.update(total_units - reported_units)
        _publish_without_overwrite(temporary, destination, expected_hash)
    except ModelDownloadError:
        raise
    except Exception as exc:
        raise ModelDownloadError(
            f"Не удалось скачать '{destination.name}': {exc}"
        ) from exc
    finally:
        temporary.unlink(missing_ok=True)
        if progress is not None:
            progress.close()


def _files_by_name(files: ModelFiles) -> dict[str, Path]:
    return {
        files.weights.name: files.weights,
        files.model_script.name: files.model_script,
        files.config_script.name: files.config_script,
        files.config_json.name: files.config_json,
    }


def _publish_without_overwrite(
    temporary: Path,
    destination: Path,
    expected_hash: str,
) -> None:
    """Atomically publish a same-volume hard link without replacing user data."""

    try:
        os.link(temporary, destination)
    except FileExistsError:
        if destination.is_file() and sha256_file(destination) == expected_hash:
            return
        raise ModelDownloadError(
            f"Файл '{destination}' появился во время загрузки и отличается "
            "от ожидаемого. Он не был перезаписан."
        )
    except OSError as exc:
        raise ModelDownloadError(
            f"Не удалось атомарно опубликовать '{destination.name}': {exc}"
        ) from exc
