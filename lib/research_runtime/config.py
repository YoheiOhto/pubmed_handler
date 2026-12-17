"""Load experiment configuration and check upstream paths."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from glob import glob, has_magic
from hashlib import sha256
import json
import os
from pathlib import Path
import re
from typing import Any


_VARIABLE = re.compile(r"\$\$|\$\{([A-Za-z_][A-Za-z0-9_]*)\}|\$([A-Za-z_][A-Za-z0-9_]*)")


class ConfigError(KeyError):
    """An invalid configuration or an unresolved configuration reference."""


@dataclass(frozen=True)
class LoadedConfig:
    """Configuration data, source path, and raw and canonical SHA-256 hashes."""

    data: dict
    path: str
    sha256: str
    expanded_sha256: str


class _ExpandedString(str):
    """Retain original path classification and prevent a second expansion."""

    was_path: bool


def _looks_like_path(value: str) -> bool:
    return "/" in value or value.startswith(("$", "~"))


def _expand_string(value: str, environ: Mapping[str, str], path: str) -> str:
    if isinstance(value, _ExpandedString):
        return value

    def substitute(match: re.Match[str]) -> str:
        if match[0] == "$$":
            return "$"
        name = match[1] or match[2]
        try:
            return environ[name]
        except KeyError:
            raise ConfigError(f"Undefined variable {name} at {path or '<root>'}") from None

    expanded, count = _VARIABLE.subn(substitute, value)
    if not count:
        return value
    result = _ExpandedString(expanded)
    result.was_path = _looks_like_path(value)
    return result


def _children(value: object, path: str) -> Iterator[tuple[Any, Any, str]]:
    if isinstance(value, Mapping):
        for key, child in value.items():
            yield key, child, f"{path}.{key}" if path else str(key)
    elif isinstance(value, list):
        for index, child in enumerate(value):
            yield index, child, f"{path}[{index}]"


def expand_variables(value: Any, environ: Mapping[str, str] | None = None) -> Any:
    """Expand shell-style variable references in values, without modifying the input.

    Args:
        value: A mapping, list, or scalar. Mapping keys are preserved.
        environ: Variable values, defaulting to the process environment.

    Returns:
        The expanded structure. Double dollar signs become single literal dollars.

    Raises:
        ConfigError: A referenced variable is undefined.
    """
    variables = os.environ if environ is None else environ

    def expand(item: Any, path: str) -> Any:
        if isinstance(item, Mapping):
            return {key: expand(child, child_path) for key, child, child_path in _children(item, path)}
        if isinstance(item, list):
            return [expand(child, child_path) for _, child, child_path in _children(item, path)]
        if isinstance(item, str):
            return _expand_string(item, variables, path)
        return item

    return expand(value, "")


def load_config(
    path: str | os.PathLike[str],
    environ: Mapping[str, str] | None = None,
    *,
    expand: bool = True,
) -> LoadedConfig:
    """Load JSON or YAML and hash the source and effective configuration.

    Args:
        path: Path to a UTF-8 JSON or YAML file.
        environ: Variable values used when expansion is enabled.
        expand: Whether to expand variables before computing the canonical hash.

    Returns:
        The loaded mapping and its provenance.

    Raises:
        ConfigError: The file cannot be loaded as a JSON-compatible mapping.
    """
    source = Path(path)
    suffix = source.suffix.lower()
    if suffix not in {".json", ".yaml", ".yml"}:
        raise ConfigError(f"Unsupported config extension: {source}")
    try:
        raw = source.read_bytes()
        content = raw.decode("utf-8")
        if suffix == ".json":
            data = json.loads(content)
        else:
            try:
                import yaml
            except ModuleNotFoundError as error:
                if error.name != "yaml":
                    raise
                raise ConfigError("PyYAML is required to load YAML config files") from error
            try:
                data = yaml.safe_load(content)
            except yaml.YAMLError as error:
                raise ConfigError(f"Invalid YAML config: {source}: {error}") from error
        if not isinstance(data, dict):
            raise ConfigError(f"Config must be a mapping: {source}")
        if expand:
            data = expand_variables(data, environ)
        canonical = json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        canonical_bytes = canonical.encode("utf-8")
    except (OSError, ValueError, TypeError, RecursionError) as error:
        raise ConfigError(f"Cannot load config {source}: {error}") from error
    return LoadedConfig(data, str(source), sha256(raw).hexdigest(), sha256(canonical_bytes).hexdigest())


def check_upstream(
    config: Mapping,
    *,
    key: str = "upstream",
    expected_missing: tuple[str, ...] = ("upstream_expected_missing",),
) -> dict[str, list[str]]:
    """Check upstream paths and report their dotted keys relative to the section.

    Args:
        config: Configuration mapping. Relative paths use the current directory.
        key: Name of the upstream mapping.
        expected_missing: Config keys containing lists of permitted missing entries.
            A listed parent key covers its descendants.

    Returns:
        Lists of present, missing, and expected-missing upstream keys.

    Raises:
        ConfigError: An upstream path is unexpectedly missing or a section is invalid.
    """
    upstream = config.get(key)
    if upstream is not None and not isinstance(upstream, Mapping):
        raise ConfigError(f"{key} must be a mapping")

    exceptions = []
    for name in expected_missing:
        entries = config.get(name, [])
        if not isinstance(entries, list) or not all(isinstance(item, str) and item for item in entries):
            raise ConfigError(f"{name} must be a list of upstream keys")
        exceptions.extend(entries)

    def covers(parent: str, path: str) -> bool:
        return path == parent or path.startswith((parent + ".", parent + "["))

    def paths(value: object, path: str) -> Iterator[tuple[str, str]]:
        if isinstance(value, str):
            is_path = value.was_path if isinstance(value, _ExpandedString) else _looks_like_path(value)
            if is_path:
                yield path, value
        for _, child, child_path in _children(value, path):
            yield from paths(child, child_path)

    path_entries = list(paths(upstream, ""))
    for exception in exceptions:
        if not any(covers(exception, path) for path, _ in path_entries):
            raise ConfigError(f"Unknown upstream path in expected-missing list: {exception}")

    result: dict[str, list[str]] = {"present": [], "missing": [], "expected_missing": []}
    failures = []
    for path, value in path_entries:
        try:
            expanded = os.path.expanduser(_expand_string(value, os.environ, f"{key}.{path}"))
            exists = bool(expanded) and (bool(glob(expanded)) if has_magic(expanded) else Path(expanded).exists())
            reason = f"path does not exist: {expanded!r}"
        except ConfigError as error:
            exists = False
            reason = str(error.args[0])
        if exists:
            result["present"].append(path)
        elif any(covers(exception, path) for exception in exceptions):
            result["expected_missing"].append(path)
        else:
            result["missing"].append(path)
            failures.append(f"{key}.{path}: {reason}")
    if failures:
        raise ConfigError("Missing upstream paths: " + "; ".join(failures))
    return result
