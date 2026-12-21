# -*- coding: utf-8 -*-
"""Middleware that presents file artifacts as ``DATA_BLOCK_*`` events.

Inspired by Octop's thread-artifact handling: whenever a successful
file-producing tool call (``Write``, ``Edit``, MCP ``write_file`` /
``add_file``, ``send_file`` ...) finishes, the produced workspace file is
extracted from the tool call arguments / result metadata, read through
the workspace backend, and emitted onto the reply stream as a
:class:`~agentscope.message.DataBlock` (``DATA_BLOCK_START`` +
``DATA_BLOCK_DELTA`` + ``DATA_BLOCK_END``).  Front-ends can therefore
render or download the artifact without re-reading the workspace.

Subclass and override :meth:`PresentArtifactMiddleware.present_artifact`
to customize how a file is loaded or presented (for example, returning a
``DataBlock`` backed by a signed download URL instead of inline base64).
"""
from __future__ import annotations

import base64
import hashlib
import json
import mimetypes
import os
import posixpath
import re
from collections.abc import (
    AsyncGenerator,
    Callable,
    Iterable,
    Mapping,
    Sequence,
)
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import unquote

import aiofiles
from pydantic import BaseModel

from .._logging import logger
from ..event import (
    DataBlockDeltaEvent,
    DataBlockEndEvent,
    DataBlockStartEvent,
    ToolCallDeltaEvent,
    ToolCallStartEvent,
    ToolResultEndEvent,
    ToolResultStartEvent,
    ToolResultTextDeltaEvent,
)
from ..message import (
    Base64Source,
    DataBlock,
    TextBlock,
    ToolCallBlock,
    ToolResultBlock,
    ToolResultState,
    URLSource,
)
from ._base import MiddlewareBase

if TYPE_CHECKING:
    from ..agent import Agent
    from ..tool import BackendBase


#: Tools (matched by base name, case-insensitively) whose successful
#: output is treated as a workspace file artifact.  Mirrors Octop's
#: artifact tools and AgentScope's built-in ``Write`` / ``Edit`` tools,
#: plus common MCP / custom file-producing tool names.
DEFAULT_ARTIFACT_TOOL_NAMES = frozenset(
    {
        "write",
        "edit",
        "write_file",
        "edit_file",
        "add_file",
        "add_files",
        "create_file",
        "append_file",
        "apply_patch",
        "save_file",
        "upload_file",
        "send_file",
        "send_file_to_user",
        "desktop_screenshot",
        "mobile_screenshot",
        # Compact spellings of the same tools (camelCase / concatenated
        # names collapse to these once lower-cased).
        "writefile",
        "editfile",
        "addfile",
        "addfiles",
        "createfile",
        "appendfile",
        "applypatch",
        "savefile",
        "uploadfile",
        "sendfile",
        "sendfiletouser",
        "desktopscreenshot",
        "mobilescreenshot",
    },
)

#: Argument / metadata keys that carry a file path.
_PATH_KEYS = (
    "file_path",
    "path",
    "filepath",
    "filename",
    "file_name",
    "dest",
    "destination",
    "target_path",
    "output_path",
    "artifact_path",
    "save_path",
    "files",
    "paths",
)

_PATH_EXT_RE = re.compile(r"\.[A-Za-z][A-Za-z0-9._+-]{0,11}$")

#: Fallback path scanner for tool results that only mention the file in
#: their text (custom tools, or ``Write`` / ``Edit`` on a backend that
#: does not attach path metadata).
_TEXT_PATH_RE = re.compile(
    r"(?<![\w.-])"
    r"((?:/|\.{1,2}/)?[\w@%+~-]+(?:/[\w@%+~.-]+)*\.[A-Za-z][\w.+-]{0,11})"
    r"(?![\w.-])",
)

_FILE_URL_RE = re.compile(r"file://[^\s\"'<>]+")

#: Workspace-internal directories that must never surface as artifacts.
_INTERNAL_DIRS = frozenset({"skills", "sessions", "_builtin_skills"})

_INTERNAL_DOTS = frozenset({".skills", ".mcp", ".agentscope", ".git"})

#: Default ceiling on one presented file.  ``present_artifact`` holds the
#: whole payload in memory (base64-inflated on the wire), so a file above
#: this is skipped rather than flooding the event stream.
DEFAULT_MAX_ARTIFACT_BYTES = 10 * 1024 * 1024

#: Default alpha-api file service base URL, used when an artifact
#: upload service is not explicitly configured.
DEFAULT_FILE_SERVICE_URL = "http://127.0.0.1:5001"

#: Default social user id passed to the file service upload endpoints.
DEFAULT_FILE_SERVICE_UID = 1001


class ArtifactRef(BaseModel):
    """One workspace file artifact to present."""

    path: str
    """Normalized absolute (or workspace-rooted) path of the file."""

    name: str = ""
    """Display name (the basename of :attr:`path`)."""

    media_type: str = "application/octet-stream"
    """MIME type inferred from the file name."""

    tool_name: str = ""
    """Name of the tool that produced the artifact."""

    tool_call_id: str = ""
    """Id of the tool call that produced the artifact."""

    agent_id: str = ""
    """Producer agent id / name, when known."""

    url: str = ""
    """Download URL, when the artifact was uploaded to a file service."""

    file_id: str = ""
    """File-service id, when the artifact was uploaded to a file service."""


def _tool_base_name(name: str) -> str:
    """Return the unprefixed, lower-cased tool name.

    Handles the naming schemes used by AgentScope: MCP tools are exposed
    as ``mcp__<server>__<tool>`` and grouped tools may carry a
    ``group/tool`` prefix.
    """
    base = (name or "").strip().replace("\\", "/").rsplit("/", 1)[-1]
    if "__" in base:
        base = base.rsplit("__", 1)[-1]
    return base.lower()


def is_artifact_tool_name(
    name: str | None,
    tool_names: Iterable[str] | None = None,
) -> bool:
    """Whether *name* is a file-producing tool.

    Args:
        name (`str | None`):
            The tool name as it appears on the tool call.
        tool_names (`Iterable[str] | None`, optional):
            Override the default set of artifact tool names.

    Returns:
        `bool`: True when the tool's successful result should be
        presented as an artifact.
    """
    names = (
        DEFAULT_ARTIFACT_TOOL_NAMES
        if tool_names is None
        else frozenset(_tool_base_name(str(n)) for n in tool_names)
    )
    return _tool_base_name(name or "") in names


def _workspace_base(workspace_dir: str | Path | None) -> str:
    """Normalize the workspace root into a posix string."""
    if workspace_dir is None:
        return ""
    base = str(workspace_dir).replace("\\", "/").rstrip("/")
    return "" if base in {"", "/"} else base


def _is_absolute_path(path: str) -> bool:
    """Whether *path* is absolute on posix or Windows."""
    return posixpath.isabs(path) or bool(re.match(r"^[A-Za-z]:/", path))


def _is_artifact_path(path: str, base: str) -> bool:
    """Reject directories, extension-less names, and internal files."""
    parts = [part for part in path.split("/") if part]
    if not parts:
        return False
    name = parts[-1]
    if name in {".", ".."} or not _PATH_EXT_RE.search(name):
        return False
    if any(part in _INTERNAL_DOTS for part in parts):
        return False
    if base and path.startswith(base + "/"):
        relative = path[len(base) + 1 :]
    else:
        relative = path
    first = relative.split("/", 1)[0]
    return first not in _INTERNAL_DIRS


def normalize_artifact_path(
    path: str,
    workspace_dir: str | Path | None = None,
) -> str:
    """Normalize *path* into a stable, workspace-scoped artifact path.

    Absolute paths are kept as-is; relative paths are joined under
    *workspace_dir*.  No filesystem I/O is performed — the path may live
    inside a sandbox that the host cannot resolve.

    Args:
        path (`str`):
            The raw path taken from tool arguments, metadata, or output.
        workspace_dir (`str | Path | None`, optional):
            The workspace root used to resolve relative paths.  When
            omitted, relative paths are discarded.

    Returns:
        `str`: The normalized path, or ``""`` when *path* is not a
        user-facing file artifact.
    """
    raw = (path or "").strip().strip("\"'`")
    if not raw:
        return ""
    if raw.startswith("file://"):
        raw = raw[len("file://") :]
        if raw.startswith("localhost/"):
            raw = raw[len("localhost") :]
        raw = unquote(raw)
    raw = raw.replace("\\", "/")
    if raw.startswith(("http://", "https://", "<")):
        return ""

    base = _workspace_base(workspace_dir)
    if not _is_absolute_path(raw):
        if not base:
            return ""
        raw = posixpath.join(base, raw)

    normalized = posixpath.normpath(raw)
    if not _is_artifact_path(normalized, base):
        return ""
    return normalized


def _dedupe_key(path: str) -> str:
    """The key used to dedupe an artifact path within one tool call."""
    value = (path or "").strip()
    return value.casefold() if os.name == "nt" else value


def _dedupe_paths(paths: Sequence[str]) -> list[str]:
    """Drop empty values and duplicates, preserving first occurrence."""
    out: list[str] = []
    seen: set[str] = set()
    for path in paths:
        if not path:
            continue
        key = _dedupe_key(path)
        if key in seen:
            continue
        seen.add(key)
        out.append(path)
    return out


def _paths_from_value(
    value: Any,
    workspace_dir: str | Path | None,
) -> list[str]:
    """Collect normalized paths from a tool-argument value."""
    if isinstance(value, str):
        normalized = normalize_artifact_path(value, workspace_dir)
        return [normalized] if normalized else []
    if isinstance(value, Mapping):
        return _paths_from_mapping(value, workspace_dir)
    if isinstance(value, (list, tuple, set)):
        out: list[str] = []
        for item in value:
            out.extend(_paths_from_value(item, workspace_dir))
        return out
    return []


def _paths_from_mapping(
    data: Mapping[str, Any] | None,
    workspace_dir: str | Path | None,
) -> list[str]:
    """Collect path-valued keys from tool arguments or result metadata."""
    if not isinstance(data, Mapping):
        return []
    out: list[str] = []
    for key in _PATH_KEYS:
        if key in data:
            out.extend(_paths_from_value(data[key], workspace_dir))
    return out


def _content_text(
    content: Sequence[TextBlock | DataBlock] | str | None,
) -> str:
    """Flatten a tool result into text for the fallback path scan."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    chunks: list[str] = []
    for block in content:
        if isinstance(block, TextBlock):
            chunks.append(block.text)
    return "\n".join(chunks)


def _paths_from_text(
    text: str,
    workspace_dir: str | Path | None,
) -> list[str]:
    """Scan tool output text for path-like tokens."""
    if not text:
        return []
    out: list[str] = [
        normalize_artifact_path(match.group(0), workspace_dir)
        for match in _FILE_URL_RE.finditer(text)
    ]
    out.extend(
        normalize_artifact_path(match.group(1), workspace_dir)
        for match in _TEXT_PATH_RE.finditer(text)
    )
    return out


def extract_artifact_paths(
    *,
    tool_name: str,
    args: Mapping[str, Any] | None = None,
    metadata: Mapping[str, Any] | None = None,
    content: Sequence[TextBlock | DataBlock] | str | None = None,
    workspace_dir: str | Path | None = None,
    tool_names: Iterable[str] | None = None,
) -> list[str]:
    """Extract artifact paths from one successful tool call.

    Structured paths (result metadata first, then tool arguments) win;
    the textual scan is only a fallback so ordinary result text does not
    flood the artifact list.

    Args:
        tool_name (`str`):
            The tool name from the tool call.
        args (`Mapping[str, Any] | None`, optional):
            Parsed tool-call arguments.
        metadata (`Mapping[str, Any] | None`, optional):
            The final tool result metadata.
        content (`Sequence[TextBlock | DataBlock] | str | None`, optional):
            The final tool result content, used for the fallback scan.
        workspace_dir (`str | Path | None`, optional):
            The workspace root used to resolve relative paths.
        tool_names (`Iterable[str] | None`, optional):
            Override the default artifact tool set.

    Returns:
        `list[str]`: Normalized, de-duplicated artifact paths.
    """
    if not is_artifact_tool_name(tool_name, tool_names):
        return []

    structured = _dedupe_paths(
        _paths_from_mapping(metadata, workspace_dir),
    )
    if structured:
        return structured

    structured = _dedupe_paths(_paths_from_mapping(args, workspace_dir))
    if structured:
        return structured

    return _dedupe_paths(
        _paths_from_text(_content_text(content), workspace_dir),
    )


def _parse_tool_input(raw: Any) -> Mapping[str, Any] | None:
    """Parse the raw JSON string of a :class:`ToolCallBlock`."""
    if isinstance(raw, Mapping):
        return raw
    if not isinstance(raw, str) or not raw.strip():
        return None
    try:
        parsed = json.loads(raw)
    except (TypeError, ValueError):
        return None
    return parsed if isinstance(parsed, Mapping) else None


def _make_artifact_ref(
    path: str,
    *,
    tool_name: str,
    tool_call_id: str,
    agent_id: str,
) -> ArtifactRef:
    """Build the :class:`ArtifactRef` for one normalized path."""
    name = posixpath.basename(path) or path
    media_type = mimetypes.guess_type(name)[0] or "application/octet-stream"
    return ArtifactRef(
        path=path,
        name=name,
        media_type=media_type,
        tool_name=tool_name,
        tool_call_id=tool_call_id,
        agent_id=agent_id,
    )


_INVALID_FILENAME_CHARS_RE = re.compile(r'[\\/:*?"<>|]')


def _safe_upload_name(name: str) -> str:
    """Normalize *name* into a filename accepted by the file service."""
    cleaned = _INVALID_FILENAME_CHARS_RE.sub("_", (name or "").strip())
    if not cleaned:
        cleaned = "artifact"
    if not _PATH_EXT_RE.search(cleaned):
        cleaned += ".bin"
    return cleaned[:200]


def _uploaded_file_ref(info: Any) -> tuple[str, str]:
    """Extract ``(url, file_id)`` from a file-service response payload."""
    if not isinstance(info, Mapping):
        raise TypeError("file service returned no file info")
    url = str(info.get("url") or "")
    file_id = str(info.get("file_id") or "")
    if not url or not file_id:
        raise RuntimeError("file service returned incomplete file info")
    return url, file_id


def _find_tool_call_block(
    agent: "Agent",
    tool_call_id: str,
) -> ToolCallBlock | None:
    """Locate the tool call block in ``agent.state.context`` by id."""
    state = getattr(agent, "state", None)
    context = getattr(state, "context", None) or []
    for msg in reversed(context):
        content = getattr(msg, "content", None) or []
        if not isinstance(content, list):
            continue
        for block in reversed(content):
            if isinstance(block, ToolCallBlock) and block.id == tool_call_id:
                return block
    return None


def _find_tool_result_block(
    agent: "Agent",
    tool_call_id: str,
) -> ToolResultBlock | None:
    """Locate the tool result block in ``agent.state.context`` by id."""
    state = getattr(agent, "state", None)
    context = getattr(state, "context", None) or []
    for msg in reversed(context):
        content = getattr(msg, "content", None) or []
        if not isinstance(content, list):
            continue
        for block in reversed(content):
            if isinstance(block, ToolResultBlock) and block.id == tool_call_id:
                return block
    return None


class PresentArtifactMiddleware(MiddlewareBase):
    """Present files produced by successful tool calls as data blocks.

    Hooks ``on_reply``: tool call events are tracked per ``tool_call_id``
    to recover the call arguments and result text, and on each successful
    :class:`~agentscope.event.ToolResultEndEvent` of a file-producing tool
    the artifact paths are extracted (Octop-style), read through the
    workspace backend, and emitted as ``DATA_BLOCK_START`` /
    ``DATA_BLOCK_DELTA`` / ``DATA_BLOCK_END`` events after the tool
    result event.

    Failed, denied, and interrupted tool calls are ignored.  Tool calls
    that produce more than one file emit one data block per file.  A
    file that cannot be read (or exceeds *max_bytes*) is skipped with a
    warning, never failing the reply.

    When *file_service_url* and *file_service_uid* are given, each
    artifact is optionally uploaded to the alpha-api file service first
    (``/social/api/user/file/upload/init`` → presigned ``PUT`` →
    ``/social/api/user/file/upload/complete``).  The returned URL is put
    on the emitted ``DataBlock``'s ``URLSource`` and the ``file_id`` is
    attached to the artifact metadata of the ``DATA_BLOCK_*`` events.
    Any upload failure falls back to inline base64 presentation.

    Example:
        ```python
        agent = Agent(
            ...,
            middlewares=[
                PresentArtifactMiddleware(
                    workspace_dir=workspace.workdir,
                    backend=workspace.get_backend(),
                ),
            ],
        )
        ```
    """

    def __init__(
        self,
        *,
        workspace_dir: str | Path | None = None,
        workspace: Any | None = None,
        backend: "BackendBase | None" = None,
        agent_id: str = "",
        tool_names: Iterable[str] | None = None,
        extra_tool_names: Iterable[str] = (),
        max_bytes: int = DEFAULT_MAX_ARTIFACT_BYTES,
        metadata_key: str = "artifact",
        file_service_url: str = DEFAULT_FILE_SERVICE_URL,
        file_service_uid: int | str | None = DEFAULT_FILE_SERVICE_UID,
        file_service_scene: str = "artifact",
        file_service_timeout: float = 30.0,
    ) -> None:
        """Bind the workspace, artifact tool policy, and size limit.

        Args:
            workspace_dir (`str | Path | None`, optional):
                Root used to resolve relative artifact paths.  When
                omitted, inherited from *workspace*'s ``workdir``.
            workspace (`Any | None`, optional):
                Workspace handle.  Used for its ``workdir`` and, when
                *backend* is omitted, its ``get_backend()`` so sandboxed
                files can be read through the same backend the tools
                wrote through.
            backend (`BackendBase | None`, optional):
                Backend used to read artifact bytes.  When omitted and
                no *workspace* is given, the local filesystem is used.
            agent_id (`str`, optional):
                Producer id stamped on the artifact metadata.  Defaults
                to the agent's name at present time.
            tool_names (`Iterable[str] | None`, optional):
                Replace the default artifact tool set.
            extra_tool_names (`Iterable[str]`, optional):
                Additional tool names appended to the default set.
            max_bytes (`int`, optional):
                Files larger than this are skipped.  ``<= 0`` disables
                the limit.
            metadata_key (`str`, optional):
                Key under which the artifact metadata is attached to the
                emitted ``DATA_BLOCK_*`` events.
            file_service_url (`str`, optional):
                Base URL of the alpha-api file service.  Defaults to
                ``DEFAULT_FILE_SERVICE_URL``.  When non-empty together
                with *file_service_uid*, artifacts are uploaded through
                the presigned-upload flow and emitted as ``URLSource``
                blocks carrying the returned URL and ``file_id``;
                otherwise (or when set to an empty string) the bytes are
                emitted inline as base64.
            file_service_uid (`int | str | None`, optional):
                Social app user id passed to the file service upload
                endpoints.  Defaults to ``DEFAULT_FILE_SERVICE_UID``;
                required when *file_service_url* is set.
            file_service_scene (`str`, optional):
                Upload scene directory (``artifact`` / ``activity`` /
                ``moment`` / ``sound`` / ``goodprice`` / ``bug`` /
                ``profile``).
            file_service_timeout (`float`, optional):
                Timeout in seconds for each file-service HTTP request.
        """
        file_service_url = (file_service_url or "").strip()
        if file_service_url and file_service_uid is None:
            raise ValueError(
                "file_service_uid is required when file_service_url is set",
            )
        self._file_service_url = file_service_url.rstrip("/")
        self._file_service_uid = file_service_uid
        self._file_service_scene = (file_service_scene or "artifact").strip()
        self._file_service_timeout = float(file_service_timeout)
        if workspace_dir is None and workspace is not None:
            workspace_dir = getattr(workspace, "workdir", None)
        if backend is None and workspace is not None:
            getter = getattr(workspace, "get_backend", None)
            if callable(getter):
                try:
                    backend = getter()
                except Exception:  # pylint: disable=broad-except
                    backend = None

        self._workspace_dir = _workspace_base(workspace_dir) or None
        self._backend = backend
        self._agent_id = (agent_id or "").strip()
        self._max_bytes = int(max_bytes)
        self._metadata_key = (metadata_key or "artifact").strip() or "artifact"

        if tool_names is None:
            names = set(DEFAULT_ARTIFACT_TOOL_NAMES)
            names.update(_tool_base_name(str(n)) for n in extra_tool_names)
        else:
            names = {_tool_base_name(str(n)) for n in tool_names}
        self._tool_names = frozenset(name for name in names if name)

    async def on_reply(  # type: ignore[override]
        self,
        agent: "Agent",
        input_kwargs: dict,
        next_handler: Callable[..., AsyncGenerator],
    ) -> AsyncGenerator:
        """Observe reply events and emit data blocks for new artifacts.

        Args:
            agent (`Agent`):
                The executing agent.
            input_kwargs (`dict`):
                The reply inputs.
            next_handler (`Callable[..., AsyncGenerator]`):
                The downstream middleware or core reply logic.

        Yields:
            `AgentEvent | Msg`: Downstream items, followed by the
            artifact ``DATA_BLOCK_*`` events of successful tool calls.
        """
        raw_args: dict[str, str] = {}
        tool_names: dict[str, str] = {}
        result_text: dict[str, list[str]] = {}

        async for evt in next_handler(**input_kwargs):
            artifacts: list[ArtifactRef] = []

            if isinstance(evt, ToolCallStartEvent):
                tool_names[evt.tool_call_id] = evt.tool_call_name
            elif isinstance(evt, ToolCallDeltaEvent):
                raw_args[evt.tool_call_id] = (
                    raw_args.get(evt.tool_call_id, "") + evt.delta
                )
            elif isinstance(evt, ToolResultStartEvent):
                tool_names[evt.tool_call_id] = evt.tool_call_name
            elif isinstance(evt, ToolResultTextDeltaEvent):
                result_text.setdefault(evt.tool_call_id, []).append(evt.delta)
            elif isinstance(evt, ToolResultEndEvent):
                artifacts = self._collect_artifacts(
                    agent=agent,
                    event=evt,
                    raw_input=raw_args.pop(evt.tool_call_id, ""),
                    tool_name=tool_names.pop(evt.tool_call_id, ""),
                    result_text="".join(
                        result_text.pop(evt.tool_call_id, []),
                    ),
                )

            yield evt

            for artifact in artifacts:
                async for data_evt in self._emit_artifact(
                    agent=agent,
                    artifact=artifact,
                    reply_id=evt.reply_id,
                ):
                    yield data_evt

    def _collect_artifacts(
        self,
        *,
        agent: "Agent",
        event: ToolResultEndEvent,
        raw_input: str,
        tool_name: str,
        result_text: str,
    ) -> list[ArtifactRef]:
        """Extract artifact refs for one finished tool call."""
        try:
            if str(event.state) != ToolResultState.SUCCESS:
                return []

            call_block = _find_tool_call_block(agent, event.tool_call_id)
            if not tool_name and call_block is not None:
                tool_name = call_block.name
            if not tool_name or not is_artifact_tool_name(
                tool_name,
                self._tool_names,
            ):
                return []

            args = _parse_tool_input(raw_input)
            if args is None and call_block is not None:
                args = _parse_tool_input(call_block.input)

            content: Any = result_text
            if not content:
                result_block = _find_tool_result_block(
                    agent,
                    event.tool_call_id,
                )
                if result_block is not None:
                    content = result_block.output

            paths = extract_artifact_paths(
                tool_name=tool_name,
                args=args,
                metadata=event.metadata,
                content=content,
                workspace_dir=self._workspace_dir,
                tool_names=self._tool_names,
            )
            agent_id = self._agent_id or str(getattr(agent, "name", "") or "")
            return [
                _make_artifact_ref(
                    path,
                    tool_name=tool_name,
                    tool_call_id=event.tool_call_id,
                    agent_id=agent_id,
                )
                for path in paths
            ]
        except Exception:  # pylint: disable=broad-except
            logger.warning(
                "Failed to extract artifacts for tool call %r",
                getattr(event, "tool_call_id", ""),
                exc_info=True,
            )
            return []

    async def present_artifact(
        self,
        agent: "Agent",
        artifact: ArtifactRef,
    ) -> DataBlock | None:
        """Build the :class:`~agentscope.message.DataBlock` for one artifact.

        Override this hook to customize presentation (for example, to
        return a ``URLSource`` download link instead of inline base64,
        or to skip certain files by returning ``None``).

        Args:
            agent (`Agent`):
                The executing agent.
            artifact (`ArtifactRef`):
                The artifact to present.

        Returns:
            `DataBlock | None`: The data block to emit, or ``None`` to
            skip this artifact.
        """
        del agent
        data = await self._read_artifact(artifact.path)
        if data is None:
            return None
        if self._max_bytes > 0 and len(data) > self._max_bytes:
            logger.warning(
                "Artifact %s is %d bytes, over the %d-byte limit; "
                "skipping presentation.",
                artifact.path,
                len(data),
                self._max_bytes,
            )
            return None
        name = artifact.name or posixpath.basename(artifact.path) or None
        if self._file_service_url:
            uploaded = await self._upload_to_file_service(artifact, data)
            if uploaded is not None:
                url, file_id = uploaded
                artifact.url = url
                artifact.file_id = file_id
                return DataBlock(
                    name=name,
                    source=URLSource(
                        url=url,
                        media_type=artifact.media_type,
                    ),
                )
        return DataBlock(
            name=name,
            source=Base64Source(
                data=base64.b64encode(data).decode("ascii"),
                media_type=artifact.media_type,
            ),
        )

    async def _upload_to_file_service(
        self,
        artifact: ArtifactRef,
        data: bytes,
    ) -> tuple[str, str] | None:
        """Upload artifact bytes through the file-service presigned flow.

        Args:
            artifact (`ArtifactRef`):
                The artifact whose bytes are being uploaded.
            data (`bytes`):
                The artifact content.

        Returns:
            `tuple[str, str] | None`: ``(url, file_id)`` on success, or
            ``None`` when the upload fails or returns unexpected data.
        """
        import httpx  # pylint: disable=import-outside-toplevel

        base = self._file_service_url
        uid = self._file_service_uid
        name = _safe_upload_name(
            artifact.name or posixpath.basename(artifact.path),
        )
        media_type = artifact.media_type or "application/octet-stream"
        try:
            async with httpx.AsyncClient(
                timeout=self._file_service_timeout,
            ) as client:
                init_body = await self._file_service_request(
                    client.post(
                        f"{base}/social/api/user/file/upload/init",
                        json={
                            "uid": uid,
                            "name": name,
                            "size": len(data),
                            "mime_type": media_type,
                            "hash": hashlib.sha256(data).hexdigest(),
                            "hash_algo": "sha256",
                            "scene": self._file_service_scene,
                        },
                    ),
                )
                if init_body.get("uploaded"):
                    return _uploaded_file_ref(init_body.get("file"))

                upload_id = init_body.get("upload_id")
                put_url = init_body.get("url")
                if not upload_id or not put_url:
                    logger.warning(
                        "File service uploaded neither a file nor a "
                        "presigned URL (fallback=%r); emitting inline.",
                        init_body.get("fallback"),
                    )
                    return None

                put_resp = await client.put(
                    str(put_url),
                    content=data,
                    headers=init_body.get("headers") or {},
                )
                put_resp.raise_for_status()

                complete_body = await self._file_service_request(
                    client.post(
                        f"{base}/social/api/user/file/upload/complete",
                        json={"uid": uid, "upload_id": upload_id},
                    ),
                )
                return _uploaded_file_ref(complete_body)
        except Exception:  # pylint: disable=broad-except
            logger.warning(
                "Failed to upload artifact %s to the file service; "
                "emitting inline instead.",
                artifact.path,
                exc_info=True,
            )
            return None

    @staticmethod
    async def _file_service_request(request: Any) -> dict[str, Any]:
        """Await *request* and unwrap the ``{status, data}`` envelope.

        Args:
            request (`Any`):
                An awaitable ``httpx`` response.

        Returns:
            `dict[str, Any]`: The ``data`` mapping returned by the service.
        """
        response = await request
        if response.status_code >= 400:
            raise RuntimeError(
                f"file service HTTP {response.status_code}: "
                f"{getattr(response, 'text', '')}",
            )
        payload = response.json()
        if not isinstance(payload, Mapping) or payload.get("status") != 0:
            message = (
                payload.get("message")
                if isinstance(payload, Mapping)
                else payload
            )
            raise RuntimeError(f"file service error: {message}")
        data = payload.get("data")
        if not isinstance(data, Mapping):
            raise TypeError("file service returned invalid data")
        return dict(data)

    async def _read_artifact(self, path: str) -> bytes | None:
        """Load artifact bytes from the backend or local filesystem."""
        if self._backend is not None:
            stat = getattr(self._backend, "stat", None)
            entry: Any = None
            if callable(stat):
                try:
                    entry = await stat(path)
                except Exception:  # pylint: disable=broad-except
                    entry = None
            if entry is not None and getattr(entry, "is_dir", False):
                return None
            size = getattr(entry, "size_bytes", None)
            if (
                self._max_bytes > 0
                and size is not None
                and size > self._max_bytes
            ):
                logger.warning(
                    "Artifact %s is %d bytes, over the %d-byte limit; "
                    "skipping presentation.",
                    path,
                    size,
                    self._max_bytes,
                )
                return None
            try:
                return await self._backend.read_file(path)
            except Exception:  # pylint: disable=broad-except
                logger.warning(
                    "Failed to read artifact %s from backend",
                    path,
                    exc_info=True,
                )
                return None

        try:
            local = Path(path)
            if not local.is_file():
                return None
            if self._max_bytes > 0 and local.stat().st_size > self._max_bytes:
                logger.warning(
                    "Artifact %s is %d bytes, over the %d-byte limit; "
                    "skipping presentation.",
                    path,
                    local.stat().st_size,
                    self._max_bytes,
                )
                return None
            async with aiofiles.open(local, mode="rb") as f:
                return await f.read()
        except Exception:  # pylint: disable=broad-except
            logger.warning(
                "Failed to read artifact %s",
                path,
                exc_info=True,
            )
            return None

    def _event_metadata(self, artifact: ArtifactRef) -> dict[str, Any]:
        """Metadata attached to each emitted ``DATA_BLOCK_*`` event."""
        metadata: dict[str, Any] = {
            self._metadata_key: artifact.model_dump(mode="json"),
        }
        if artifact.file_id:
            metadata["file_id"] = artifact.file_id
        return metadata

    async def _emit_artifact(
        self,
        *,
        agent: "Agent",
        artifact: ArtifactRef,
        reply_id: str,
    ) -> AsyncGenerator:
        """Convert one artifact into ``DATA_BLOCK_*`` events."""
        try:
            block = await self.present_artifact(agent, artifact)
        except Exception:  # pylint: disable=broad-except
            logger.warning(
                "Failed to present artifact %s",
                artifact.path,
                exc_info=True,
            )
            return
        if block is None:
            return

        source = block.source
        media_type = source.media_type if source else artifact.media_type
        metadata = self._event_metadata(artifact)
        yield DataBlockStartEvent(
            reply_id=reply_id,
            block_id=block.id,
            media_type=media_type,
            name=block.name,
            metadata=metadata,
        )
        if isinstance(source, Base64Source):
            yield DataBlockDeltaEvent(
                reply_id=reply_id,
                block_id=block.id,
                media_type=media_type,
                data=source.data,
                metadata=metadata,
            )
        elif isinstance(source, URLSource):
            yield DataBlockDeltaEvent(
                reply_id=reply_id,
                block_id=block.id,
                media_type=media_type,
                url=str(source.url),
                metadata=metadata,
            )
        yield DataBlockEndEvent(
            reply_id=reply_id,
            block_id=block.id,
            metadata=metadata,
        )


__all__ = [
    "DEFAULT_ARTIFACT_TOOL_NAMES",
    "DEFAULT_FILE_SERVICE_UID",
    "DEFAULT_FILE_SERVICE_URL",
    "DEFAULT_MAX_ARTIFACT_BYTES",
    "ArtifactRef",
    "PresentArtifactMiddleware",
    "extract_artifact_paths",
    "is_artifact_tool_name",
    "normalize_artifact_path",
]
