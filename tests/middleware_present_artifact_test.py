# -*- coding: utf-8 -*-
"""Unit tests for PresentArtifactMiddleware and its artifact helpers."""
import base64
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any, AsyncGenerator
from unittest.async_case import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, MagicMock, patch

from utils import MockModel

from agentscope.agent import Agent, InjectionConfig
from agentscope.event import (
    DataBlockDeltaEvent,
    DataBlockEndEvent,
    DataBlockStartEvent,
    ToolCallDeltaEvent,
    ToolCallEndEvent,
    ToolCallStartEvent,
    ToolResultEndEvent,
    ToolResultStartEvent,
    ToolResultTextDeltaEvent,
)
from agentscope.message import (
    DataBlock,
    Msg,
    TextBlock,
    ToolCallBlock,
    ToolResultState,
    URLSource,
    UserMsg,
)
from agentscope.middleware import (
    ArtifactRef,
    PresentArtifactMiddleware,
    extract_artifact_paths,
    is_artifact_tool_name,
    normalize_artifact_path,
)
from agentscope.model import ChatResponse
from agentscope.permission import PermissionBehavior, PermissionDecision
from agentscope.state import AgentState
from agentscope.tool import Toolkit, ToolBase, ToolChunk


def _agent(agent_id: str = "agent-1", context: list | None = None) -> Any:
    """Build a minimal agent stub with state."""
    state = AgentState(context=context or [])
    return SimpleNamespace(name=agent_id, state=state)


async def _run_reply(
    middleware: PresentArtifactMiddleware,
    agent: Any,
    events: list,
) -> list:
    """Drive ``on_reply`` with a scripted downstream generator."""

    async def next_handler(**_kwargs: Any) -> AsyncGenerator:
        for evt in events:
            yield evt

    emitted: list = []
    async for item in middleware.on_reply(agent, {}, next_handler):
        emitted.append(item)
    return emitted


def _write_call_events(
    *,
    tool_name: str = "Write",
    tool_call_id: str = "tc1",
    args: dict | None = None,
    result_text: str = "",
    metadata: dict | None = None,
    state: ToolResultState = ToolResultState.SUCCESS,
    reply_id: str = "reply-1",
) -> list:
    """Build the tool call/result event sequence for one call."""
    events: list = [
        ToolCallStartEvent(
            reply_id=reply_id,
            tool_call_id=tool_call_id,
            tool_call_name=tool_name,
        ),
    ]
    if args is not None:
        events.append(
            ToolCallDeltaEvent(
                reply_id=reply_id,
                tool_call_id=tool_call_id,
                delta=json.dumps(args),
            ),
        )
    events.append(
        ToolCallEndEvent(reply_id=reply_id, tool_call_id=tool_call_id),
    )
    events.append(
        ToolResultStartEvent(
            reply_id=reply_id,
            tool_call_id=tool_call_id,
            tool_call_name=tool_name,
        ),
    )
    if result_text:
        events.append(
            ToolResultTextDeltaEvent(
                reply_id=reply_id,
                tool_call_id=tool_call_id,
                delta=result_text,
            ),
        )
    events.append(
        ToolResultEndEvent(
            reply_id=reply_id,
            tool_call_id=tool_call_id,
            state=state,
            metadata=metadata or {},
        ),
    )
    return events


class ArtifactHelperTest(IsolatedAsyncioTestCase):
    """Path normalization and extraction helpers."""

    def test_is_artifact_tool_name(self) -> None:
        self.assertTrue(is_artifact_tool_name("Write"))
        self.assertTrue(is_artifact_tool_name("Edit"))
        self.assertTrue(is_artifact_tool_name("write_file"))
        self.assertTrue(is_artifact_tool_name("add_file"))
        self.assertTrue(is_artifact_tool_name("mcp__filesystem__add_file"))
        self.assertTrue(is_artifact_tool_name("files/Edit"))
        self.assertTrue(is_artifact_tool_name("send_file_to_user"))
        self.assertFalse(is_artifact_tool_name("Read"))
        self.assertFalse(is_artifact_tool_name("Bash"))
        self.assertFalse(is_artifact_tool_name(""))

    def test_custom_tool_names(self) -> None:
        self.assertTrue(
            is_artifact_tool_name("publish_doc", {"publish_doc"}),
        )
        self.assertFalse(is_artifact_tool_name("Write", {"publish_doc"}))

    def test_normalize_absolute_path_is_kept(self) -> None:
        self.assertEqual(
            normalize_artifact_path("/tmp/ws/docs/a.md", "/tmp/ws"),
            "/tmp/ws/docs/a.md",
        )

    def test_normalize_relative_path_joins_workspace(self) -> None:
        self.assertEqual(
            normalize_artifact_path("docs/a.md", "/tmp/ws"),
            "/tmp/ws/docs/a.md",
        )
        self.assertEqual(normalize_artifact_path("docs/a.md"), "")

    def test_normalize_rejects_directories_and_extensionless(self) -> None:
        self.assertEqual(
            normalize_artifact_path("/tmp/ws/docs", "/tmp/ws"),
            "",
        )
        self.assertEqual(normalize_artifact_path("notes", "/tmp/ws"), "")
        self.assertEqual(normalize_artifact_path("", "/tmp/ws"), "")

    def test_normalize_rejects_internal_workspace_dirs(self) -> None:
        self.assertEqual(
            normalize_artifact_path("/tmp/ws/skills/a.md", "/tmp/ws"),
            "",
        )
        self.assertEqual(
            normalize_artifact_path("/tmp/ws/sessions/a.md", "/tmp/ws"),
            "",
        )
        self.assertEqual(
            normalize_artifact_path(
                "/tmp/ws/_builtin_skills/a.md",
                "/tmp/ws",
            ),
            "",
        )

    def test_normalize_strips_file_url(self) -> None:
        self.assertEqual(
            normalize_artifact_path("file:///tmp/ws/a.md", "/tmp/ws"),
            "/tmp/ws/a.md",
        )

    def test_normalize_keeps_windows_absolute_path(self) -> None:
        self.assertEqual(
            normalize_artifact_path(r"C:\ws\docs\a.md", "/tmp/ws"),
            "C:/ws/docs/a.md",
        )

    def test_extract_prefers_metadata_over_args(self) -> None:
        self.assertEqual(
            extract_artifact_paths(
                tool_name="Write",
                args={"file_path": "/tmp/ws/a.md"},
                metadata={"file_path": "/tmp/ws/b.md"},
                workspace_dir="/tmp/ws",
            ),
            ["/tmp/ws/b.md"],
        )

    def test_extract_from_args_supports_multiple_files(self) -> None:
        self.assertEqual(
            extract_artifact_paths(
                tool_name="add_files",
                args={
                    "files": [
                        "out/a.txt",
                        {"path": "out/b.pdf"},
                    ],
                },
                workspace_dir="/tmp/ws",
            ),
            ["/tmp/ws/out/a.txt", "/tmp/ws/out/b.pdf"],
        )

    def test_extract_falls_back_to_result_text(self) -> None:
        self.assertEqual(
            extract_artifact_paths(
                tool_name="Edit",
                args={},
                content=[TextBlock(text="Updated /tmp/ws/docs/a.md")],
                workspace_dir="/tmp/ws",
            ),
            ["/tmp/ws/docs/a.md"],
        )

    def test_extract_ignores_non_artifact_tools(self) -> None:
        self.assertEqual(
            extract_artifact_paths(
                tool_name="Read",
                args={"file_path": "/tmp/ws/a.md"},
                workspace_dir="/tmp/ws",
            ),
            [],
        )


class PresentArtifactMiddlewareTest(IsolatedAsyncioTestCase):
    """The middleware emits data block events for produced files."""

    def setUp(self) -> None:
        super().setUp()
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.workspace = Path(self._tmp.name)

    async def test_presents_written_file_as_data_block_events(self) -> None:
        workspace = self.workspace
        artifact = workspace / "docs" / "note.txt"
        artifact.parent.mkdir(parents=True)
        content = b"hello artifact\n"
        artifact.write_bytes(content)

        middleware = PresentArtifactMiddleware(
            workspace_dir=workspace,
            file_service_url="",
        )
        events = _write_call_events(
            tool_name="Write",
            args={
                "file_path": str(artifact),
                "content": content.decode(),
            },
            result_text=f"The file {artifact} has been written successfully.",
            metadata={"file_path": str(artifact)},
        )

        emitted = await _run_reply(middleware, _agent(), events)

        # All upstream events pass through unchanged first, then the
        # artifact data block is emitted after the tool result ends.
        self.assertEqual(len(emitted), len(events) + 3)
        self.assertEqual(emitted[: len(events)], events)
        start, delta, end = emitted[-3:]
        self.assertIsInstance(start, DataBlockStartEvent)
        self.assertIsInstance(delta, DataBlockDeltaEvent)
        self.assertIsInstance(end, DataBlockEndEvent)
        self.assertEqual(
            len({start.block_id, delta.block_id, end.block_id}),
            1,
        )
        self.assertEqual(start.reply_id, "reply-1")
        self.assertEqual(start.name, "note.txt")
        self.assertEqual(start.media_type, "text/plain")
        self.assertIsNone(delta.url)
        self.assertEqual(
            base64.b64decode(delta.data or ""),
            content,
        )
        for evt in (start, delta, end):
            ref = evt.metadata["artifact"]
            self.assertEqual(ref["path"], artifact.as_posix())
            self.assertEqual(ref["name"], "note.txt")
            self.assertEqual(ref["tool_name"], "Write")
            self.assertEqual(ref["tool_call_id"], "tc1")
            self.assertEqual(ref["agent_id"], "agent-1")

    async def test_extracts_relative_path_from_state_context(self) -> None:
        workspace = self.workspace
        artifact = workspace / "out" / "report.txt"
        artifact.parent.mkdir(parents=True)
        artifact.write_text("report", encoding="utf-8")

        context = [
            Msg(
                id="reply-1",
                role="assistant",
                name="agent-1",
                content=[
                    ToolCallBlock(
                        id="tc1",
                        name="add_file",
                        input=json.dumps({"path": "out/report.txt"}),
                    ),
                ],
            ),
        ]
        middleware = PresentArtifactMiddleware(
            workspace_dir=workspace,
            file_service_url="",
        )
        events = _write_call_events(tool_name="add_file")

        emitted = await _run_reply(
            middleware,
            _agent(context=context),
            events,
        )

        data_events = [
            e
            for e in emitted
            if isinstance(
                e,
                (DataBlockStartEvent, DataBlockDeltaEvent, DataBlockEndEvent),
            )
        ]
        self.assertEqual(len(data_events), 3)
        delta = data_events[1]
        self.assertIsInstance(delta, DataBlockDeltaEvent)
        self.assertEqual(
            base64.b64decode(delta.data or ""),
            b"report",
        )
        self.assertEqual(
            data_events[0].metadata["artifact"]["path"],
            artifact.as_posix(),
        )

    async def test_reads_file_through_sandbox_backend(self) -> None:
        backend = MagicMock()
        backend.stat = AsyncMock(return_value=None)
        backend.read_file = AsyncMock(return_value=b"from sandbox")
        middleware = PresentArtifactMiddleware(
            workspace_dir="/workspace",
            backend=backend,
            file_service_url="",
        )
        events = _write_call_events(
            tool_name="mcp__filesystem__write_file",
            args={"file_path": "/workspace/generated/data.txt"},
        )

        emitted = await _run_reply(middleware, _agent(), events)

        data_events = [
            e
            for e in emitted
            if isinstance(
                e,
                (DataBlockStartEvent, DataBlockDeltaEvent, DataBlockEndEvent),
            )
        ]
        self.assertEqual(len(data_events), 3)
        delta = data_events[1]
        self.assertIsInstance(delta, DataBlockDeltaEvent)
        self.assertEqual(
            delta.data,
            base64.b64encode(b"from sandbox").decode(),
        )
        backend.read_file.assert_awaited_once_with(
            "/workspace/generated/data.txt",
        )

    async def test_skips_failed_and_non_artifact_tools(self) -> None:
        workspace = self.workspace
        artifact = workspace / "a.txt"
        artifact.write_text("a", encoding="utf-8")
        middleware = PresentArtifactMiddleware(
            workspace_dir=workspace,
            file_service_url="",
        )

        failed = _write_call_events(
            tool_name="Write",
            args={"file_path": str(artifact)},
            state=ToolResultState.ERROR,
        )
        emitted = await _run_reply(middleware, _agent(), failed)
        self.assertEqual(emitted, failed)

        read_call = _write_call_events(
            tool_name="Read",
            args={"file_path": str(artifact)},
        )
        emitted = await _run_reply(middleware, _agent(), read_call)
        self.assertEqual(emitted, read_call)

    async def test_skips_missing_file_and_oversized_file(self) -> None:
        workspace = self.workspace
        missing = _write_call_events(
            tool_name="Write",
            args={"file_path": str(workspace / "missing.txt")},
        )
        middleware = PresentArtifactMiddleware(
            workspace_dir=workspace,
            file_service_url="",
        )
        emitted = await _run_reply(middleware, _agent(), missing)
        self.assertEqual(emitted, missing)

        big = workspace / "big.txt"
        big.write_bytes(b"0123456789")
        small_limit = PresentArtifactMiddleware(
            workspace_dir=workspace,
            max_bytes=4,
            file_service_url="",
        )
        big_call = _write_call_events(
            tool_name="Edit",
            args={"file_path": str(big)},
        )
        emitted = await _run_reply(small_limit, _agent(), big_call)
        self.assertEqual(emitted, big_call)

    async def test_present_artifact_hook_can_return_url_source(self) -> None:
        class _UrlMiddleware(PresentArtifactMiddleware):
            async def present_artifact(
                self,
                agent: Any,
                artifact: ArtifactRef,
            ) -> DataBlock | None:
                del agent
                return DataBlock(
                    name=artifact.name,
                    source=URLSource(
                        url="https://example.com/files/a.txt",
                        media_type=artifact.media_type,
                    ),
                )

        middleware = _UrlMiddleware(workspace_dir="/workspace")
        events = _write_call_events(
            tool_name="send_file_to_user",
            args={"path": "/workspace/out/a.txt"},
        )

        emitted = await _run_reply(middleware, _agent(), events)

        data_events = [
            e
            for e in emitted
            if isinstance(
                e,
                (DataBlockStartEvent, DataBlockDeltaEvent, DataBlockEndEvent),
            )
        ]
        self.assertEqual(len(data_events), 3)
        delta = data_events[1]
        self.assertIsInstance(delta, DataBlockDeltaEvent)
        self.assertIsNone(delta.data)
        self.assertEqual(delta.url, "https://example.com/files/a.txt")

    async def test_uploads_artifact_via_presigned_file_service(self) -> None:
        workspace = self.workspace
        artifact = workspace / "out.txt"
        content = b"uploaded artifact"
        artifact.write_bytes(content)
        calls: list[tuple] = []
        responses = [
            _FakeResponse(
                {
                    "status": 0,
                    "data": {
                        "uploaded": False,
                        "upload_id": "up-1",
                        "url": "https://oss.example.com/put",
                        "headers": {"X-Test": "1"},
                    },
                },
            ),
            _FakeResponse({"status": 0, "data": {}}),
            _FakeResponse(
                {
                    "status": 0,
                    "data": {
                        "file_id": "file-1",
                        "url": "https://cdn.example.com/out.txt",
                    },
                },
            ),
        ]
        middleware = PresentArtifactMiddleware(
            workspace_dir=workspace,
            file_service_url="http://alpha.local/",
            file_service_uid=42,
            file_service_scene="bug",
        )
        events = _write_call_events(
            tool_name="Write",
            args={"file_path": str(artifact)},
        )

        with patch(
            "httpx.AsyncClient",
            lambda **kwargs: _FakeAsyncClient(
                kwargs=kwargs,
                responses=responses,
                calls=calls,
            ),
        ):
            emitted = await _run_reply(middleware, _agent(), events)

        self.assertEqual(
            calls,
            [
                (
                    "POST",
                    "http://alpha.local/social/api/user/file/upload/init",
                    {
                        "uid": 42,
                        "name": "out.txt",
                        "size": len(content),
                        "mime_type": "text/plain",
                        "hash": "25c656b6d914443969383cfc4fc8669b"
                        "88e3664a4fb5492a795301b9172f08d6",
                        "hash_algo": "sha256",
                        "scene": "bug",
                    },
                ),
                (
                    "PUT",
                    "https://oss.example.com/put",
                    content,
                    {"X-Test": "1"},
                ),
                (
                    "POST",
                    (
                        "http://alpha.local/social/api/user/file/"
                        "upload/complete"
                    ),
                    {"uid": 42, "upload_id": "up-1"},
                ),
            ],
        )
        start, delta, end = emitted[-3:]
        self.assertEqual(
            delta.url,
            "https://cdn.example.com/out.txt",
        )
        self.assertIsNone(delta.data)
        for evt in (start, delta, end):
            self.assertEqual(evt.metadata["file_id"], "file-1")
            self.assertEqual(
                evt.metadata["artifact"]["file_id"],
                "file-1",
            )
            self.assertEqual(
                evt.metadata["artifact"]["url"],
                "https://cdn.example.com/out.txt",
            )

    async def test_uploads_artifact_via_rapid_upload_hit(self) -> None:
        workspace = self.workspace
        artifact = workspace / "a.txt"
        artifact.write_bytes(b"same content")
        calls: list[tuple] = []
        responses = [
            _FakeResponse(
                {
                    "status": 0,
                    "data": {
                        "uploaded": True,
                        "file": {
                            "file_id": "file-2",
                            "url": "https://cdn.example.com/a.txt",
                        },
                    },
                },
            ),
        ]
        middleware = PresentArtifactMiddleware(
            workspace_dir=workspace,
            file_service_url="http://alpha.local",
            file_service_uid="7",
        )
        events = _write_call_events(
            tool_name="Write",
            args={"file_path": str(artifact)},
        )

        with patch(
            "httpx.AsyncClient",
            lambda **kwargs: _FakeAsyncClient(
                kwargs=kwargs,
                responses=responses,
                calls=calls,
            ),
        ):
            emitted = await _run_reply(middleware, _agent(), events)

        self.assertEqual(len(calls), 1)
        delta = emitted[-2]
        self.assertEqual(delta.url, "https://cdn.example.com/a.txt")
        self.assertIsNone(delta.data)
        self.assertEqual(emitted[-1].metadata["file_id"], "file-2")

    async def test_file_service_failure_falls_back_to_inline(self) -> None:
        workspace = self.workspace
        artifact = workspace / "b.txt"
        artifact.write_bytes(b"inline content")
        middleware = PresentArtifactMiddleware(
            workspace_dir=workspace,
            file_service_url="http://alpha.local",
            file_service_uid=1,
        )
        events = _write_call_events(
            tool_name="Write",
            args={"file_path": str(artifact)},
        )

        with patch(
            "httpx.AsyncClient",
            lambda **kwargs: _FakeAsyncClient(
                kwargs=kwargs,
                responses=[_FakeResponse({}, status_code=500)],
                calls=[],
            ),
        ):
            emitted = await _run_reply(middleware, _agent(), events)

        delta = emitted[-2]
        self.assertIsNone(delta.url)
        self.assertEqual(
            base64.b64decode(delta.data or ""),
            b"inline content",
        )
        self.assertNotIn("file_id", emitted[-1].metadata)

    def test_file_service_defaults(self) -> None:
        middleware = PresentArtifactMiddleware(workspace_dir=self.workspace)
        self.assertEqual(
            (
                middleware._file_service_url,
                middleware._file_service_uid,
            ),
            ("http://127.0.0.1:5001", 1001),
        )

    def test_file_service_url_requires_uid(self) -> None:
        with self.assertRaises(ValueError):
            PresentArtifactMiddleware(
                workspace_dir=self.workspace,
                file_service_url="http://alpha.local",
                file_service_uid=None,
            )


class _FakeResponse:
    """Minimal stand-in for ``httpx.Response``."""

    def __init__(self, payload: dict, status_code: int = 200) -> None:
        self._payload = payload
        self.status_code = status_code

    @property
    def text(self) -> str:
        """Raw response body."""
        return json.dumps(self._payload)

    def raise_for_status(self) -> None:
        """Raise on HTTP error statuses."""
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def json(self) -> dict:
        """Return the scripted JSON payload."""
        return self._payload


class _FakeAsyncClient:
    """Scripted ``httpx.AsyncClient`` recording every request."""

    def __init__(
        self,
        *,
        kwargs: dict,
        responses: list[_FakeResponse],
        calls: list[tuple],
    ) -> None:
        self.kwargs = kwargs
        self._responses = responses
        self._calls = calls

    async def __aenter__(self) -> "_FakeAsyncClient":
        return self

    async def __aexit__(self, *args: Any) -> bool:
        return False

    async def post(self, url: str, json: dict | None = None) -> Any:
        """Record a POST and return the next scripted response."""
        self._calls.append(("POST", url, json))
        return self._responses.pop(0)

    async def put(
        self,
        url: str,
        content: bytes | None = None,
        headers: dict | None = None,
    ) -> Any:
        """Record a PUT and return the next scripted response."""
        self._calls.append(("PUT", url, content, headers))
        return self._responses.pop(0)


class _AddFileTool(ToolBase):
    """Tool that writes a file and reports the path in metadata."""

    name: str = "add_file"
    description: str = "Add a file"
    input_schema: dict[str, Any] = {
        "type": "object",
        "properties": {"path": {"type": "string"}},
        "required": ["path"],
    }
    is_mcp: bool = False
    is_read_only: bool = False
    is_concurrency_safe: bool = False
    is_external_tool: bool = False

    async def check_permissions(
        self,
        tool_input: dict[str, Any],
        context: Any,
    ) -> PermissionDecision:
        """Always allow."""
        del tool_input, context
        return PermissionDecision(
            behavior=PermissionBehavior.ALLOW,
            message="allowed",
        )

    async def __call__(self, path: str, **kwargs: Any) -> ToolChunk:
        """Write ``path`` with fixed content."""
        del kwargs
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("integration-ok", encoding="utf-8")
        return ToolChunk(
            content=[TextBlock(text=f"Wrote {path}")],
            state=ToolResultState.RUNNING,
            metadata={"path": path},
        )


class PresentArtifactAgentIntegrationTest(IsolatedAsyncioTestCase):
    """The middleware works through a real Agent reply stream."""

    async def test_real_agent_stream_emits_artifact_data_block(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        workspace = Path(tmp.name)
        target = workspace / "out" / "a.txt"

        raw_args = json.dumps({"path": str(target)})
        full_call = ToolCallBlock(
            id="tc1",
            name="add_file",
            input=raw_args,
        )
        part1 = ToolCallBlock(
            id="tc1",
            name="add_file",
            input=raw_args[: len(raw_args) // 2],
        )
        part2 = ToolCallBlock(
            id="tc1",
            name="add_file",
            input=raw_args[len(raw_args) // 2 :],
        )
        model = MockModel()
        model.set_responses(
            [
                [
                    ChatResponse(content=[part1], is_last=False),
                    ChatResponse(content=[part2], is_last=False),
                    ChatResponse(content=[full_call], is_last=True),
                ],
                [ChatResponse(content=[TextBlock(text="done")], is_last=True)],
            ],
        )
        toolkit = Toolkit()
        await toolkit.add_tool(_AddFileTool())
        agent = Agent(
            name="agent-1",
            system_prompt="test",
            model=model,
            toolkit=toolkit,
            middlewares=[
                PresentArtifactMiddleware(
                    workspace_dir=workspace,
                    file_service_url="",
                ),
            ],
            injection_config=InjectionConfig(inject_runtime_state=False),
        )

        data_events: list = []
        async for item in agent.reply_stream(UserMsg("user", "go")):
            if isinstance(
                item,
                (DataBlockStartEvent, DataBlockDeltaEvent, DataBlockEndEvent),
            ):
                data_events.append(item)

        self.assertEqual(len(data_events), 3)
        start, delta, end = data_events
        self.assertIsInstance(start, DataBlockStartEvent)
        self.assertIsInstance(delta, DataBlockDeltaEvent)
        self.assertIsInstance(end, DataBlockEndEvent)
        self.assertEqual(start.name, "a.txt")
        self.assertEqual(start.media_type, "text/plain")
        self.assertEqual(
            start.metadata["artifact"]["path"],
            target.as_posix(),
        )
        self.assertEqual(
            base64.b64decode(delta.data or ""),
            b"integration-ok",
        )
