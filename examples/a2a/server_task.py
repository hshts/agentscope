# -*- coding: utf-8 -*-
"""Expose an AgentScope agent as an A2A 1.0 server with A2UI 1.0 output.

The reply streams as A2A messages (agent ``Message`` objects attached to
``working`` status updates) instead of artifacts: plain text goes out as text
parts, and any ``<a2ui-json>`` block the model emits is parsed with the
``a2ui`` SDK and sent as an A2UI 1.0 DataPart. Agent activity (thinking,
tool calls, human confirmation) is also published as message parts using the
custom-catalog surfaces. Human confirmation pauses the A2A Task in
``input-required`` until the renderer sends an A2UI action; renderer function
calls pause it until the renderer sends the function response. Each A2A
``context_id`` gets its own AgentScope agent. Run with::

    export DEEPSEEK_API_KEY=...
    python server_task.py [--model deepseek-flash] [--port 9999]
"""
import argparse
import asyncio
import base64
import json
import logging
import os
import uuid
from collections.abc import AsyncGenerator, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass
from mimetypes import guess_type
from pathlib import Path
from typing import Any, cast
from urllib.parse import unquote, urlparse

from google.protobuf import json_format, struct_pb2
from pydantic import AnyUrl, SecretStr
import uvicorn

from a2a.compat.v0_3 import types as types_v03
from a2a.compat.v0_3.conversions import to_core_part
from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.events import EventQueue
from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.routes import create_agent_card_routes, create_jsonrpc_routes,create_rest_routes,add_a2a_routes_to_fastapi
from a2a.server.tasks import TaskUpdater
from a2a.types import (
    AgentCapabilities,  
    AgentCard,
    AgentInterface,
    AgentSkill,
    Message,
    Part,
    Task,
    TaskState,
    TaskStatus,
)
from a2a.server.tasks.task_manager import append_artifact_to_task

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware


from agentscope.agent import Agent
from agentscope.model import DeepSeekChatModel,VolcengineChatModel
from agentscope.credential import DeepSeekCredential,VolcengineCredential

from agentscope.event import (
    ConfirmResult,
    RequireUserConfirmEvent,
    UserConfirmResultEvent,
    UserInterruptEvent,
    ExternalExecutionResultEvent,
    TextBlockDeltaEvent,
    ThinkingBlockStartEvent,
    ThinkingBlockDeltaEvent,
    ThinkingBlockEndEvent,
    ToolCallDeltaEvent,
    ToolCallEndEvent,
    ToolCallStartEvent,
    ToolResultDataDeltaEvent,
    ToolResultEndEvent,
    ToolResultStartEvent,
    ToolResultTextDeltaEvent,
    DataBlockStartEvent,
    DataBlockDeltaEvent,
    DataBlockEndEvent,

)
from agentscope.mcp import MCPClient, StdioMCPConfig
from agentscope.message import (
    Base64Source,
    DataBlock,
    Msg,
    TextBlock,
    ToolCallBlock,
    ToolCallState,
    URLSource,
    UserMsg,
)
from agentscope.middleware import PresentArtifactMiddleware
from agentscope.skill import LocalSkillLoader
from agentscope.tool import Bash, Edit, Glob, Read, Toolkit, Write

from chunk_merging_task_store import ChunkMergingTaskStore

from a2ui.constants import A2UI_ACTIONS_KEY
from a2ui.core import A2uiError
from a2ui.core.basic_catalog import BasicCatalog
from a2ui.core.schema import ProtocolVersion
from a2ui.parser import Parser
from a2ui.processor import A2uiGenerator, CatalogConfig
from a2ui.a2a import (
    A2UI_MIME_TYPE,
    AGENT_EXTENSION_SUPPORTED_CATALOG_IDS_KEY,
    get_a2ui_agent_extension,
    get_a2ui_data,
    get_a2ui_extension_uri,
    renderer_capabilities_from_message,
    to_a2a_parts,
    stream_response_to_parts
)



A2UI_VERSION = ProtocolVersion.V1_0
A2UI_EXTENSION_URI = get_a2ui_extension_uri(A2UI_VERSION)
CATALOG_IDS_KEY = AGENT_EXTENSION_SUPPORTED_CATALOG_IDS_KEY

_BASIC_CATALOG = BasicCatalog(ProtocolVersion.V1_0)
_AGENT_CATALOG = CatalogConfig.from_path(str(Path(__file__).parent / "a2uiCatalog" / "catalog.json"))
AGENT_CATALOG_ID = _AGENT_CATALOG.catalog.catalog_id
SUPPORTED_CATALOG_IDS = [_BASIC_CATALOG.catalog_id, AGENT_CATALOG_ID]

_a2ui_processor= A2uiGenerator([CatalogConfig(_BASIC_CATALOG), _AGENT_CATALOG],).create_processor({A2UI_VERSION: {CATALOG_IDS_KEY: SUPPORTED_CATALOG_IDS}})
_a2ui_parser = cast(Parser, _a2ui_processor.parser)

logger = logging.getLogger(__name__)


def _json_value(payload: dict[str, Any]) -> struct_pb2.Value:
    """Wrap a JSON-serializable dict into a protobuf ``Value`` (``Part.data``)."""
    return json_format.ParseDict(payload, struct_pb2.Value())


def _create_agent_card(base_url: str) -> AgentCard:
    """Build the public AgentCard, including A2UI 1.0 extension support."""
    return AgentCard(
        name="Friday",
        description=(
            "An AgentScope assistant exposed over A2A 1.0 with A2UI 1.0 "
            "activity and confirmation surfaces."
        ),
        version="1.0.0",
        supported_interfaces=[
            AgentInterface(
                url=base_url,
                protocol_binding="JSONRPC",
                protocol_version="2.0",
            ),
        ],
        capabilities=AgentCapabilities(
            streaming=True,
            extensions=[get_a2ui_agent_extension(version=A2UI_VERSION, supported_catalog_ids=SUPPORTED_CATALOG_IDS)],
        ),
        default_input_modes=["text/plain", A2UI_MIME_TYPE],
        default_output_modes=["text/plain", A2UI_MIME_TYPE],
        skills=[
            AgentSkill(
                id="chat",
                name="Chat",
                description="Answer questions in a multi-turn conversation.",
                tags=["chat"],
            ),
        ],
    )

async def _build_agent(
        api_key :str,
        model :str
        ) -> Agent:
    """Build an agent with local tools and an isolated Playwright MCP."""
    workspace = Path.cwd().resolve() / "workspace"
    workspace.mkdir(parents=True, exist_ok=True)
    workdir = str(workspace)
    skills_dir = workspace / "skills"
    skills_dir.mkdir(parents=True, exist_ok=True)
    try:
        toolkit = Toolkit(
            tools=[
                Bash(cwd=workdir),
                Read(),
                Write(),
                Edit(),
                Glob(),
            ],
            skills_or_loaders=[
                LocalSkillLoader(
                    directory=str(skills_dir),
                    scan_subdir=True,
                ),
            ],
        )
        agent = Agent(
            name="Friday",
            system_prompt="\n\n".join([
                  "You are a helpful assistant named Friday.",
                f"The local working directory is {workdir}.",
                (
                    "Use Bash, Read, Write, Edit, and Glob for local "
                    "development tasks. Use Playwright only for websites "
                    "and applications the user is authorized to test. "
                    "Do not submit forms or perform consequential actions "
                    "without the user's explicit approval."
                ),
                (
                    "At last check whether there is artifact agent generated or revised, if so, send to render"
                ),
                (
                    "When the user asks for the screen resolution, call "
                    "getScreenResolution() and answer using the renderer's "
                    "returned physical-pixel dimensions."
                ),
                _a2ui_processor.prompt_snippet,
                (
                    "A2UI 除了buttion等的title，其它正文,疑似长文本一律用datamodel, 然后通过update datamodel来更新内容"
                )
            ]),
            model=DeepSeekChatModel(
                credential=DeepSeekCredential(
                    api_key=SecretStr(api_key),
                    # base_url= "https://ark.cn-beijing.volces.com/api/plan/v3",
                ),
                model=model,
                stream=True,
                parameters= DeepSeekChatModel.Parameters(thinking_enable=True),
            ),
 
 
            toolkit=toolkit,
            middlewares=[
                PresentArtifactMiddleware(workspace_dir=workdir),
            ],
  
        )
    except BaseException:
        raise
 
    return agent




def _part_to_block(part: Part) -> TextBlock | DataBlock | None:
    """Convert a Part into an AgentScope content block.

    Text Parts become :class:`TextBlock`; raw and URL Parts become
    :class:`DataBlock`; other data Parts become a JSON :class:`TextBlock`.
    Empty parts return ``None``.
    """
    kind = part.WhichOneof("content")
    if kind == "text" and part.text:
        return TextBlock(text=part.text)
    if kind == "raw" and part.raw:
        return DataBlock(
            source=Base64Source(
                data=base64.b64encode(part.raw).decode("ascii"),
                media_type=part.media_type or "application/octet-stream",
            ),
            name=part.filename or None,
        )
    if kind == "url" and part.url:
        return DataBlock(
            source=URLSource(
                url=AnyUrl(part.url),
                media_type=part.media_type or "application/octet-stream",
            ),
            name=part.filename or None,
        )
    if kind == "data":
        payload = json_format.MessageToDict(part.data)
        if payload in (None, "", [], {}):
            return None
        return TextBlock(text=json.dumps(payload, ensure_ascii=False))
    return None



def _a2a_to_agent_input(
    context_or_message: RequestContext | Message,
    task: Task,
) -> Msg | UserConfirmResultEvent | UserConfirmResultEvent| UserInterruptEvent | ExternalExecutionResultEvent:
    """Convert an A2A user turn into the input the agent consumes.

    A2UI actions and native ``hitl_decision`` replies resolve against any
    parked confirmation: a ``hitl_decision`` resumes the suspended reply as a
    :class:`UserConfirmResultEvent` (clearing the parked state in the same
    step); everything else becomes a :class:`UserMsg` carrying the turn's
    text and attachments, with renderer input described as text so the agent
    still sees it.
    """
    message = context_or_message if isinstance(context_or_message, Message) else context_or_message.message
    content: list[TextBlock | DataBlock] = []
    a2ui_actions: list[dict[str, Any]] = []
    hitl_decision: dict[str, Any] | None = None

    if message is not None:
        for part in message.parts:
            if part is None:
                continue
            kind = part.WhichOneof("content")
            if kind in ("text", "raw", "url"):
                block = _part_to_block(part)
                if block is not None:
                    content.append(block)
            elif kind == "data":
                data = get_a2ui_data(part)
                if data is not None:
                    renderer_response = data.get("rendererFunctionResponse")
                    if isinstance(renderer_response, dict):
                        content.append(
                            TextBlock(
                                text=(
                                    "Renderer function response: "
                                    f"{json.dumps(renderer_response, ensure_ascii=False)}"
                                )
                            )
                        )
                        continue
                    if isinstance(data.get("action"), dict):
                        a2ui_actions.append(data)
                        continue
                if (json_format.MessageToDict(part.metadata).get("ui.kind")== "hitl_decision"):
                    hitl_decision = json_format.MessageToDict(part.data)
                    continue
                block = _part_to_block(part)
                if block is not None:
                    content.append(block) 


    pending_confirmation = _get_task_pending_confirm(task)

    # A native HITL reply (`ui.kind = hitl_decision`) decides every parked
    # tool call in one go and resumes the agent's suspended reply.
    if hitl_decision is not None and pending_confirmation is not None:
        confirm_results = [
            ConfirmResult(
                confirmed=bool(hitl_decision.get("approved", False)),
                tool_call=tool_call,
            )
            for tool_call in pending_confirmation.tool_calls
        ]
        if confirm_results:
            _set_task_pending_confirm(task, None)
            return UserConfirmResultEvent(
                reply_id=pending_confirmation.reply_id,
                confirm_results=confirm_results,
            )

    # A normal user turn: text plus attachments; renderer input is folded in
    # as text (attachments only are kept from the raw parts).
    blocks: list[TextBlock | DataBlock] = list(content)
    if a2ui_actions:
        lines = [
            f'A2UI action with content:'
            f"{json.dumps(action['action'], ensure_ascii=False)}"
            for action in a2ui_actions
        ]

        blocks.insert(0, TextBlock(text="\n".join(lines)))
    return UserMsg(name="user", content=blocks)



def _local_image_data_url(url: str) -> str | None:
    """Return a ``data:`` URL for a local image reference, or ``None``."""
    if url.startswith(("http://", "https://", "data:")):
        return None
    if url.startswith("file://"):
        path = os.path.expanduser(unquote(urlparse(url).path))
    elif "://" not in url:
        path = os.path.expanduser(url)
    else:
        return None
    if not os.path.isfile(path):
        return None
    mime_type, _ = guess_type(path)
    if not mime_type or not mime_type.startswith("image/"):
        return None
    try:
        with open(path, "rb") as file:
            encoded = base64.b64encode(file.read()).decode("ascii")
    except OSError:
        return None
    return f"data:{mime_type};base64,{encoded}"


def _inline_local_images(value: Any) -> bool:
    """Rewrite local image ``url`` values in an A2UI payload to data URLs."""
    changed = False
    if isinstance(value, dict):
        for key, item in value.items():
            if key == "url" and isinstance(item, str):
                replacement = _local_image_data_url(item)
                if replacement is not None:
                    value[key] = replacement
                    changed = True
            elif _inline_local_images(item):
                changed = True
    elif isinstance(value, list):
        for item in value:
            if _inline_local_images(item):
                changed = True
    return changed


def _inline_a2ui_part_images(part: Part) -> Part:
    """Inline local image references carried by an A2UI data part.

    The renderer only loads ``http(s)`` and ``data:`` image URLs, so a
    ``file://`` URL produced by the agent (e.g. an Image component pointing
    at a local file) would render as a broken image.
    """
    if part.WhichOneof("content") != "data":
        return part
    metadata = json_format.MessageToDict(part.metadata)
    if (
        part.media_type != A2UI_MIME_TYPE
        and metadata.get("mimeType") != A2UI_MIME_TYPE
    ):
        return part
    payload = json_format.MessageToDict(part.data)
    if not _inline_local_images(payload):
        return part
    part.data.CopyFrom(json_format.ParseDict(payload, struct_pb2.Value()))
    return part


async def emit_agent_message(
    updater: TaskUpdater,
    parts: Sequence[Part],
    massage_id: str | None = None,
    metadata: dict[str, Any] | None =None,
    task_state:TaskState =TaskState.TASK_STATE_WORKING,
    task_metadata: dict[str, Any] | None = None,
) -> None:
    """Send agent output as an A2A Message on a status update.

    ``metadata`` is attached to the message itself; ``task_metadata`` is
    attached to the status-update event and merged into the persisted
    task's metadata by the SDK.
    """
    message = updater.new_agent_message(
        [_inline_a2ui_part_images(part) for part in parts],
        metadata=metadata,
    )
    message.extensions.append(A2UI_EXTENSION_URI)
    message.message_id = massage_id if massage_id else  message.message_id
    await updater.update_status(
        state=task_state,
        message=message,
        metadata=task_metadata,
    )


PENDING_CONFIRM_KEY = "pendingConfirmation"


def _update_task_metadata(task: Task, updates: dict[str, Any]) -> None:
    """Merge ``updates`` into the task metadata, keeping other keys."""
    merged = {**json_format.MessageToDict(task.metadata), **updates}
    task.metadata.CopyFrom(json_format.ParseDict(merged, struct_pb2.Struct()))


def _get_task_pending_confirm(
        task: Task,
    ) -> RequireUserConfirmEvent | None:
        """Rebuild the parked confirmation from the task metadata."""
        data = json_format.MessageToDict(task.metadata).get(PENDING_CONFIRM_KEY)
        if not data:
            return None
        return RequireUserConfirmEvent(
            reply_id=data["reply_id"],
            tool_calls=[
                ToolCallBlock(**tool_call) for tool_call in data["tool_calls"]
            ],
        )

def _set_task_pending_confirm(
        task: Task,
        confirmation: RequireUserConfirmEvent | None,
    ) -> dict[str, Any] | None:
        """Persist (or clear) the parked confirmation on the task metadata.

        Returns the JSON payload written, so the caller can also carry it on
        the next status-update event: the SDK replaces the in-memory task
        object with copies while processing status updates, so a bare
        metadata mutation is lost — only event metadata survives across
        requests.
        """
        if confirmation is None:
            _update_task_metadata(task, {PENDING_CONFIRM_KEY: None})
            return None
        payload = {
            "reply_id": confirmation.reply_id,
            "tool_calls": [
                tool_call.model_dump(mode="json")
                for tool_call in confirmation.tool_calls
            ],
        }
        _update_task_metadata(task, {PENDING_CONFIRM_KEY: payload})
        return payload


class AgentScopeExecutor(AgentExecutor):
    """Run one AgentScope agent per A2A context."""

    def __init__(
        self,
        model: str,
        api_key: str,
        card: AgentCard | None = None,
    ) -> None:
        """Remember how to build an agent for a new conversation."""
        self._card = card
        self._model = model
        self._api_key = api_key
        self._mcp_clients: dict[str, MCPClient] = {}
        self._agents: dict[str, Agent] = {}



    async def execute(
        self,
        context: RequestContext,
        event_queue: EventQueue,
    ) -> None:
        """Stream text/activity and suspend for explicit human confirmations."""
        if context.task_id is None or context.context_id is None:
            raise RuntimeError("A2A server did not assign Task/context IDs.")

        context_id = context.context_id
        task_id = context.task_id
        # The agent is what remembers the parked reply awaiting confirmation,
        # so it must be reused across requests of the same context.
        agent = self._agents.get(context_id) 
        if agent is None:
            agent = await _build_agent(self._api_key,self._model)
            self._agents[context_id] = agent

        task = context.current_task
        if task is None:
            task = Task(id=task_id,context_id=context_id, status=TaskStatus(state=TaskState.TASK_STATE_SUBMITTED),)
            # Persist the user's first turn in the task history, mirroring the
            # SDK's TaskManager initial_message handling.
            if context.message is not None:
                user_message = Message()
                user_message.CopyFrom(context.message)
                task.history.append(user_message)
            await event_queue.enqueue_event(task)

        updater = TaskUpdater(event_queue, task_id, context_id)
        await updater.start_work()

        agent_input = _a2a_to_agent_input(context, task)
        a2ui_stream = _a2ui_parser.open_stream(after_rejected_block="continue") if _a2ui_parser is not None else None
          
        tool_progress: dict[str, dict[str, Any]] = {}
        awaiting_confirmation = False
        awaiting_renderer_function = False
        # Reasoning accumulated server-side, keyed by thinking block id, so


        async for event in agent.reply_stream(agent_input,yield_final_msg=True):
            if isinstance(event, TextBlockDeltaEvent):

                if a2ui_stream:
                    # async for part in stream_response_to_parts(stream=a2ui_stream, token_stream= event.delta, version=A2UI_VERSION):
                    #     await emit_agent_message(updater, [part])
                    
                    parts = to_a2a_parts(a2ui_stream.feed(event.delta),version=A2UI_VERSION)
                    for part in parts:
                        if part.WhichOneof('content')=='data':
                            data = get_a2ui_data(part)
                            if data is not None and "callRendererFunction" in data:
                                awaiting_renderer_function = True
                                await emit_agent_message(
                                    updater,
                                    [part],
                                    task_state=TaskState.TASK_STATE_WORKING,
                                )
                                break
                            await emit_agent_message(updater, [part])
                    if awaiting_renderer_function:
                        break


                await emit_agent_message(
                    updater, 
                    parts=[Part(text=event.delta)],
                    massage_id=event.block_id,
                    # metadata={"ui.kind":"thinking"}
                    )

        

            elif isinstance(event, DataBlockStartEvent):
                await updater.add_artifact(
                    parts=[],
                    artifact_id=event.block_id,
                    name=event.name,
                    metadata=event.metadata or None,
                    append=False,
                    last_chunk=False,
                )

            elif isinstance(event, DataBlockDeltaEvent):
                await updater.add_artifact(
                    parts=[
                        # Part(
                        #     data=_json_value(event.data if event.data else None),
                        #     metadata=event.metadata or None,
                        #     media_type=event.media_type or None,
                        #     # media_type='application/octet-stream' if event.data else None,
                        # ),
                         Part(
                            url=event.url if event.url  else None,
                            metadata=event.metadata or None,
                            media_type=event.media_type or None,
                            filename=event.metadata.get("artifact", {}).get("name") if event.metadata else None,
                        ),

                    ],
                    artifact_id=event.block_id,
                    append=True,
                )

            elif isinstance(event, DataBlockEndEvent):
                await updater.add_artifact(
                    parts=[],
                    artifact_id=event.block_id,
                    append=True,
                    last_chunk=True,
                )
            
            elif isinstance(event, ThinkingBlockStartEvent):
               await emit_agent_message(
                    updater, 
                    parts=[Part(text="")],
                    massage_id=event.block_id,
                    metadata={"ui.kind":"thinking"}
                    )

            elif isinstance(event, ThinkingBlockDeltaEvent):
               await emit_agent_message(
                    updater, 
                    parts=[Part(text=event.delta)],
                    massage_id=event.block_id,
                    metadata={"ui.kind":"thinking"}
                    )
                       
            elif isinstance(event, ThinkingBlockEndEvent):
               await emit_agent_message(
                    updater, 
                    parts=[Part(text="")],
                    massage_id=event.block_id,
                    metadata={"ui.kind":"thinking"}
                    )
                         
            elif isinstance(event, ToolCallStartEvent):
                await emit_agent_message(
                    updater, 
                    parts=[Part(text="")],
                    massage_id=event.tool_call_id,
                    metadata={"ui.kind":"tool_call"}
                    )

                tool_progress[event.tool_call_id] = {
                    "name": event.tool_call_name,
                    "status": "pending",
                    "arguments": "",
                    "result": "",
                }
           
            elif isinstance(event, ToolCallDeltaEvent):
                tool_progress[event.tool_call_id]["arguments"] += event.delta
            elif isinstance(event, ToolCallEndEvent):
                tool_progress[event.tool_call_id]["status"] = "pending"
                await emit_agent_message(
                    updater, 
                    parts=[Part(data=_json_value({
                            "name": tool_progress[event.tool_call_id]["name"],
                            "arguments": tool_progress[event.tool_call_id]["arguments"],
                            "icon": "tool",
                            "status": "pending"
                             }))
                          ],
                    massage_id=event.tool_call_id,
                    metadata={ "ui.kind": "tool_call", "ui.callId": event.tool_call_id}
                    )

            elif isinstance(event, ToolResultStartEvent):
                await emit_agent_message(
                    updater, 
                    parts=[Part(data=_json_value({
                            "name": event.tool_call_name,
                            "status": "running"
                             }))
                        ],
                    massage_id=event.tool_call_id,
                    metadata={ "ui.kind": "tool_result", "ui.callId": event.tool_call_id}
                    )

                tool_progress[event.tool_call_id] = {
                    "name": event.tool_call_name,
                    "status": "running",
                    "result": "",
                    "status_text":""
                }

            elif isinstance(event, ToolResultTextDeltaEvent):
                if event.tool_call_id in tool_progress:
                    tool_progress[event.tool_call_id]["result"] += event.delta
            elif isinstance(event, ToolResultDataDeltaEvent):
                if event.tool_call_id in tool_progress:
                    tool_progress[event.tool_call_id]["result"] += (
                        f"[{event.media_type} content omitted]"
                    )
            elif isinstance(event, ToolResultEndEvent):
                if event.tool_call_id in tool_progress:
                    state = tool_progress[event.tool_call_id]
                    result_state = getattr(event.state, "value", event.state)
                    state["status"] = (
                        "success" if result_state == "success" else "error"
                    )
                    if state["status"] == "error":
                        state["statusText"] = str(result_state).title()

                    await emit_agent_message(
                        updater, 
                        parts=[Part(data=_json_value({
                            "name": tool_progress[event.tool_call_id]["name"],
                            "result": state.get("result"),
                            "status": state["status"],
                            "status_text": state.get("statusText")
                             }))
                        ],
                        massage_id=event.tool_call_id,
                        metadata={ "ui.kind": "tool_result", "ui.callId": event.tool_call_id}
                        )
          
            elif isinstance(event, RequireUserConfirmEvent):
                awaiting_confirmation = True
                confirm_payload = _set_task_pending_confirm(task, event)
                for tool_call in event.tool_calls:
                    tool_progress[tool_call.id] = {
                        "name": tool_call.name,
                        "status": "pending",
                        "arguments": tool_call.input,
                        "result": "",
                    }
                    await emit_agent_message(
                        updater=updater,
                        parts=[Part(data=_json_value({
                            "tool_call_id": tool_call.id,
                            "title": f"Approve tool call: {tool_call.name}",
                            "description": f"Tool arguments:\n{tool_call.input}",
                            "risk": "info",
                            "confirmLabel": "Allow",
                            "cancelLabel": "Reject",
                        }))],
                        metadata={"ui.kind": "hitl_request", "ui.callId": tool_call.id},
                        task_state=TaskState.TASK_STATE_INPUT_REQUIRED,
                        task_metadata={PENDING_CONFIRM_KEY: confirm_payload},
                    )
                     
            elif isinstance(event,Msg):
                print(f'{event.model_dump(mode="json")}')

        if (
            a2ui_stream is not None
            and not _get_task_pending_confirm(task)
            and not awaiting_renderer_function
        ):
            # The stream holds back text that might start a tag; close it to
            # get the final parts of the reply.
            try:
                parts = to_a2a_parts(a2ui_stream.close(),A2UI_VERSION)
                if parts:
                    has_renderer_call = any(
                        (data := get_a2ui_data(part)) is not None
                        and "callRendererFunction" in data
                        for part in parts
                    )
                    awaiting_renderer_function = has_renderer_call
                    await emit_agent_message(
                        updater,
                        parts,
                        task_state=TaskState.TASK_STATE_WORKING,
                    )
            except A2uiError as e:
                logger.warning("A2UI stream close failed: %s", e)

        if not _get_task_pending_confirm(task) and not awaiting_renderer_function:
            await updater.complete()



    async def cancel(
        self,
        context: RequestContext,
        event_queue: EventQueue,
    ) -> None:
        """Mark the Task canceled at the client's request."""
        if context.task_id is None or context.context_id is None:
            raise RuntimeError("Cannot cancel a Task without IDs.")
        await TaskUpdater(
            event_queue,
            context.task_id,
            context.context_id,
        ).cancel()

    async def aclose(self) -> None:
        """Close all per-conversation MCP connections."""
        clients = list(self._mcp_clients.values())
        self._mcp_clients.clear()
        for client in clients:
            await client.close()




def create_fastapi_app(
    base_url: str,
    model: str,
    api_key: str,
    cors_origins: list[str] | None = None,
) -> FastAPI:
    """Build the A2A 1.0 application serving the agent using FastAPI.

    Browser renderers send a CORS preflight ``OPTIONS`` before posting a
    JSON-RPC request, so the app answers preflights for the origins it is
    configured with.
    """
    card = _create_agent_card(base_url)
    executor = AgentScopeExecutor(card=card, model=model, api_key=api_key)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncGenerator[None, None]:
        try:
            yield
        finally:
            await executor.aclose()

    handler = DefaultRequestHandler(
        agent_executor=executor,
        task_store=ChunkMergingTaskStore(),
        agent_card=card,
    )
    app = FastAPI()
    add_a2a_routes_to_fastapi(
        app,
        agent_card_routes=create_agent_card_routes(card),
        jsonrpc_routes=create_jsonrpc_routes(handler, rpc_url='/',enable_v0_3_compat=True),
        rest_routes=create_rest_routes(handler, path_prefix="",enable_v0_3_compat=True),
   )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins or ["*"],
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
        expose_headers=["X-A2A-Extensions"],
        max_age=600,
    )
    return app

    

def create_app() -> FastAPI:
    """Build the FastAPI app from environment variables.

    Uvicorn's reload workers import this factory in a fresh process, so the
    configuration is passed via environment variables set in ``main``.
    """
    host = os.environ.get("A2A_HOST", "0.0.0.0")
    port = os.environ.get("A2A_PORT", "9999")
    model = os.environ.get("A2A_MODEL", "deepseek-flash")
    cors_origins = [
        origin
        for origin in os.environ.get("A2A_CORS_ORIGINS", "").split(",")
        if origin
    ] or None

    api_key = os.environ.get("DEEPSEEK_API_KEY")
    if not api_key:
        raise RuntimeError(
            "Set the DEEPSEEK_API_KEY environment variable before running "
            "this demo.",
        )

    return create_fastapi_app(
        base_url=f"http://{host}:{port}",
        model=model,
        api_key=api_key,
        cors_origins=cors_origins,
    )


def main() -> None:
    """The main entry point of the server."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="deepseek-flash")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=9999)
    parser.add_argument(
        "--cors-origin",
        action="append",
        dest="cors_origins",
        metavar="ORIGIN",
        help=(
            "Allow this origin in CORS preflights (repeatable, e.g. "
            "http://localhost:5173). Defaults to every origin."
        ),
    )
    args = parser.parse_args()

    os.environ["A2A_HOST"] = args.host
    os.environ["A2A_PORT"] = str(args.port)
    os.environ["A2A_MODEL"] = args.model
    os.environ["A2A_CORS_ORIGINS"] = ",".join(args.cors_origins or [])

    uvicorn.run(
        "server_task:create_app",
        factory=True,
        host=args.host,
        port=args.port,
        log_level="debug",
        reload=True,
        reload_dirs=[str(Path(__file__).resolve().parent)],
    )


if __name__ == "__main__":
    main()
