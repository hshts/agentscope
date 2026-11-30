# -*- coding: utf-8 -*-
"""In-memory A2A task store that merges streaming chunk messages.

During streaming every text delta is published as its own A2A ``Message``
that reuses the reply block's ``message_id``. This store concatenates chunks
that share a ``message_id`` on ``save``, so the persisted task carries a
single complete message per block instead of one history entry per chunk.
Writes are debounced per task, and ``get`` serves the pending in-memory
state so ``tasks/get`` always sees the accumulated reply.
"""

import asyncio
from collections.abc import Sequence
from typing import Any

from a2a.server.context import ServerCallContext
from a2a.server.tasks import InMemoryTaskStore
from a2a.types import Artifact, Message, Part, Role, Task, TaskState

class ChunkMergingTaskStore(InMemoryTaskStore):
    """In-memory task store that merges streaming chunk messages.

    During streaming every text delta is published as its own A2A ``Message``
    that reuses the reply block's ``message_id``. The SDK's ``TaskManager``
    persists each such status update, so an unmodified store ends up with one
    history entry per chunk. This store concatenates chunks that share a
    ``message_id`` on ``save``, so the persisted task carries a single
    complete message per block instead of one entry per chunk.

    Writes are debounced per task: while a task is ``working``, ``save`` only
    merges the new chunk into the in-memory task and resets a short timer, so
    a stream of chunks collapses into one batched write once the stream
    pauses. Reads (`get`) serve the pending in-memory state, so `tasks/get`
    always sees the accumulated reply. Terminal and parked states (completed,
    failed, canceled, input/auth required, …) flush immediately.
    """

    def __init__(
        self,
        flush_interval: float = 0.1,
        **kwargs: Any,
    ) -> None:
        """Initialize the store.

        Args:
            flush_interval: Debounce delay in seconds. ``0`` disables
                batching and writes through on every ``save``.
        """
        super().__init__(**kwargs)
        self._flush_interval = flush_interval
        self._pending: dict[str, Task] = {}
        self._pending_context: dict[str, ServerCallContext] = {}
        self._timers: dict[str, asyncio.Task] = {}

    @staticmethod
    def _merge_messages(messages: Sequence[Message]) -> list[Message]:
        """Merge chunks that share a ``message_id`` into one message.

        Streaming deltas of one reply are separate messages with the same
        ``message_id`` (the block id) and role; their parts are folded into
        the block's message and consecutive text parts are coalesced into a
        single text part. Repeated snapshots of a block (same text already
        merged) are skipped, so re-publishing a complete message never
        duplicates it. Messages with a unique ``message_id`` (user turns,
        A2UI data parts, complete messages) pass through untouched.
        """
        merged: list[Message] = []
        index: dict[tuple[str, Role], Message] = {}
        for message in messages:
            key = (message.message_id, message.role)
            target = index.get(key)
            if target is None:
                index[key] = message
                ChunkMergingTaskStore._coalesce_parts(message)
                merged.append(message)
            else:
                ChunkMergingTaskStore._merge_into(target, message)
        return merged

    @staticmethod
    def _merge_into(target: Message, message: Message) -> None:
        """Fold ``message`` into ``target``, appending only new content.

        Text parts append only the delta beyond what ``target`` already
        holds; a part already fully contained in ``target`` (a repeated
        snapshot of the same block) is skipped. Non-text parts are appended
        as-is.
        """
        for part in message.parts:
            if part.WhichOneof("content") != "text":
                target.parts.append(part)
                continue
            if not target.parts:
                target.parts.append(part)
                continue
            last = target.parts[-1]
            if last.WhichOneof("content") != "text":
                target.parts.append(part)
                continue
            if part.text.startswith(last.text):
                # Re-published snapshot: everything is already merged.
                delta = part.text[len(last.text):]
                if delta:
                    last.text += delta
            else:
                last.text += part.text

    @staticmethod
    def _append_parts(
        message: Message | Artifact, parts: Sequence[Part]
    ) -> None:
        """Append ``parts``, merging consecutive text parts."""
        for part in parts:
            if (
                part.WhichOneof("content") == "text"
                and message.parts
                and message.parts[-1].WhichOneof("content") == "text"
            ):
                message.parts[-1].text += part.text
            else:
                message.parts.append(part)

    @staticmethod
    def _coalesce_parts(message: Message | Artifact) -> None:
        """Collapse consecutive text parts into a single one.

        Non-text parts (e.g. A2UI data parts) stay in their stream position
        and delimit separate text runs.
        """
        parts = list(message.parts)
        del message.parts[:]
        ChunkMergingTaskStore._append_parts(message, parts)

    @staticmethod
    def _merge_task(task: Task) -> None:
        """Merge streaming chunks of ``task`` in place (message + artifacts).

        ``status.message`` carries the newest chunk while older chunks live
        in ``history``; the two are merged as one stream and split back the
        same way (newest on ``status.message``) so the SDK invariants still
        hold. Each chunk is folded into its block exactly once: the merged
        block replaces the older chunks in ``history``, and ``status.message``
        gets a copy of the complete block, so the same content is never
        extended twice when the SDK moves it into ``history`` on the next
        save. Messages with a unique ``message_id`` (user turns, A2UI data
        parts, complete messages) pass through untouched. Artifact chunks
        streamed with ``add_artifact`` are coalesced the same way:
        consecutive text parts of each artifact become a single text part.
        """
        status = task.status
        has_status_message = status.HasField("message")
        messages: list[Message] = list(task.history)
        if has_status_message:
            # The SDK builds each status from the same protobuf sub-message,
            # so the status message may share parts containers with an older
            # snapshot. Copy it first so merging never aliases those.
            fresh = Message()
            fresh.CopyFrom(status.message)
            messages.append(fresh)
        merged = ChunkMergingTaskStore._merge_messages(messages)
        del task.history[:]
        task.history.extend(merged[:-1] if has_status_message else merged)
        for artifact in task.artifacts:
            ChunkMergingTaskStore._coalesce_parts(artifact)
        if has_status_message:
            status.message.Clear()
            status.message.CopyFrom(merged[-1])

    async def save(
        self, task: Task, context: ServerCallContext
    ) -> None:
        """Merge chunks into ``task`` and schedule a batched store write.

        While the task is in a streaming state (``working``) the write is
        debounced: the merged task is kept in memory and a short timer is
        reset, so a burst of chunk events collapses into a single write.
        Non-streaming states (terminal, input/auth required) flush
        immediately because nothing follows them. ``flush_interval == 0``
        disables batching entirely (write-through).
        """
        ChunkMergingTaskStore._merge_task(task)
        if (
            self._flush_interval <= 0
            or task.status.state != TaskState.TASK_STATE_WORKING
        ):
            await self._flush(task, context)
            return
        self._pending[task.id] = task
        self._pending_context[task.id] = context
        self._arm_timer(task.id)

    async def _flush(
        self, task: Task, context: ServerCallContext
    ) -> None:
        """Write a single task to the underlying store, dropping its timer.

        When the task is still pending the pending object is flushed instead:
        it already carries every chunk merged so far, while the ``task``
        passed in by the SDK may share protobuf sub-messages with an earlier
        pending snapshot, which re-merging would double-append.
        """
        pending = self._pending.pop(task.id, None)
        context = self._pending_context.pop(task.id, context)
        self._cancel_timer(task.id)
        if pending is not None:
            ChunkMergingTaskStore._merge_task(pending)
            await super().save(pending, context)
            return
        await super().save(task, context)

    def _cancel_timer(self, task_id: str) -> None:
        """Cancel the debounce timer of ``task_id``, if any."""
        timer = self._timers.pop(task_id, None)
        if timer is not None and not timer.done():
            timer.cancel()

    def _arm_timer(self, task_id: str) -> None:
        """Reset the debounce timer of ``task_id`` to ``_flush_interval``."""
        self._cancel_timer(task_id)
        self._timers[task_id] = asyncio.create_task(
            self._flush_pending(task_id),
        )

    async def _flush_pending(self, task_id: str) -> None:
        """Flush the pending task after the debounce window elapsed."""
        await asyncio.sleep(self._flush_interval)
        task = self._pending.pop(task_id, None)
        context = self._pending_context.pop(task_id, None)
        self._timers.pop(task_id, None)
        if task is None or context is None:
            return
        await super().save(task, context)

    async def get(
        self, task_id: str, context: ServerCallContext
    ) -> Task | None:
        """Return the pending in-memory task, falling back to the store.

        During streaming the pending task already carries every merged chunk,
        so ``tasks/get`` observes the accumulated reply without waiting for
        the debounced write.
        """
        if task_id in self._pending:
            return self._pending[task_id]
        return await super().get(task_id, context)

    async def delete(
        self, task_id: str, context: ServerCallContext
    ) -> None:
        """Delete a task, cancelling any pending debounce timer."""
        self._cancel_timer(task_id)
        self._pending.pop(task_id, None)
        self._pending_context.pop(task_id, None)
        await super().delete(task_id, context)
