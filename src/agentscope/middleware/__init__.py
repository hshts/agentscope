# -*- coding: utf-8 -*-
"""Middleware system for AgentScope agents."""

from ._base import MiddlewareBase
from ._present_artifact import (
    ArtifactRef,
    PresentArtifactMiddleware,
    extract_artifact_paths,
    is_artifact_tool_name,
    normalize_artifact_path,
)
from ._rag import RAGMiddleware
from ._budget import ReplyBudgetControlMiddleware
from ._longterm_memory import (
    AgenticMemoryMiddleware,
    Mem0Middleware,
    ReMeMiddleware,
)
from ._tracing import TracingMiddleware
from ._tts_middleware import TTSMiddleware
from ._model_router import ChatModelCandidate, ModelRouterMiddleware

__all__ = [
    "MiddlewareBase",
    "AgenticMemoryMiddleware",
    "Mem0Middleware",
    "ReMeMiddleware",
    "RAGMiddleware",
    "ArtifactRef",
    "PresentArtifactMiddleware",
    "extract_artifact_paths",
    "is_artifact_tool_name",
    "normalize_artifact_path",
    "TracingMiddleware",
    "ReplyBudgetControlMiddleware",
    "TTSMiddleware",
    "ChatModelCandidate",
    "ModelRouterMiddleware",
]
