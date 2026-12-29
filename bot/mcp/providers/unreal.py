# encoding:utf-8
import os
import re
import time
from typing import Any, Dict, List, Optional, Tuple

from bot.mcp.provider import (
    MCPProvider,
    extract_image_paths_from_result,
    normalize_local_image_path,
    preserve_image_block,
    preserve_local_image,
    safe_conf_get,
)
from bot.unreal.unreal_mcp_client import UnrealMCPClient
from common.model_status import model_state
from common.log import logger


class UnrealProvider(MCPProvider):
    name = "unreal"

    _MTIME_SKEW_TOLERANCE_SECONDS = 2.0
    _RENDER_INTENT_PATTERN = re.compile(
        r"take_high_res_screenshot|CaptureEditorViewport|capture_viewport|render_to_file|save_image|export_render|MoviePipeline",
        flags=re.IGNORECASE,
    )
    _IMAGE_CAPTURE_TOOL_KEYWORDS = ("captureeditorviewport", "captureviewport", "screenshot")
    _READ_IMAGE_TOOLS = {"readimagefile"}

    def enabled(self) -> bool:
        return any(
            isinstance(state, dict) and state.get("unreal_mcp_enabled")
            for state in model_state._model_states.values()
        )

    async def ready(self, session_id: Optional[str] = None) -> bool:
        if not session_id or not model_state.is_unreal_mcp_enabled(session_id):
            return False
        if not UnrealMCPClient.is_session_allowed(session_id):
            logger.info(f"[UnrealMCP] 会话 {session_id} 不在 allowed_users 列表中，跳过 Unreal 工具")
            return False
        if not UnrealMCPClient().is_ready():
            logger.info("[UnrealMCP] 本机 Unreal 编辑器 MCP 端口不可达，跳过 Unreal 工具")
            return False
        return True

    def connect(self):
        client = UnrealMCPClient()
        return client.connect()

    def instructions(self) -> str:
        return UnrealMCPClient.instructions()

    @staticmethod
    def _unwrap_call(tool_name: str, arguments: Optional[Dict[str, Any]]) -> Tuple[str, str, Dict[str, Any]]:
        args = arguments or {}
        if tool_name in ("unreal_call_tool", "call_tool"):
            toolset_name = str(args.get("toolset_name") or "")
            inner_tool_name = str(args.get("tool_name") or "")
            inner_args = args.get("arguments")
            if not isinstance(inner_args, dict):
                inner_args = {}
            return toolset_name, inner_tool_name, inner_args
        return "", tool_name, args

    @classmethod
    def _record_resolved_path(
        cls,
        inner_tool_name: str,
        inner_args: Dict[str, Any],
        raw_result: Any,
        state: Dict[str, Any],
    ) -> None:
        if inner_tool_name.lower() != "resolvepath":
            return
        virtual_path = inner_args.get("path")
        if not isinstance(virtual_path, str) or not virtual_path.strip():
            return
        candidates = extract_image_paths_from_result(raw_result)
        # ResolvePath returns directories (e.g. F:/.../Saved) without image extensions,
        # so also scan structured_content / text for drive-letter paths.
        if not candidates:
            raw_texts = []
            for key in ("structured_content", "structuredContent"):
                structured = getattr(raw_result, key, None)
                if structured is not None:
                    raw_texts.append(str(structured))
            for block in getattr(raw_result, "content", []) or []:
                text = block.get("text", "") if isinstance(block, dict) else getattr(block, "text", "")
                if isinstance(text, str):
                    raw_texts.append(text)
            for text in raw_texts:
                for match in re.findall(r"(?<![A-Za-z])[A-Za-z]:(?:\\\\|[\\/])[^\r\n\"'<>|`]*", text):
                    norm = normalize_local_image_path(match)
                    if norm and os.path.isdir(norm):
                        candidates.append(norm)
        for resolved in candidates:
            if os.path.isdir(resolved):
                mapping = state.setdefault("unreal_resolved_paths", {})
                mapping[virtual_path.rstrip("/")] = resolved
                logger.info(
                    "[UnrealMCP] cached resolved path: %s -> %s",
                    virtual_path,
                    resolved,
                )
                break

    @staticmethod
    def _resolve_virtual_path(path: str, state: Dict[str, Any]) -> str:
        if not isinstance(path, str) or not path.startswith("/"):
            return path
        mapping = state.get("unreal_resolved_paths") or {}
        best_prefix = ""
        best_real = ""
        for virtual_prefix, real_dir in mapping.items():
            if path == virtual_prefix or path.startswith(virtual_prefix + "/"):
                if len(virtual_prefix) > len(best_prefix):
                    best_prefix = virtual_prefix
                    best_real = real_dir
        if best_prefix:
            rel = path[len(best_prefix):].lstrip("/")
            return os.path.normpath(os.path.join(best_real, rel))
        return path

    @classmethod
    def _extract_script_text(cls, inner_args: Dict[str, Any]) -> str:
        script = inner_args.get("script")
        if isinstance(script, dict):
            return str(script.get("content") or "")
        if isinstance(script, str):
            return script
        return str(inner_args)

    async def on_call_tool(
        self,
        connection: Any,
        tool_name: str,
        arguments: Dict[str, Any],
        context: Optional[Dict[str, Any]] = None,
    ) -> Any:
        if isinstance(context, dict):
            now = time.time()
            context.setdefault("_unreal_turn_started_at", now)
            timestamps = context.setdefault("_unreal_tool_started_at", {})
            _, inner_tool_name, _ = self._unwrap_call(tool_name, arguments)
            key = inner_tool_name or tool_name
            timestamps[key] = now
        return await super().on_call_tool(connection, tool_name, arguments, context)

    async def on_result(
        self,
        tool_name: str,
        arguments: Dict[str, Any],
        raw_result: Any,
        state: Dict[str, Any],
        context: Optional[Dict[str, Any]] = None,
    ) -> Tuple[str, bool]:
        is_error = bool(getattr(raw_result, "is_error", getattr(raw_result, "isError", False)))
        serialized = UnrealMCPClient.serialize_result(raw_result)
        if is_error:
            return serialized, is_error

        toolset_name, inner_tool_name, inner_args = self._unwrap_call(tool_name, arguments)
        inner_lower = inner_tool_name.lower()

        self._record_resolved_path(inner_tool_name, inner_args, raw_result, state)
        if inner_lower == "resolvepath":
            return serialized, is_error

        is_python_exec = inner_lower == "execute_python"
        is_read_image = inner_lower in self._READ_IMAGE_TOOLS
        is_capture_tool = any(kw in inner_lower for kw in self._IMAGE_CAPTURE_TOOL_KEYWORDS)
        script_text = self._extract_script_text(inner_args) if is_python_exec else ""
        has_render_intent = is_capture_tool or (
            is_python_exec and bool(self._RENDER_INTENT_PATTERN.search(script_text))
        )

        if not (is_python_exec or is_read_image or is_capture_tool):
            return serialized, is_error

        started_at = None
        turn_started_at = None
        if isinstance(context, dict):
            turn_started_at = context.get("_unreal_turn_started_at")
            started_at = (context.get("_unreal_tool_started_at") or {}).get(inner_tool_name or tool_name)

        if is_read_image:
            # ReadImageFile runs after execute_python wrote the file, so validate against turn start.
            min_mtime = (
                turn_started_at - self._MTIME_SKEW_TOLERANCE_SECONDS
                if turn_started_at is not None
                else None
            )
        else:
            min_mtime = (
                started_at - self._MTIME_SKEW_TOLERANCE_SECONDS
                if started_at is not None
                else None
            )

        extra_paths: List[str] = []
        if is_read_image:
            raw_arg_path = inner_args.get("path") or inner_args.get("filename")
            if isinstance(raw_arg_path, str):
                extra_paths.append(self._resolve_virtual_path(raw_arg_path, state))

        raw_candidates = extract_image_paths_from_result(raw_result, extra_paths=extra_paths)
        candidates = [self._resolve_virtual_path(p, state) for p in raw_candidates]
        candidates = list(dict.fromkeys(candidates))

        captured_count = 0
        skip_reasons: List[Tuple[str, str]] = []
        for source_path in candidates:
            try:
                target_path, skip_reason = preserve_local_image(
                    source_path,
                    prefix="unreal",
                    state=state,
                    state_key="unreal_image_paths",
                    context=context,
                    min_mtime=min_mtime,
                )
                if target_path:
                    captured_count += 1
                    logger.info(
                        "[UnrealMCP] captured render image: toolset=%s tool=%s source=%s size=%s",
                        toolset_name or "n/a",
                        inner_tool_name or tool_name,
                        source_path,
                        os.path.getsize(target_path),
                    )
                elif skip_reason:
                    skip_reasons.append((source_path, skip_reason))
            except Exception:
                skip_reasons.append((source_path, "copy_failed"))
                logger.exception(
                    "[UnrealMCP] failed to preserve render image: toolset=%s tool=%s",
                    toolset_name or "n/a",
                    inner_tool_name or tool_name,
                )

        # Fallback: if a viewport capture / screenshot tool returned an inline image block
        # and no rendered file has been captured yet, preserve the image block.
        if (
            captured_count == 0
            and is_capture_tool
            and not (state.get("unreal_image_paths") or [])
        ):
            for block in getattr(raw_result, "content", []) or []:
                target_path = preserve_image_block(
                    block,
                    prefix="unreal",
                    state=state,
                    state_key="unreal_image_paths",
                    context=context,
                )
                if target_path:
                    captured_count += 1
                    logger.info(
                        "[UnrealMCP] captured image block: toolset=%s tool=%s size=%s",
                        toolset_name or "n/a",
                        inner_tool_name or tool_name,
                        os.path.getsize(target_path),
                    )

        if captured_count == 0:
            all_duplicates = bool(skip_reasons) and all(r == "duplicate_source" for _, r in skip_reasons)
            if has_render_intent and not all_duplicates:
                logger.warning(
                    "[UnrealMCP] render image not captured: toolset=%s tool=%s candidates=%s reasons=%s",
                    toolset_name or "n/a",
                    inner_tool_name or tool_name,
                    candidates,
                    skip_reasons or "no_candidate_paths",
                )
            elif skip_reasons and not all_duplicates:
                logger.info(
                    "[UnrealMCP] skipped non-render image candidates: toolset=%s tool=%s reasons=%s",
                    toolset_name or "n/a",
                    inner_tool_name or tool_name,
                    skip_reasons,
                )

        return serialized, is_error

    @property
    def max_tool_rounds(self) -> int:
        return int(safe_conf_get("unreal_mcp_max_tool_rounds") or 50)

    @property
    def lock_timeout(self) -> Optional[float]:
        return float(safe_conf_get("unreal_mcp_lock_timeout") or 120.0)

    def is_cacheable_tool(self, tool_name: str, arguments: Dict[str, Any]) -> bool:
        # 元工具查询（列出工具集、描述工具集和工具参数等）结果稳定且体量较大，缓存能显著提速并节省 Token
        lower = tool_name.lower()
        if lower in ("unreal_list_toolsets", "unreal_describe_toolsets", "unreal_describe_tools", "list_toolsets", "describe_toolsets", "describe_tools"):
            return True
        return False
