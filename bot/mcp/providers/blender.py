# encoding:utf-8
import os
import re
import time
from typing import Any, Dict, List, Optional, Tuple

from bot.blender.blender_mcp_client import BlenderMCPClient
from bot.mcp.provider import (
    MCPProvider,
    SUPPORTED_IMAGE_EXTENSIONS,
    extract_image_paths_from_obj,
    extract_image_paths_from_result,
    extract_image_paths_from_text,
    normalize_local_image_path,
    preserve_local_image,
    safe_conf_get,
)
from common.log import logger
from common.model_status import model_state


class BlenderProvider(MCPProvider):
    name = "blender"

    RENDER_PATH_TOOLS = {"render_viewport_to_path", "render_thumbnail_to_path"}
    CODE_EXECUTION_TOOLS = {"execute_blender_code", "execute_blender_code_for_cli"}
    SUPPORTED_IMAGE_EXTENSIONS = SUPPORTED_IMAGE_EXTENSIONS
    _RENDER_CODE_INTENT_PATTERN = re.compile(
        r"bpy\.ops\.render\.render|write_still\s*=\s*True|\.save_render\s*\(",
        flags=re.IGNORECASE,
    )
    _MTIME_SKEW_TOLERANCE_SECONDS = 2.0

    def enabled(self) -> bool:
        return any(
            isinstance(state, dict) and state.get("blender_mcp_enabled")
            for state in model_state._model_states.values()
        )

    async def ready(self, session_id: Optional[str] = None) -> bool:
        if not session_id or not model_state.is_blender_mcp_enabled(session_id):
            return False
        cmd = safe_conf_get("blender_mcp_command")
        if not cmd:
            return False
        # 如果配置的是本地文件路径，校验其是否存在
        if os.path.sep in cmd and not os.path.exists(cmd):
            logger.warning(f"[BlenderMCP] 配置的 blender_mcp_command 不存在: {cmd}")
            return False
        return True

    def connect(self):
        client = BlenderMCPClient()
        return client.connect()

    async def on_call_tool(
        self,
        connection: Any,
        tool_name: str,
        arguments: Dict[str, Any],
        context: Optional[Dict[str, Any]] = None,
    ) -> Any:
        if isinstance(context, dict):
            timestamps = context.setdefault("_blender_tool_started_at", {})
            timestamps[tool_name] = time.time()
        return await super().on_call_tool(connection, tool_name, arguments, context)

    async def on_result(
        self,
        tool_name: str,
        arguments: Dict[str, Any],
        raw_result: Any,
        state: Dict[str, Any],
        context: Optional[Dict[str, Any]] = None,
    ):
        serialized, is_error = await super().on_result(
            tool_name, arguments, raw_result, state, context
        )
        if is_error:
            return serialized, is_error

        is_render_tool = tool_name in self.RENDER_PATH_TOOLS
        is_code_tool = tool_name in self.CODE_EXECUTION_TOOLS
        if not (is_render_tool or is_code_tool):
            return serialized, is_error

        started_at = None
        if isinstance(context, dict):
            started_at = (context.get("_blender_tool_started_at") or {}).get(tool_name)
        min_mtime = (
            started_at - self._MTIME_SKEW_TOLERANCE_SECONDS
            if is_code_tool and started_at is not None
            else None
        )

        candidates = self._image_paths_from_result(tool_name, arguments, raw_result)
        captured_count = 0
        skip_reasons: List[Tuple[str, str]] = []

        for source_path in candidates:
            try:
                target_path, skip_reason = preserve_local_image(
                    source_path,
                    prefix="blender",
                    state=state,
                    state_key="blender_image_paths",
                    context=context,
                    min_mtime=min_mtime,
                )
                if target_path:
                    captured_count += 1
                    logger.info(
                        "[BlenderMCP] captured render image: tool=%s source=%s size=%s",
                        tool_name,
                        source_path,
                        os.path.getsize(target_path),
                    )
                elif skip_reason:
                    skip_reasons.append((source_path, skip_reason))
            except Exception:
                skip_reasons.append((source_path, "copy_failed"))
                logger.exception("[BlenderMCP] failed to preserve render image: tool=%s", tool_name)

        if captured_count == 0:
            code_text = str((arguments or {}).get("code") or "") if is_code_tool else ""
            has_render_intent = is_render_tool or bool(self._RENDER_CODE_INTENT_PATTERN.search(code_text))
            if has_render_intent:
                logger.warning(
                    "[BlenderMCP] render image not captured: tool=%s candidates=%s reasons=%s",
                    tool_name,
                    candidates,
                    skip_reasons or "no_candidate_paths",
                )
            elif skip_reasons:
                logger.info(
                    "[BlenderMCP] skipped non-render image candidates: tool=%s reasons=%s",
                    tool_name,
                    skip_reasons,
                )

        return serialized, is_error

    @classmethod
    def _normalize_candidate_path(cls, raw_path: str) -> str:
        return normalize_local_image_path(raw_path)

    @classmethod
    def _extract_paths_from_obj(cls, obj: Any):
        return extract_image_paths_from_obj(obj)

    @classmethod
    def _extract_paths_from_text(cls, text: str) -> List[str]:
        return extract_image_paths_from_text(text)

    @classmethod
    def _image_paths_from_result(cls, tool_name: str, arguments: Dict[str, Any], raw_result: Any):
        is_render_tool = tool_name in cls.RENDER_PATH_TOOLS
        is_code_tool = tool_name in cls.CODE_EXECUTION_TOOLS
        if not (is_render_tool or is_code_tool):
            return []

        extra_paths = []
        if is_render_tool:
            for arg_key in ("output_path", "path"):
                value = (arguments or {}).get(arg_key)
                if isinstance(value, str):
                    extra_paths.append(value)

        return extract_image_paths_from_result(raw_result, extra_paths=extra_paths)

    def instructions(self) -> str:
        return (
            "\n\n[Blender MCP 工具调用规范]\n"
            "你可以通过 Blender MCP 工具查看、创建和修改当前 Blender 场景中的对象、材质、骨骼与动画。\n"
            "可以使用 execute_blender_code 运行 Python 脚本来实现 3D 建模、渲染与场景修改自动化。\n"
            "当用户要求渲染、预览或把图片发给他看时：\n"
            "1. 优先使用 render_viewport_to_path 输出图片；如果必须通过 execute_blender_code 渲染，"
            "在 Windows 下不要使用 `/tmp/...`，请使用 `os.path.join(tempfile.gettempdir(), ...)` 生成带盘符的完整绝对路径，"
            "并在 result[\"output\"] 中返回该路径。\n"
            "2. 系统会自动把渲染出的图片发送给用户，最终回复中不要输出任何本机绝对路径（如 C:\\...、/tmp/...）。\n"
            "3. 回复文本会先于图片发送，不要假设用户能看到你的 Blender 窗口，也不要使用👆等与发送顺序相反的指代。\n"
        )

    @property
    def max_tool_rounds(self) -> int:
        return int(safe_conf_get("blender_mcp_max_tool_rounds") or 8)

    @property
    def lock_timeout(self) -> Optional[float]:
        # Blender 本地 stdio 服务通常为单进程独占
        return float(safe_conf_get("blender_mcp_lock_timeout") or 60.0)
