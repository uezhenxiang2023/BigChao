# encoding:utf-8
from abc import ABC, abstractmethod
import ast
import base64
import contextlib
import json
import os
import re
import shutil
import time
import uuid
from typing import Any, Dict, Iterable, List, Optional, Tuple

from common.log import logger
from common.tmp_dir import get_response_dir
from config import conf


SUPPORTED_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}
OUTPUT_PATH_KEYS = {
    "output",
    "output_path",
    "filepath",
    "file_path",
    "path",
    "filename",
    "file_name",
    "render_path",
    "image_path",
    "saved_path",
    "out_path",
    "screenshot_path",
}
_IMAGE_PATH_PATTERN = re.compile(
    r"(?:(?<![A-Za-z])[A-Za-z]:(?:\\{1,4}|/)|(?<![A-Za-z0-9/_.-])/(?!/))[^\r\n\"'<>|`]*?\.(?:png|jpe?g|webp)(?=$|[\s\\\"'<>|`),.;:])",
    flags=re.IGNORECASE,
)
_MIME_EXTENSION_MAP = {
    "image/png": ".png",
    "image/jpeg": ".jpg",
    "image/jpg": ".jpg",
    "image/webp": ".webp",
}
_WRAPPER_STRING_KEYS = {"returnvalue", "return_value", "result", "value"}


def _try_parse_structured_text(text: str) -> Any:
    if not isinstance(text, str):
        return None
    stripped = text.strip()
    if not stripped or not stripped.startswith(("{", "[", '"', "'")):
        return None
    try:
        return json.loads(stripped)
    except (json.JSONDecodeError, TypeError, ValueError):
        try:
            return ast.literal_eval(stripped)
        except (SyntaxError, ValueError):
            return None


def normalize_local_image_path(raw_path: str) -> str:
    """标准化本地图片路径，兼容 Windows 正反斜杠、JSON 转义及 file:// URI，并排除 http(s) URL。"""
    if not isinstance(raw_path, str):
        return ""
    path = raw_path.strip().strip("`\"'")
    path = path.rstrip(".,;:)")
    if not path:
        return ""
    if path.lower().startswith("file:///"):
        rest = path[8:]
        path = rest if re.match(r"^[A-Za-z]:[\\/]", rest) else "/" + rest
    elif path.lower().startswith("file://"):
        path = path[7:]
    if re.match(r"^https?://", path, flags=re.IGNORECASE):
        return ""
    if path.startswith("\\\\") and not re.match(r"^\\\\[A-Za-z]:", path):
        cleaned = "\\\\" + re.sub(r"\\{2,}", r"\\", path[2:])
    else:
        cleaned = re.sub(r"\\{2,}", r"\\", path)
    return os.path.normpath(cleaned)


def extract_image_paths_from_obj(obj: Any, _depth: int = 0) -> Iterable[str]:
    """递归提取字典/列表中常见输出路径字段里的本地路径，并自动解包嵌套 JSON/字典字符串。"""
    if _depth > 4:
        return
    if isinstance(obj, dict):
        for key, value in obj.items():
            key_lower = str(key).lower()
            if isinstance(value, (dict, list)):
                yield from extract_image_paths_from_obj(value, _depth=_depth + 1)
                continue
            if not isinstance(value, str):
                continue
            nested = _try_parse_structured_text(value)
            if isinstance(nested, (dict, list)):
                yield from extract_image_paths_from_obj(nested, _depth=_depth + 1)
                continue
            unwrapped = nested if isinstance(nested, str) else value
            if key_lower in OUTPUT_PATH_KEYS:
                normalized = normalize_local_image_path(unwrapped)
                if normalized:
                    yield normalized
            elif key_lower in _WRAPPER_STRING_KEYS:
                for match in _IMAGE_PATH_PATTERN.findall(unwrapped):
                    normalized = normalize_local_image_path(match)
                    if normalized:
                        yield normalized
    elif isinstance(obj, list):
        for item in obj:
            if isinstance(item, (dict, list)):
                yield from extract_image_paths_from_obj(item, _depth=_depth + 1)
            elif isinstance(item, str):
                nested = _try_parse_structured_text(item)
                if isinstance(nested, (dict, list)):
                    yield from extract_image_paths_from_obj(nested, _depth=_depth + 1)


def extract_image_paths_from_text(text: str) -> List[str]:
    """从 JSON（含多层转义嵌套）、Python 字面量字典或普通文本中提取本地图片路径。"""
    if not isinstance(text, str) or not text.strip():
        return []
    paths: List[str] = []
    parsed = _try_parse_structured_text(text)
    if isinstance(parsed, (dict, list)):
        paths.extend(extract_image_paths_from_obj(parsed))
    elif isinstance(parsed, str) and parsed != text:
        paths.extend(extract_image_paths_from_text(parsed))
    if not paths:
        for match in _IMAGE_PATH_PATTERN.findall(text):
            normalized = normalize_local_image_path(match)
            if normalized:
                paths.append(normalized)
    return paths


def extract_image_paths_from_result(
    raw_result: Any,
    extra_paths: Optional[Iterable[str]] = None,
) -> List[str]:
    """从 MCP 返回结果（structured_content + content text blocks）提取去重后的候选本地路径。"""
    paths: List[str] = []
    for candidate in extra_paths or []:
        if isinstance(candidate, str):
            normalized = normalize_local_image_path(candidate)
            if normalized:
                paths.append(normalized)

    for key in ("structured_content", "structuredContent"):
        structured = getattr(raw_result, key, None)
        if isinstance(structured, (dict, list)):
            paths.extend(extract_image_paths_from_obj(structured))

    for block in getattr(raw_result, "content", []) or []:
        text = block.get("text", "") if isinstance(block, dict) else getattr(block, "text", "")
        if isinstance(text, str):
            paths.extend(extract_image_paths_from_text(text))

    return list(dict.fromkeys(paths))


def _resolve_existing_local_path(path: str, min_mtime: Optional[float] = None) -> str:
    """在 Windows 下对无盘符根路径（如 \\tmp\\a.png）跨盘符回退查找真实文件，并优先匹配满足 min_mtime 的副本。"""
    if not path:
        return ""
    if os.name == "nt" and path.startswith("\\") and not path.startswith("\\\\"):
        candidates: List[str] = []
        seen_drives = set()
        cwd_drive = os.path.splitdrive(os.getcwd())[0].rstrip("\\/")
        system_drive = os.environ.get("SystemDrive", "C:").rstrip("\\/")
        drive_list: List[str] = [cwd_drive, system_drive]
        if hasattr(os, "listdrives"):
            drive_list.extend(d.rstrip("\\/") for d in os.listdrives())
        for drive in drive_list:
            if not drive or drive.upper() in seen_drives:
                continue
            seen_drives.add(drive.upper())
            candidates.append(f"{drive}{path}")

        fallback_first = ""
        for candidate in candidates:
            if not os.path.isfile(candidate):
                continue
            if min_mtime is None:
                return candidate
            try:
                if os.path.getmtime(candidate) >= min_mtime:
                    return candidate
            except OSError:
                continue
            if not fallback_first:
                fallback_first = candidate
        if fallback_first:
            return fallback_first
    return path


def preserve_local_image(
    source_path: str,
    prefix: str,
    state: Dict[str, Any],
    state_key: str,
    context: Optional[Dict[str, Any]] = None,
    min_mtime: Optional[float] = None,
) -> Tuple[Optional[str], Optional[str]]:
    """校验并复制本地图片到当前用户 response 目录，返回 (target_path, skip_reason)。"""
    normalized_source = normalize_local_image_path(source_path)
    resolved_source = _resolve_existing_local_path(normalized_source, min_mtime=min_mtime)
    if not resolved_source or not os.path.isfile(resolved_source):
        return None, "file_not_found"

    source_key = os.path.normcase(os.path.abspath(resolved_source))
    captured_sources = state.setdefault("_captured_image_sources", set())
    if source_key in captured_sources:
        return None, "duplicate_source"

    extension = os.path.splitext(resolved_source)[1].lower()
    if extension not in SUPPORTED_IMAGE_EXTENSIONS:
        return None, f"unsupported_extension:{extension}"

    if min_mtime is not None:
        try:
            mtime = os.path.getmtime(resolved_source)
        except OSError:
            return None, "stat_failed"
        if mtime < min_mtime:
            return None, "mtime_older_than_call"

    user_id = (context or {}).get("session_id") or "unknown"
    response_dir = get_response_dir(conf().get("channel_type", "feishu"), user_id)
    target_path = os.path.join(response_dir, f"{prefix}_{uuid.uuid4().hex}{extension}")
    shutil.copy2(resolved_source, target_path)

    captured_sources.add(source_key)
    image_paths = state.setdefault(state_key, [])
    if target_path not in image_paths:
        image_paths.append(target_path)
    return target_path, None


def preserve_image_block(
    block: Any,
    prefix: str,
    state: Dict[str, Any],
    state_key: str,
    context: Optional[Dict[str, Any]] = None,
) -> Optional[str]:
    """将 MCP image content block（base64）保存为本地临时图片并返回路径。"""
    if hasattr(block, "model_dump"):
        block_dict = block.model_dump(exclude_none=True)
    elif isinstance(block, dict):
        block_dict = block
    else:
        return None

    if block_dict.get("type") != "image":
        return None
    raw_data = block_dict.get("data")
    if not isinstance(raw_data, str) or not raw_data.strip():
        return None

    mime_type = str(block_dict.get("mimeType") or block_dict.get("mime_type") or "image/png").lower()
    extension = _MIME_EXTENSION_MAP.get(mime_type, ".png")
    try:
        image_bytes = base64.b64decode(raw_data)
    except Exception:
        return None
    if not image_bytes:
        return None

    user_id = (context or {}).get("session_id") or "unknown"
    response_dir = get_response_dir(conf().get("channel_type", "feishu"), user_id)
    target_path = os.path.join(response_dir, f"{prefix}_{uuid.uuid4().hex}{extension}")
    with open(target_path, "wb") as f:
        f.write(image_bytes)

    image_paths = state.setdefault(state_key, [])
    if target_path not in image_paths:
        image_paths.append(target_path)
    return target_path


def safe_conf_get(key: str, default: Any = None) -> Any:
    try:
        val = conf().get(key, default)
        return default if val is None else val
    except Exception:
        return default


def serialize_mcp_result(result: Any, max_chars: Optional[int] = None) -> str:
    """
    通用 MCP 工具返回结果序列化方法：
    1. 支持 pydantic model_dump、dict 以及原始对象；
    2. 对大型图片块替换为占位符，避免撑爆模型上下文；
    3. 保留 structured_content / structuredContent；
    4. 支持按最大字符数截断保护。
    """
    content_items = []
    blocks = getattr(result, "content", None)
    if blocks is not None:
        for block in blocks or []:
            if hasattr(block, "model_dump"):
                block_dict = block.model_dump(exclude_none=True)
            elif isinstance(block, dict):
                block_dict = block
            else:
                block_dict = {"type": "text", "text": str(block)}

            if isinstance(block_dict, dict) and block_dict.get("type") == "image":
                content_items.append({"type": "image", "note": "图片内容已省略"})
            else:
                content_items.append(block_dict)
    elif isinstance(result, (dict, list)):
        content_items.append(result)
    elif result is not None:
        content_items.append({"type": "text", "text": str(result)})

    payload = {"content": content_items}
    structured = getattr(result, "structured_content", getattr(result, "structuredContent", None))
    if structured is not None:
        payload["structured_content"] = structured

    text = json.dumps(payload, ensure_ascii=False, default=str)

    limit = max_chars or int(safe_conf_get("mcp_max_result_chars") or safe_conf_get("unreal_mcp_max_result_chars") or 40000)
    if len(text) > limit:
        text = text[:limit] + f"...[结果过长已截断，原长 {len(text)} 字符；请缩小查询范围]"
    return text


class MCPProvider(ABC):
    """
    MCP Provider 抽象基类。
    每个 Provider 封装具体 MCP 服务（如 Blender、Kling、Unreal）的生命周期、权限检查与结果解析。
    """

    name: str

    @abstractmethod
    def enabled(self) -> bool:
        """检查配置中该 MCP 是否已开启"""
        pass

    @abstractmethod
    async def ready(self, session_id: Optional[str] = None) -> bool:
        """
        轻量就绪/权限探测。
        若返回 False，当前轮次将跳过该 Provider，不影响其他 Provider。
        """
        pass

    @abstractmethod
    @contextlib.asynccontextmanager
    async def connect(self):
        """
        异步上下文管理器，建立连接并 yield connection 对象。
        connection 需至少实现:
            - tool_definitions() -> list[dict]
            - call_tool(name: str, arguments: dict) -> Any
        """
        pass

    @abstractmethod
    def instructions(self) -> str:
        """返回追加到 system prompt 或 instructions 的规范提示词"""
        pass

    def check(self, tool_name: str, arguments: Dict[str, Any], context: Optional[Dict[str, Any]] = None) -> Optional[str]:
        """
        工具调用前的权限或参数校验。
        若通过返回 None；若拒绝，返回拒绝原因字符串（将作为 tool_result 返回给模型）。
        """
        return None

    async def on_call_tool(
        self,
        connection: Any,
        tool_name: str,
        arguments: Dict[str, Any],
        context: Optional[Dict[str, Any]] = None,
    ) -> Any:
        """
        执行工具调用，可覆盖添加等待或特定处理。
        """
        return await connection.call_tool(tool_name, arguments)

    async def on_result(
        self,
        tool_name: str,
        arguments: Dict[str, Any],
        raw_result: Any,
        state: Dict[str, Any],
        context: Optional[Dict[str, Any]] = None,
    ) -> Tuple[str, bool]:
        """
        工具调用完成后的后处理。
        返回 (serialized_result_str, is_error)，并可向 state 中写入捕获的数据（如 captured_video）。
        """
        is_error = bool(getattr(raw_result, "is_error", getattr(raw_result, "isError", False)))
        serialized = serialize_mcp_result(raw_result)
        return serialized, is_error

    async def finalize(
        self,
        connection: Any,
        state: Dict[str, Any],
        context: Optional[Dict[str, Any]] = None,
    ) -> Optional[Dict[str, Any]]:
        """
        当对话轮次结束（模型未发起进一步 tool_use）时的兜底收尾（如异步任务轮询）。
        若生成了媒体，返回包含 media 信息的字典；否则返回 None。
        """
        return None

    @property
    def max_tool_rounds(self) -> int:
        """建议的单条消息内最多工具调用轮数"""
        return 20

    @property
    def lock_timeout(self) -> Optional[float]:
        """独占锁等待超时秒数，None 表示不需要独占锁"""
        return None

    def is_cacheable_tool(self, tool_name: str, arguments: Dict[str, Any]) -> bool:
        """
        判断工具是否为幂等只读查询工具，默认缓存 get_、list_、describe_ 等无害查询。
        """
        lower = tool_name.lower()
        if any(lower.startswith(prefix) or f"_{prefix}" in lower for prefix in ("get_", "list_", "describe_", "read_", "inspect_")):
            return True
        return False
