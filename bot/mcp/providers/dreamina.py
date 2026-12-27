# encoding:utf-8
"""Doubao tools backed by the supported Dreamina Canvas CLI."""

import contextlib
import copy
import hashlib
import json
import os
import threading
import time
import uuid
from typing import Any, Dict, List, Optional, Tuple

from bot.dreamina.dreamina_cli_client import DreaminaCliClient, DreaminaCliResult, find_value
from bot.mcp.provider import MCPProvider, safe_conf_get, serialize_mcp_result
from common.log import logger
from common.model_status import model_state
from common.tmp_dir import get_response_dir


class DreaminaSessionStore:
    """Persist only canvas and operation identities; never CLI credentials."""

    _lock = threading.RLock()

    def __init__(self):
        self.path = os.path.join("tmp", "dreamina_cli_sessions.json")

    @staticmethod
    def _key(session_id: str) -> str:
        return hashlib.sha256(str(session_id).encode("utf-8")).hexdigest()

    def _read(self) -> Dict[str, Any]:
        try:
            with open(self.path, "r", encoding="utf-8") as state_file:
                data = json.load(state_file)
            return data if isinstance(data, dict) else {}
        except (OSError, ValueError):
            return {}

    def _write(self, data: Dict[str, Any]) -> None:
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        temp_path = f"{self.path}.{os.getpid()}.tmp"
        with open(temp_path, "w", encoding="utf-8") as state_file:
            json.dump(data, state_file, ensure_ascii=False)
        os.replace(temp_path, self.path)

    def get(self, session_id: str) -> Dict[str, Any]:
        with self._lock:
            return dict(self._read().get(self._key(session_id), {}))

    def update(self, session_id: str, **changes: Any) -> Dict[str, Any]:
        with self._lock:
            data = self._read()
            key = self._key(session_id)
            item = dict(data.get(key, {}))
            item.update(changes)
            data[key] = item
            self._write(data)
            return item


_session_store = DreaminaSessionStore()


def _object_schema(properties: Dict[str, Any], required: Optional[List[str]] = None) -> Dict[str, Any]:
    return {
        "type": "object",
        "properties": properties,
        "required": required or [],
        "additionalProperties": False,
    }


def _string(description: str, enum: Optional[List[str]] = None) -> Dict[str, Any]:
    schema: Dict[str, Any] = {"type": "string", "description": description}
    if enum:
        schema["enum"] = enum
    return schema


class DreaminaConnection:
    def __init__(self, client: DreaminaCliClient):
        self.client = client

    def tool_definitions(self) -> List[Dict[str, Any]]:
        return [
            {
                "name": "dreamina_list_canvases",
                "description": "列出当前即梦空间中可访问的画布，可用 next_cursor 翻页。",
                "input_schema": _object_schema(
                    {
                        "limit": {"type": "integer", "minimum": 1, "maximum": 100},
                        "cursor": _string("上一页返回的 nextCursor；首页不传"),
                    }
                ),
            },
            {
                "name": "dreamina_get_current_canvas",
                "description": "查询即梦 CLI 当前空间与当前画布；如果本飞书会话已绑定画布，同时返回本会话实际使用的画布。",
                "input_schema": _object_schema({}),
            },
            {
                "name": "dreamina_use_canvas",
                "description": "选择一个当前空间可访问的目标画布，并将它绑定到本飞书会话。用户要求切换或指定画布时调用。",
                "input_schema": _object_schema({"project_id": _string("目标画布 projectId")}, ["project_id"]),
            },
            {
                "name": "dreamina_list_models",
                "description": "查询即梦画布当前账号可用的图片或视频模型及规格。生成前先调用此工具并使用返回的 canonical model 标识。",
                "input_schema": _object_schema(
                    {"type": _string("模型类别", ["image", "video"])}, ["type"]
                ),
            },
            {
                "name": "dreamina_list_nodes",
                "description": "查找目标画布中的节点，可按关键词、类型或状态筛选；结果仅含定位摘要。",
                "input_schema": _object_schema(
                    {
                        "project_id": _string("目标画布 projectId；省略时使用本会话画布"),
                        "query": _string("匹配标题、描述、正文或生成提示词"),
                        "types": {"type": "array", "items": _string("节点类型", ["image", "video", "audio", "model3d", "element", "timeline", "text", "table"])},
                        "statuses": {"type": "array", "items": _string("节点状态", ["empty", "running", "success", "partial_success", "failed", "canceled", "unknown"])},
                        "limit": {"type": "integer", "minimum": 1, "maximum": 50},
                        "offset": {"type": "integer", "minimum": 0, "maximum": 1000},
                    }
                ),
            },
            {
                "name": "dreamina_show_nodes",
                "description": "读取一个或多个现有节点的详细视图；最多 20 个 node_id。先用 dreamina_list_nodes 找到准确 ID。",
                "input_schema": _object_schema(
                    {
                        "project_id": _string("目标画布 projectId；省略时使用本会话画布"),
                        "node_ids": {"type": "array", "items": _string("nodeId"), "minItems": 1, "maxItems": 20},
                    }, ["node_ids"]
                ),
            },
            {
                "name": "dreamina_download_resource",
                "description": "下载已有画布图片或视频资源，并作为飞书附件发送。先用 dreamina_show_nodes 获取目标节点中的 resourceId；本工具下载已有资源，不会重新生成。",
                "input_schema": _object_schema(
                    {
                        "resource_id": _string("node 详情中对应图片或视频的 resourceId"),
                        "project_id": _string("资源来源画布 projectId；跨画布资源应使用其 sourceProjectId"),
                    }, ["resource_id"]
                ),
            },
            {
                "name": "dreamina_edit_node_metadata",
                "description": "编辑现有节点标题或画布位置；x 与 y 必须同时提供。文本节点还可编辑 Markdown 正文。图片/视频等生成参数请先读取节点并使用对应生成流程；本工具不会触发生成。",
                "input_schema": _object_schema(
                    {
                        "project_id": _string("目标画布 projectId；省略时使用本会话画布"),
                        "node_id": _string("现有节点 nodeId"),
                        "node_type": _string("节点类型", ["image", "video", "audio", "model3d", "element", "timeline", "text"]),
                        "title": _string("新标题"),
                        "x": {"type": "number", "description": "节点左上角 X；须与 y 同时提供"},
                        "y": {"type": "number", "description": "节点左上角 Y；须与 x 同时提供"},
                        "text": _string("仅 text 节点可用的 Markdown 正文"),
                    }, ["node_id", "node_type"]
                ),
            },
            {
                "name": "dreamina_edit_generation_node",
                "description": "修改现有图片或视频节点的生成设置。默认只保存草稿；只有用户明确要求生成时才设置 run=true，这会在原节点上报价并提交生成，随后等待并交付产物。修改前必须先读取节点；提供完整参数和引用，并显式提供 mode。",
                "input_schema": _object_schema(
                    {
                        "project_id": _string("目标画布 projectId；省略时使用本会话画布"),
                        "node_id": _string("现有图片或视频节点 nodeId"),
                        "media_type": _string("节点媒体类型", ["image", "video"]),
                        "mode": _string("图片模式 t2i/i2i；视频模式 t2v/first_last_frame/m2v", ["t2i", "i2i", "t2v", "first_last_frame", "m2v"]),
                        "prompt": _string("完整生成提示词"),
                        "model": _string("canonical 模型标识"),
                        "ratio": _string("宽高比；与 width/height 互斥"),
                        "resolution": _string("模型支持的分辨率；与 width/height 互斥"),
                        "width": {"type": "integer", "minimum": 1},
                        "height": {"type": "integer", "minimum": 1},
                        "duration": {"type": "number", "exclusiveMinimum": 0, "description": "视频时长（秒）"},
                        "count": {"type": "integer", "minimum": 1},
                        "references": {"type": "array", "items": _string("完整类型化引用，如 node:node_xxx 或 res:resourceId")},
                        "run": {"type": "boolean", "description": "用户明确要求立即生成时设为 true；否则仅保存草稿"},
                        "credit_ceiling": {"type": "integer", "minimum": 0, "description": "用户明确给出的本次积分上限；CLI 报价超过上限时会停止"},
                    }, ["node_id", "media_type", "mode"]
                ),
            },
            {
                "name": "dreamina_create_table",
                "description": "在当前/指定画布创建空白、分镜、素材或商品数据表节点，不生成图片或视频。",
                "input_schema": _object_schema(
                    {
                        "project_id": _string("目标画布 projectId；省略时使用本会话画布"),
                        "template": _string("数据表模板", ["blank", "storyboard", "asset", "product"]),
                        "title": _string("表格标题"),
                    }, ["template"]
                ),
            },
            {
                "name": "dreamina_edit_table",
                "description": "按 CLI table ops 编辑现有数据表。先用 dreamina_show_nodes 读取表格，ops 必须是 CLI 支持的操作对象数组；执行后可再次读取核对。",
                "input_schema": _object_schema(
                    {
                        "project_id": _string("目标画布 projectId；省略时使用本会话画布"),
                        "node_id": _string("数据表 nodeId"),
                        "ops": {"type": "array", "items": {"type": "object"}, "minItems": 1},
                        "intent": _string("edit 拒绝超限；paste 按表格上限截断", ["edit", "paste"]),
                    }, ["node_id", "ops"]
                ),
            },
            {
                "name": "dreamina_delete_nodes",
                "description": "先读取并预览要删除的节点，再等待用户明确批准；approved=false 仅返回预览，不删除。用户批准同一批 node_id 后再以 approved=true 调用，CLI 会签发短期确认凭证并执行删除。每次最多 20 个节点，不支持群组。",
                "input_schema": _object_schema(
                    {
                        "project_id": _string("目标画布 projectId；省略时使用本会话画布"),
                        "node_ids": {"type": "array", "items": _string("nodeId"), "minItems": 1, "maxItems": 20},
                        "approved": {"type": "boolean", "description": "用户明确批准本工具此前展示的同一批节点后才设为 true"},
                    }, ["node_ids"]
                ),
            },
            {
                "name": "dreamina_create_canvas",
                "description": "用户明确要求新建画布时创建并绑定一块即梦画布。普通生成会自动复用该用户已绑定的画布。",
                "input_schema": _object_schema(
                    {"name": _string("新画布名称")}, ["name"]
                ),
            },
            {
                "name": "dreamina_generate_image",
                "description": "在即梦画布生成图片。仅用户明确需要出图时调用；先查询图片模型目录。可用 reference_indexes 引用本条消息素材，或用 reference_node_ids 引用当前画布已有图片节点；先通过 dreamina_list_nodes / dreamina_show_nodes 确认准确 nodeId。工具会提交并等待完成，成功后返回已下载图片。",
                "input_schema": _object_schema(
                    {
                        "prompt": _string("完整图片生成或编辑提示词"),
                        "model": _string("model ls 返回的图片模型 canonical 标识"),
                        "mode": _string("文生图或图生图", ["t2i", "i2i"]),
                        "ratio": _string("宽高比，例如 1:1、3:4、16:9"),
                        "resolution": _string("模型支持的分辨率，例如 2K"),
                        "count": {"type": "integer", "minimum": 1, "description": "输出数量，依照模型规格"},
                        "reference_indexes": {"type": "array", "items": {"type": "integer", "minimum": 0}, "description": "本条消息附带参考图片的从 0 开始序号"},
                        "reference_node_ids": {"type": "array", "items": _string("当前画布中已确认的图片 nodeId，不带 node: 前缀；按首帧/尾帧顺序排列"), "description": "直接引用当前画布已有图片节点；与 reference_indexes 同时使用时，消息素材排在节点引用之前"},
                        "title": _string("画布节点标题"),
                    }, ["prompt", "model", "mode"]
                ),
            },
            {
                "name": "dreamina_generate_video",
                "description": "在即梦画布生成视频。仅用户明确需要视频时调用；先查询视频模型目录，并严格按该模型返回的模式、分辨率和时长规格选择参数。根据素材和用户意图选择 t2v、first_last_frame 或 m2v。可用 reference_indexes 引用本条消息素材，或用 reference_node_ids 直接引用当前画布已有节点；先通过 dreamina_list_nodes / dreamina_show_nodes 确认准确 nodeId。first_last_frame 可传一张首帧或按顺序传入首帧和尾帧。工具会提交并等待完成，成功后返回已下载视频。",
                "input_schema": _object_schema(
                    {
                        "prompt": _string("完整视频生成提示词"),
                        "model": _string("model ls 返回的视频模型 canonical 标识"),
                        "mode": _string("视频生成模式", ["t2v", "first_last_frame", "m2v"]),
                        "ratio": _string("宽高比，例如 16:9"),
                        "resolution": _string("模型支持的分辨率，例如 720p"),
                        "duration": {"type": "number", "exclusiveMinimum": 0, "description": "视频时长，秒"},
                        "count": {"type": "integer", "minimum": 1, "description": "输出数量，依照模型规格"},
                        "reference_indexes": {"type": "array", "items": {"type": "integer", "minimum": 0}, "description": "本条消息附带图片或视频素材的从 0 开始序号；首尾帧依次传入"},
                        "reference_node_ids": {"type": "array", "items": _string("当前画布中已确认的图片/视频 nodeId，不带 node: 前缀；按首帧/尾帧顺序排列"), "description": "直接引用当前画布已有图片或视频节点；与 reference_indexes 同时使用时，消息素材排在节点引用之前"},
                        "title": _string("画布节点标题"),
                    }, ["prompt", "model", "mode"]
                ),
            },
            {
                "name": "dreamina_wait",
                "description": "继续等待或恢复一个已提交的即梦任务。只查询同一个 operation_ref，不会再次提交生成。",
                "input_schema": _object_schema(
                    {
                        "operation_ref": _string("原提交返回的 submitId / operationRef"),
                        "project_id": _string("目标画布 projectId"),
                        "media_type": _string("原任务的媒体类型", ["image", "video"]),
                        "duration": {"type": "number", "exclusiveMinimum": 0, "description": "视频时长，秒；视频任务需提供"},
                    }, ["operation_ref", "project_id", "media_type"]
                ),
            },
            {
                "name": "dreamina_resume_generation",
                "description": "用户明确批准此前 CLI 返回的积分上限后，复用原 project_id、node_id 和 submit_id 继续运行。只在用户已明确批准相同或更高的 credit_ceiling 后调用；本工具内部短期处理确认凭证，不返回或记录凭证。",
                "input_schema": _object_schema(
                    {
                        "project_id": _string("原目标画布 ID"),
                        "node_id": _string("原错误回执 partialData 中的 nodeId"),
                        "submit_id": _string("原错误回执 partialData 中的 submitId"),
                        "credit_ceiling": {"type": "integer", "minimum": 0, "description": "用户明确批准的本次积分上限"},
                        "media_type": _string("原任务的媒体类型", ["image", "video"]),
                        "duration": {"type": "number", "exclusiveMinimum": 0, "description": "视频时长，秒；视频任务需提供"},
                    }, ["project_id", "node_id", "submit_id", "credit_ceiling", "media_type"]
                ),
            },
        ]

    async def call_tool(self, tool_name: str, arguments: Dict[str, Any], context: Dict[str, Any]) -> DreaminaCliResult:
        session_id = str(context.get("session_id") or "unknown")
        try:
            if tool_name == "dreamina_list_canvases":
                command = ["canvas", "ls"]
                if arguments.get("limit") is not None:
                    command.extend(["--limit", str(arguments["limit"])])
                if arguments.get("cursor"):
                    command.extend(["--cursor", str(arguments["cursor"])])
                return await self.client.run(command)
            if tool_name == "dreamina_get_current_canvas":
                result = await self.client.run(["space", "current"])
                saved = _session_store.get(session_id)
                if saved.get("project_id"):
                    result.payload.setdefault("dreamina", {})["sessionCanvas"] = {
                        "projectId": str(saved["project_id"]),
                        "projectUrl": saved.get("project_url") or f"https://jimeng.jianying.com/ai-tool/ai-canvas/{saved['project_id']}",
                    }
                return result
            if tool_name == "dreamina_use_canvas":
                project_id = str(arguments["project_id"])
                result = await self.client.run(["canvas", "use", project_id])
                if not result.is_error:
                    project_url = f"https://jimeng.jianying.com/ai-tool/ai-canvas/{project_id}"
                    _session_store.update(session_id, project_id=project_id, project_url=project_url, pending_delete=None)
                    result.payload.setdefault("dreamina", {})["sessionCanvas"] = {"projectId": project_id, "projectUrl": project_url}
                return result
            if tool_name == "dreamina_list_nodes":
                return await self._list_nodes(session_id, arguments)
            if tool_name == "dreamina_show_nodes":
                return await self._show_nodes(session_id, arguments)
            if tool_name == "dreamina_download_resource":
                return await self._download_resource(session_id, arguments)
            if tool_name == "dreamina_edit_node_metadata":
                return await self._edit_node_metadata(session_id, arguments)
            if tool_name == "dreamina_edit_generation_node":
                return await self._edit_generation_node(session_id, arguments)
            if tool_name == "dreamina_create_table":
                return await self._create_table(session_id, arguments)
            if tool_name == "dreamina_edit_table":
                return await self._edit_table(session_id, arguments)
            if tool_name == "dreamina_delete_nodes":
                return await self._delete_nodes(session_id, arguments)
            if tool_name == "dreamina_list_models":
                return await self.client.run(["model", "ls", "--type", arguments["type"], "--refresh"])
            if tool_name == "dreamina_create_canvas":
                return await self._create_canvas(session_id, arguments.get("name"))
            if tool_name in {"dreamina_generate_image", "dreamina_generate_video"}:
                media_type = "image" if tool_name == "dreamina_generate_image" else "video"
                return await self._generate(session_id, media_type, arguments, context)
            if tool_name == "dreamina_wait":
                saved = _session_store.get(session_id)
                pending = saved.get("pending") or {}
                allowed_projects = {str(saved.get("project_id") or ""), str(pending.get("project_id") or "")}
                if str(arguments["project_id"]) not in allowed_projects:
                    return DreaminaCliResult({"ok": False, "error": {"code": 13, "message": "该画布不属于当前会话保存的即梦任务，已停止查询。"}}, 13)
                return await self._wait(
                    session_id,
                    arguments["operation_ref"],
                    arguments["project_id"],
                    arguments["media_type"],
                    arguments.get("duration"),
                )
            if tool_name == "dreamina_resume_generation":
                return await self._resume(session_id, arguments)
            return DreaminaCliResult({"ok": False, "error": {"code": 2, "message": f"Unknown Dreamina tool: {tool_name}"}}, 2)
        except Exception as error:
            # Never raise from a write tool: MCPHub retries raised exceptions, which could duplicate a submission.
            logger.exception("[DreaminaCLI] tool execution failed: %s", tool_name)
            return DreaminaCliResult(
                {"ok": False, "error": {"message": str(error), "submissionState": "unknown", "doNotRetryAutomatically": True}},
                1,
            )

    @staticmethod
    def _project_args(session_id: str, arguments: Dict[str, Any]) -> List[str]:
        project_id = arguments.get("project_id") or _session_store.get(session_id).get("project_id")
        return ["--project-id", str(project_id)] if project_id else []

    async def _list_nodes(self, session_id: str, arguments: Dict[str, Any]) -> DreaminaCliResult:
        command = ["node", "ls", *self._project_args(session_id, arguments)]
        if arguments.get("query"):
            command.extend(["--query", str(arguments["query"])])
        for node_type in arguments.get("types") or []:
            command.extend(["--type", str(node_type)])
        for status in arguments.get("statuses") or []:
            command.extend(["--status", str(status)])
        for key in ("limit", "offset"):
            if arguments.get(key) is not None:
                command.extend([f"--{key}", str(arguments[key])])
        return await self.client.run(command)

    async def _show_nodes(self, session_id: str, arguments: Dict[str, Any]) -> DreaminaCliResult:
        command = ["node", "show", *self._project_args(session_id, arguments)]
        for node_id in arguments["node_ids"]:
            command.extend(["--node-id", str(node_id)])
        return await self.client.run(command)

    async def _download_resource(self, session_id: str, arguments: Dict[str, Any]) -> DreaminaCliResult:
        resource_id = str(arguments["resource_id"])
        project_args = self._project_args(session_id, arguments)
        details = await self.client.run(["resource", "get", resource_id, *project_args])
        if details.is_error:
            return details
        data = details.payload.get("data") if isinstance(details.payload, dict) else None
        if not isinstance(data, dict):
            return DreaminaCliResult({"ok": False, "error": {"message": "resource get 未返回资源详情，暂不下载。"}}, 1)

        media_type = str(data.get("type") or "").lower()
        status = str(data.get("status") or "").lower()
        if media_type not in {"image", "video"}:
            return DreaminaCliResult({
                "ok": False,
                "error": {"code": 2, "message": f"当前只支持下载图片或视频资源；资源类型为 {media_type or '未知'}。"},
            }, 2)
        if status and status not in {"success", "succeeded", "completed"}:
            return DreaminaCliResult({
                "ok": False,
                "error": {"code": 2, "message": f"资源当前状态为 {status}，只有成功产物可下载。", "resourceId": resource_id},
            }, 2)

        format_value = data.get("format")
        if not format_value and isinstance(data.get(media_type), dict):
            format_value = data[media_type].get("format")
        extension = str(format_value or ("png" if media_type == "image" else "mp4")).lower().split("/")[-1]
        allowed_extensions = {"image": {"png", "jpg", "jpeg", "webp"}, "video": {"mp4", "mov", "webm"}}
        if extension not in allowed_extensions[media_type]:
            extension = "png" if media_type == "image" else "mp4"

        project_id = str(
            arguments.get("project_id")
            or _session_store.get(session_id).get("project_id")
            or data.get("sourceProjectId")
            or ""
        )
        output_path = os.path.join(get_response_dir("dreamina", session_id), f"{uuid.uuid4()}.{extension}")
        download_args = ["resource", "download", resource_id]
        if project_id:
            download_args.extend(["--project-id", project_id])
        download_args.extend(["--output", output_path])
        result = await self.client.run(download_args)
        if result.is_error:
            result.payload.setdefault("dreamina", {})["resourceId"] = resource_id
            return result

        actual_path = find_value(result.payload.get("data", {}), {"path"}) or output_path
        actual_path = os.path.abspath(str(actual_path))
        if not os.path.isfile(actual_path) or os.path.getsize(actual_path) <= 0:
            return DreaminaCliResult({
                "ok": False,
                "error": {
                    "message": "CLI 报告下载成功，但本地文件不存在或为空；可用原 resourceId 重试下载，不要重新生成。",
                    "resourceId": resource_id,
                },
            }, 1)

        project_url = f"https://jimeng.jianying.com/ai-tool/ai-canvas/{project_id}" if project_id else None
        duration = None
        if media_type == "video" and isinstance(data.get("video"), dict):
            duration = data["video"].get("durationSeconds")
        result.payload.setdefault("dreamina", {})["completion"] = {
            "projectId": project_id or None,
            "projectUrl": project_url,
            "operationRef": None,
            "mediaType": media_type,
            "duration": duration,
            "files": [{"path": actual_path, "resourceId": resource_id, "format": extension}],
        }
        result.payload["dreamina"]["downloadedExistingResource"] = True
        return result

    async def _edit_node_metadata(self, session_id: str, arguments: Dict[str, Any]) -> DreaminaCliResult:
        has_x, has_y = arguments.get("x") is not None, arguments.get("y") is not None
        if has_x != has_y:
            return DreaminaCliResult({"ok": False, "error": {"code": 2, "message": "移动节点时 x 和 y 必须同时提供。"}}, 2)
        if arguments.get("text") is not None and arguments["node_type"] != "text":
            return DreaminaCliResult({"ok": False, "error": {"code": 2, "message": "text 正文只能用于 text 节点。"}}, 2)
        if not any(arguments.get(key) is not None for key in ("title", "x", "text")):
            return DreaminaCliResult({"ok": False, "error": {"code": 2, "message": "至少提供 title、成对的 x/y，或 text。"}}, 2)
        command = [
            "node", "edit", str(arguments["node_type"]),
            *self._project_args(session_id, arguments),
            "--node-id", str(arguments["node_id"]),
        ]
        for key in ("title", "x", "y", "text"):
            if arguments.get(key) is not None:
                command.extend([f"--{key}", str(arguments[key])])
        return await self.client.run(command)

    async def _edit_generation_node(self, session_id: str, arguments: Dict[str, Any]) -> DreaminaCliResult:
        media_type = str(arguments["media_type"])
        mode = arguments.get("mode")
        valid_modes = {"image": {"t2i", "i2i"}, "video": {"t2v", "first_last_frame", "m2v"}}
        if mode not in valid_modes[media_type]:
            return DreaminaCliResult({"ok": False, "error": {"code": 2, "message": f"{media_type} 节点的 mode 必须是以下之一：{', '.join(sorted(valid_modes[media_type]))}。"}}, 2)
        has_width, has_height = arguments.get("width") is not None, arguments.get("height") is not None
        if has_width != has_height:
            return DreaminaCliResult({"ok": False, "error": {"code": 2, "message": "自定义尺寸必须同时提供 width 和 height。"}}, 2)
        if has_width and (arguments.get("ratio") is not None or arguments.get("resolution") is not None):
            return DreaminaCliResult({"ok": False, "error": {"code": 2, "message": "width/height 不能与 ratio/resolution 同时设置。"}}, 2)
        command = [
            "node", "edit", media_type, *self._project_args(session_id, arguments),
            "--node-id", str(arguments["node_id"]), "--mode", str(mode),
        ]
        mapping = {
            "prompt": "--prompt", "model": "--model", "ratio": "--ratio",
            "resolution": "--resolution", "width": "--width", "height": "--height",
            "duration": "--duration", "count": "--count",
        }
        for key, flag in mapping.items():
            if arguments.get(key) is not None:
                command.extend([flag, str(arguments[key])])
        for reference in arguments.get("references") or []:
            command.extend(["--ref", str(reference)])
        if not any(arguments.get(key) is not None for key in mapping) and not arguments.get("references"):
            return DreaminaCliResult({"ok": False, "error": {"code": 2, "message": "除 node_id、media_type 和 mode 外，至少提供一个要修改的生成参数。"}}, 2)
        run_requested = bool(arguments.get("run"))
        if run_requested:
            command.append("--run")
            if arguments.get("credit_ceiling") is not None:
                command.extend(["--credit-ceiling", str(arguments["credit_ceiling"])])

        result = await self.client.run(command)
        if not run_requested:
            return result

        project_id = str(
            arguments.get("project_id")
            or _session_store.get(session_id).get("project_id")
            or find_value(result.payload, {"projectId", "project_id"})
            or ""
        )
        project_url = f"https://jimeng.jianying.com/ai-tool/ai-canvas/{project_id}" if project_id else None
        result.payload.setdefault("dreamina", {}).update({
            "projectId": project_id or None,
            "projectUrl": project_url,
            "mediaType": media_type,
            "duration": arguments.get("duration"),
        })
        node_id = str(find_value(result.payload, {"nodeId", "node_id"}) or arguments["node_id"])
        submit_id = find_value(result.payload, {"submitId", "submit_id", "operationRef", "operation_ref"})
        error_data = result.payload.get("error", {})
        requires_approval = bool(
            result.returncode == 10
            or (isinstance(error_data, dict) and error_data.get("code") == 40018)
            or result.payload.get("creditConfirmation")
        )
        if submit_id:
            result.payload["dreamina"]["operationRef"] = str(submit_id)
            _session_store.update(session_id, pending={
                "project_id": project_id,
                "node_id": node_id,
                "submit_id": str(submit_id),
                "media_type": media_type,
                "duration": arguments.get("duration"),
                "awaiting_confirmation": requires_approval,
            })
        if result.is_error:
            return result
        if not project_id or not submit_id:
            result.payload["ok"] = False
            result.payload["error"] = {
                "message": "编辑运行回执缺少 projectId 或 submitId；请先查询原任务，不要再次提交。",
                "submissionState": "unknown",
            }
            result.returncode = 1
            return result
        return await self._wait(session_id, str(submit_id), project_id, media_type, arguments.get("duration"))

    async def _create_table(self, session_id: str, arguments: Dict[str, Any]) -> DreaminaCliResult:
        command = ["node", "create", "table", *self._project_args(session_id, arguments), "--template", str(arguments["template"])]
        if arguments.get("title"):
            command.extend(["--title", str(arguments["title"])])
        return await self.client.run(command)

    async def _edit_table(self, session_id: str, arguments: Dict[str, Any]) -> DreaminaCliResult:
        ops = arguments.get("ops")
        if not isinstance(ops, list) or not ops:
            return DreaminaCliResult({"ok": False, "error": {"code": 2, "message": "ops 必须是非空 JSON 操作数组。"}}, 2)
        ops_text = json.dumps(ops, ensure_ascii=False, separators=(",", ":"))
        if len(ops_text.encode("utf-8")) > 256 * 1024:
            return DreaminaCliResult({"ok": False, "error": {"code": 2, "message": "ops 超过 CLI 允许的 256 KiB。"}}, 2)
        command = [
            "node", "edit", "table", *self._project_args(session_id, arguments),
            "--node-id", str(arguments["node_id"]), "--ops", ops_text,
        ]
        if arguments.get("intent"):
            command.extend(["--intent", str(arguments["intent"])])
        return await self.client.run(command)

    async def _delete_nodes(self, session_id: str, arguments: Dict[str, Any]) -> DreaminaCliResult:
        node_ids = list(dict.fromkeys(str(node_id) for node_id in arguments["node_ids"]))
        if not node_ids or len(node_ids) > 20:
            return DreaminaCliResult({"ok": False, "error": {"code": 2, "message": "每次需指定 1 到 20 个不同节点。"}}, 2)
        project_args = self._project_args(session_id, arguments)
        project_id = (arguments.get("project_id") or _session_store.get(session_id).get("project_id"))
        if not project_id:
            return DreaminaCliResult({"ok": False, "error": {"code": 2, "message": "请先选择或绑定目标画布。"}}, 2)
        saved = _session_store.get(session_id)
        pending = saved.get("pending_delete") or {}
        approved = bool(arguments.get("approved"))
        if not approved:
            preview = await self.client.run([
                "node", "show", *project_args,
                *[part for node_id in node_ids for part in ("--node-id", node_id)],
            ])
            if preview.is_error:
                return preview
            update_id = str(uuid.uuid4())
            _session_store.update(session_id, pending_delete={
                "project_id": str(project_id),
                "node_ids": node_ids,
                "update_id": update_id,
                "created_at": time.time(),
            })
            preview.payload.setdefault("dreamina", {})["deletePreview"] = {
                "projectId": str(project_id),
                "nodeIds": node_ids,
                "awaitingUserApproval": True,
                "message": "以上是待删除节点预览；用户明确批准同一批节点后，才可再次调用 approved=true。",
            }
            return preview

        pending_ids = pending.get("node_ids") or []
        if (
            str(pending.get("project_id")) != str(project_id)
            or pending_ids != node_ids
            or time.time() - float(pending.get("created_at") or 0) > 900
        ):
            return DreaminaCliResult({"ok": False, "error": {"code": 2, "message": "没有与本次明确批准相匹配的有效删除预览；请重新预览并确认同一批节点。"}}, 2)

        update_id = str(pending["update_id"])
        confirm = await self.client.run([
            "node", "delete", "confirm", *project_args,
            *[part for node_id in node_ids for part in ("--node-id", node_id)],
            "--update-id", update_id,
        ])
        if confirm.is_error:
            return confirm
        token = find_value(confirm.payload, {"deleteConfirmationToken", "delete_confirmation_token"})
        if not token:
            confirm.payload["ok"] = False
            confirm.payload["error"] = {"message": "CLI 未返回删除确认凭证，未删除节点。"}
            confirm.returncode = 1
            return confirm
        result = await self.client.run([
            "node", "delete", *project_args,
            *[part for node_id in node_ids for part in ("--node-id", node_id)],
            "--update-id", update_id,
            "--delete-token", str(token),
        ])
        # Never let the short-lived confirmation credential escape in tool output.
        def strip_delete_tokens(value: Any) -> None:
            if isinstance(value, dict):
                for key in list(value):
                    if key in {"deleteConfirmationToken", "delete_confirmation_token"}:
                        value.pop(key, None)
                    else:
                        strip_delete_tokens(value[key])
            elif isinstance(value, list):
                for item in value:
                    strip_delete_tokens(item)

        strip_delete_tokens(result.payload)
        if not result.is_error:
            _session_store.update(session_id, pending_delete=None)
        return result

    async def _create_canvas(self, session_id: str, name: Optional[str]) -> DreaminaCliResult:
        canvas_name = (name or "飞书创作").strip()[:100] or "飞书创作"
        result = await self.client.run(["canvas", "create", canvas_name])
        if result.is_error:
            return result
        project_id = find_value(result.payload.get("data", {}), {"projectId", "project_id"})
        if not project_id:
            result.payload["ok"] = False
            result.payload["error"] = {"message": "画布创建响应中没有 projectId；请先查询结果，不要重复创建。", "submissionState": "unknown"}
            result.returncode = 1
            return result
        project_url = f"https://jimeng.jianying.com/ai-tool/ai-canvas/{project_id}"
        _session_store.update(session_id, project_id=project_id, project_url=project_url)
        result.payload.setdefault("data", {})["projectUrl"] = project_url
        return result

    async def _ensure_canvas(self, session_id: str) -> Tuple[Optional[str], Optional[str], Optional[DreaminaCliResult]]:
        saved = _session_store.get(session_id)
        if saved.get("project_id"):
            project_id = str(saved["project_id"])
            project_url = saved.get("project_url") or f"https://jimeng.jianying.com/ai-tool/ai-canvas/{project_id}"
            return project_id, project_url, None
        suffix = hashlib.sha256(session_id.encode("utf-8")).hexdigest()[:6]
        result = await self._create_canvas(session_id, f"飞书创作-{suffix}")
        if result.is_error:
            return None, None, result
        project_id = _session_store.get(session_id).get("project_id")
        project_id = str(project_id)
        return project_id, _session_store.get(session_id).get("project_url") or f"https://jimeng.jianying.com/ai-tool/ai-canvas/{project_id}", None

    async def _import_references(
        self, session_id: str, project_id: str, indexes: List[int], context: Dict[str, Any]
    ) -> Tuple[List[str], Optional[DreaminaCliResult]]:
        media = context.get("reference_media") or []
        references: List[str] = []
        for index in indexes:
            if index < 0 or index >= len(media):
                return [], DreaminaCliResult({"ok": False, "error": {"code": 2, "message": f"参考素材序号无效: {index}"}}, 2)
            item = media[index]
            if not isinstance(item, dict) or not item.get("path"):
                return [], DreaminaCliResult({"ok": False, "error": {"code": 2, "message": f"参考素材 {index} 没有可用的本地文件"}}, 2)
            path = os.path.abspath(str(item["path"]))
            media_type = str(item.get("type") or "image")
            if media_type not in {"image", "video"} or not os.path.isfile(path):
                return [], DreaminaCliResult({"ok": False, "error": {"code": 2, "message": f"参考素材 {index} 不可读或类型不支持"}}, 2)
            stat = os.stat(path)
            identity = hashlib.sha256(f"{session_id}|{project_id}|{media_type}|{path}|{stat.st_size}|{stat.st_mtime_ns}".encode("utf-8")).hexdigest()
            saved = _session_store.get(session_id)
            reference_nodes = dict(saved.get("reference_nodes") or {})
            node_id = reference_nodes.get(identity)
            if not node_id:
                resource_id = str(uuid.uuid5(uuid.NAMESPACE_URL, identity))
                result = await self.client.run([
                    "resource", "upload", "--project-id", project_id,
                    "--resource-id", resource_id,
                    "--file", path,
                    "--type", media_type,
                    "--name", os.path.basename(path)[:120],
                    "--as-node",
                ])
                if result.is_error:
                    return [], result
                node_id = find_value(result.payload.get("data", {}), {"nodeId", "node_id"})
                imported_resource = find_value(result.payload.get("data", {}), {"resourceId", "resource_id"})
                if node_id:
                    reference_nodes[identity] = f"node:{node_id}"
                elif imported_resource:
                    reference_nodes[identity] = f"res:{imported_resource}"
                else:
                    result.payload["ok"] = False
                    result.payload["error"] = {"message": "素材上传响应中没有 nodeId 或 resourceId；请先检查画布，不要重复上传。", "submissionState": "unknown"}
                    result.returncode = 1
                    return [], result
                _session_store.update(session_id, reference_nodes=reference_nodes)
                node_id = reference_nodes[identity]
            references.append(str(node_id))
        return references, None

    async def _generate(self, session_id: str, media_type: str, arguments: Dict[str, Any], context: Dict[str, Any]) -> DreaminaCliResult:
        project_id, project_url, error = await self._ensure_canvas(session_id)
        if error:
            return error
        reference_indexes = arguments.get("reference_indexes") or []
        references, error = await self._import_references(session_id, project_id, reference_indexes, context)
        if error:
            return error
        node_ids = arguments.get("reference_node_ids") or []
        for raw_node_id in node_ids:
            node_id = str(raw_node_id or "").strip()
            if node_id.startswith("node:"):
                node_id = node_id[len("node:"):]
            if not node_id or node_id.startswith("res:"):
                return DreaminaCliResult({"ok": False, "error": {"code": 2, "message": f"画布节点引用无效: {raw_node_id!r}；请传入 dreamina_show_nodes 返回的 nodeId。"}}, 2)
            references.append(f"node:{node_id}")

        mode = str(arguments.get("mode") or "")
        if media_type == "video" and mode == "first_last_frame" and not 1 <= len(references) <= 2:
            return DreaminaCliResult({"ok": False, "error": {"code": 2, "message": "first_last_frame 需要 1 个首帧引用，或按顺序提供 2 个首尾帧引用。"}}, 2)
        if media_type == "video" and mode == "m2v" and not references:
            return DreaminaCliResult({"ok": False, "error": {"code": 2, "message": "m2v 模式至少需要一个参考素材；请提供 reference_indexes 或 reference_node_ids。"}}, 2)

        # The guide documents these constraints for this canonical model. Reject
        # incompatible requests locally instead of sending a doomed CLI submission.
        model = str(arguments.get("model") or "").strip().lower()
        if media_type == "video" and model == "seedance_1.0_fast":
            resolution = str(arguments.get("resolution") or "").strip().lower()
            if resolution and resolution not in {"720p", "1080p"}:
                return DreaminaCliResult({"ok": False, "error": {"code": 2, "message": "Seedance 1.0 Fast 仅支持 720p 或 1080p；请调整分辨率后再提交。"}}, 2)
            duration = arguments.get("duration")
            if duration is not None and not 5 <= float(duration) <= 10:
                return DreaminaCliResult({"ok": False, "error": {"code": 2, "message": "Seedance 1.0 Fast 支持 5–10 秒时长；请调整时长后再提交。"}}, 2)
            if mode not in {"t2v", "first_last_frame"}:
                return DreaminaCliResult({"ok": False, "error": {"code": 2, "message": "Seedance 1.0 Fast 支持文生视频或首帧模式，不支持 m2v。"}}, 2)
        cli_args = [
            "node", "create", media_type,
            "--project-id", project_id,
            "--mode", arguments["mode"],
            "--model", arguments["model"],
            "--prompt", arguments["prompt"],
            "--run",
        ]
        if arguments.get("title"):
            cli_args.extend(["--title", str(arguments["title"])])
        for key, flag in (("ratio", "--ratio"), ("resolution", "--resolution"), ("count", "--count"), ("duration", "--duration")):
            if arguments.get(key) is not None:
                cli_args.extend([flag, str(arguments[key])])
        for reference in references:
            cli_args.extend(["--ref", reference])

        result = await self.client.run(cli_args)
        result.payload.setdefault("dreamina", {})["projectId"] = project_id
        result.payload["dreamina"]["projectUrl"] = project_url
        result.payload["dreamina"]["mediaType"] = media_type
        result.payload["dreamina"]["duration"] = arguments.get("duration")
        node_id = find_value(result.payload, {"nodeId", "node_id"})
        submit_id = find_value(result.payload, {"submitId", "submit_id", "operationRef", "operation_ref"})
        if submit_id:
            error_data = result.payload.get("error", {})
            requires_approval = bool(
                result.returncode == 10
                or (isinstance(error_data, dict) and error_data.get("code") == 40018)
                or result.payload.get("creditConfirmation")
            )
            pending = {
                "project_id": project_id,
                "node_id": node_id,
                "submit_id": str(submit_id),
                "media_type": media_type,
                "duration": arguments.get("duration"),
                "awaiting_confirmation": requires_approval,
            }
            _session_store.update(session_id, pending=pending)
            result.payload["dreamina"]["operationRef"] = str(submit_id)
        if result.is_error:
            return result
        if not submit_id:
            result.payload["ok"] = False
            result.payload["error"] = {"message": "生成命令响应中没有 submitId；请先查询任务状态，不要重提。", "submissionState": "unknown"}
            result.returncode = 1
            return result
        return await self._wait(session_id, str(submit_id), project_id, media_type, arguments.get("duration"))

    async def _wait(
        self,
        session_id: str,
        operation_ref: str,
        project_id: str,
        media_type: str,
        duration: Optional[float],
    ) -> DreaminaCliResult:
        wait_result = await self.client.run([
            "operation", "wait", operation_ref,
            "--project-id", project_id,
        ], timeout=float(safe_conf_get("dreamina_cli_wait_timeout", 620)))
        if wait_result.is_error:
            wait_result.payload.setdefault("dreamina", {})
            wait_result.payload["dreamina"].update({
                "projectId": project_id,
                "operationRef": operation_ref,
                "mediaType": media_type,
                "duration": duration,
                "projectUrl": _session_store.get(session_id).get("project_url") or f"https://jimeng.jianying.com/ai-tool/ai-canvas/{project_id}",
            })
            return wait_result

        data = wait_result.payload.get("data", {})
        resources = data.get("resources", []) if isinstance(data, dict) else []
        if not isinstance(resources, list) or not resources:
            wait_result.payload["ok"] = False
            wait_result.payload["error"] = {"message": "任务结束回执没有可交付素材；保留原 operationRef 以便查询。", "submissionState": data.get("state") if isinstance(data, dict) else "unknown"}
            wait_result.returncode = 1
            return wait_result

        downloaded = []
        user_dir = get_response_dir("dreamina", session_id)
        for item in resources:
            if not isinstance(item, dict) or str(item.get("state", "")).lower() not in {"succeeded", "success", "completed"}:
                continue
            resource_id = item.get("resourceId") or item.get("resource_id")
            if not resource_id:
                continue
            extension = str(item.get("format") or ("png" if media_type == "image" else "mp4")).lower().split("/")[-1]
            if extension not in {"png", "jpg", "jpeg", "webp", "mp4", "mov", "webm"}:
                extension = "png" if media_type == "image" else "mp4"
            output_path = os.path.join(user_dir, f"{uuid.uuid4()}.{extension}")
            download = await self.client.run([
                "resource", "download", str(resource_id),
                "--project-id", project_id,
                "--output", output_path,
            ])
            if download.is_error:
                download.payload.setdefault("dreamina", {})
                download.payload["dreamina"].update({"projectId": project_id, "operationRef": operation_ref, "resourceId": resource_id})
                return download
            if not os.path.isfile(output_path) or os.path.getsize(output_path) <= 0:
                return DreaminaCliResult({
                    "ok": False,
                    "error": {
                        "message": "CLI 报告素材下载成功，但本地文件不存在或为空；请用原资源 ID 查询，不要重新生成。",
                        "resourceId": resource_id,
                        "operationRef": operation_ref,
                    },
                    "dreamina": {"projectId": project_id, "projectUrl": _session_store.get(session_id).get("project_url")},
                }, 1)
            downloaded.append({"path": output_path, "resourceId": resource_id, "format": item.get("format")})

        if not downloaded:
            wait_result.payload["ok"] = False
            wait_result.payload["error"] = {"message": "任务未返回成功状态的可交付素材；请根据资源状态排查。", "submissionState": data.get("state") if isinstance(data, dict) else "unknown"}
            wait_result.returncode = 1
            return wait_result

        project_url = _session_store.get(session_id).get("project_url") or f"https://jimeng.jianying.com/ai-tool/ai-canvas/{project_id}"
        completion = {
            "projectId": project_id,
            "projectUrl": project_url,
            "operationRef": operation_ref,
            "mediaType": media_type,
            "duration": duration,
            "files": downloaded,
        }
        wait_result.payload.setdefault("dreamina", {})["completion"] = completion
        _session_store.update(session_id, pending=None)
        return wait_result

    async def _resume(self, session_id: str, arguments: Dict[str, Any]) -> DreaminaCliResult:
        saved = _session_store.get(session_id).get("pending") or {}
        expected = (str(saved.get("project_id")), str(saved.get("node_id")), str(saved.get("submit_id")))
        actual = (str(arguments["project_id"]), str(arguments["node_id"]), str(arguments["submit_id"]))
        if expected != actual or not all(actual) or not saved.get("awaiting_confirmation"):
            return DreaminaCliResult({"ok": False, "error": {"code": 2, "message": "恢复身份与该用户保存的待批准任务不匹配；停止提交。"}}, 2)
        confirm = await self.client.run([
            "node", "confirm",
            "--project-id", actual[0],
            "--node-id", actual[1],
            "--credit-ceiling", str(arguments["credit_ceiling"]),
        ])
        if confirm.is_error:
            return confirm
        token = find_value(confirm.payload, {"creditConfirmationToken", "credit_confirmation_token"})
        if not token:
            confirm.payload["ok"] = False
            confirm.payload["error"] = {"message": "积分确认回执没有 creditConfirmationToken；未继续运行。"}
            confirm.returncode = 1
            return confirm
        run = await self.client.run([
            "node", "run",
            "--project-id", actual[0],
            "--node-id", actual[1],
            "--submit-id", actual[2],
            "--credit-token", str(token),
        ])
        # The short-lived credit token is intentionally kept out of returned data and logs.
        run.payload.pop("creditConfirmationToken", None)
        if run.is_error:
            return run
        return await self._wait(
            session_id,
            actual[2],
            actual[0],
            arguments["media_type"],
            arguments.get("duration"),
        )


class DreaminaProvider(MCPProvider):
    name = "dreamina_cli"

    def __init__(self):
        self.client = DreaminaCliClient()

    def enabled(self) -> bool:
        return any(
            isinstance(state, dict) and state.get("dreamina_cli_enabled")
            for state in model_state._model_states.values()
        )

    async def ready(self, session_id: Optional[str] = None) -> bool:
        if not session_id or not model_state.is_dreamina_cli_enabled(session_id):
            return False
        if not self.client.is_installed():
            logger.warning("[DreaminaCLI] CLI binary not found; set dreamina_cli_path or DREAMINA_CANVAS_BIN")
            return False
        return True

    @contextlib.asynccontextmanager
    async def connect(self):
        yield DreaminaConnection(self.client)

    def instructions(self) -> str:
        return (
            "\n\n[即梦画布 CLI 工具规范]\n"
            "用户询问当前画布或账号画布时，使用 dreamina_get_current_canvas / dreamina_list_canvases；用户指定或要求切换画布时，先核对列表中的 projectId，再调用 dreamina_use_canvas。"
            "在画布内查找或读取既有内容时使用 dreamina_list_nodes / dreamina_show_nodes；用户要取回已有图片或视频时，先读取目标节点并将对应 resourceId 传给 dreamina_download_resource，不要重新生成。修改标题、位置或文本时先读取目标节点，再调用 dreamina_edit_node_metadata。x 与 y 必须同时提供。"
            "修改已有图片/视频生成设置时先读取该节点，并通过 dreamina_edit_generation_node 提交完整设置和引用；默认只保存草稿，只有用户明确要求立即生成时才设置 run=true。运行遇到积分确认时展示上限并等待批准，批准后用原 project_id/node_id/submit_id 调用 dreamina_resume_generation。"
            "表格通过 dreamina_create_table 和 dreamina_edit_table 操作；编辑前先读取表格结构，ops 只能按 CLI 支持的表格操作构造。删除节点必须先调用 dreamina_delete_nodes 取得预览，展示目标并等待用户明确批准同一批节点，再用相同 project_id/node_ids 和 approved=true 调用；不得跳过预览或推定批准。"
            "SeedDream 与 SeedDance 按钮只表示即梦创作后端已启用，不代表输出类型。根据用户本轮提示词选择图片或视频工具；"
            "明确要求生成图片时调用 dreamina_generate_image，明确要求生成视频时调用 dreamina_generate_video。"
            "用户只是讨论或询问时不要生成；确实无法判断要图片还是视频时先询问。\n"
            "生成前调用 dreamina_list_models，使用返回的当前账号可用 canonical model 与规格，不猜测模型 ID 或不支持的参数；尤其先核对所选模型支持的模式、分辨率和时长。"
            "即梦工具会自动为该用户复用或创建画布、导入本轮明确选择的本地参考素材、提交并等待同一任务、下载终态产物。"
            "生成可通过 reference_indexes 引用本条消息素材，也可通过 reference_node_ids 直接引用当前画布既有节点；先用 dreamina_list_nodes / dreamina_show_nodes 确认准确 nodeId。"
            "视频按提示和素材选择 t2v、first_last_frame 或 m2v；首尾帧按顺序传入，first_last_frame 支持一张首帧或两张首尾帧。\n"
            "若工具返回积分确认要求，展示服务端报价/最低上限并等待用户明确批准；批准后用原 projectId、nodeId、submitId 调用 dreamina_resume_generation。"
            "未授权不得调用恢复工具；不要传递、推断或输出确认 token。运行和等待结果不确定时沿用原 operationRef 查询，不能重新提交生成。"
            "生成成功后直接说明完成；应用会把图片/视频及画布链接交付给飞书。不要伪造完成状态或资源链接。\n"
        )

    async def on_call_tool(
        self,
        connection: DreaminaConnection,
        tool_name: str,
        arguments: Dict[str, Any],
        context: Optional[Dict[str, Any]] = None,
    ) -> DreaminaCliResult:
        return await connection.call_tool(tool_name, arguments or {}, context or {})

    async def on_result(
        self,
        tool_name: str,
        arguments: Dict[str, Any],
        raw_result: Any,
        state: Dict[str, Any],
        context: Optional[Dict[str, Any]] = None,
    ) -> Tuple[str, bool]:
        payload = getattr(raw_result, "payload", {})
        is_error = bool(getattr(raw_result, "is_error", False))
        if isinstance(payload, dict):
            logger.info(
                "[DreaminaCLI] tool result: tool=%s, ok=%s, invocation_id=%s",
                tool_name,
                payload.get("ok"),
                find_value(payload.get("meta", {}), {"invocationId", "invocation_id"}),
            )
        dreamina = payload.get("dreamina", {}) if isinstance(payload, dict) else {}
        completion = dreamina.get("completion") if isinstance(dreamina, dict) else None
        if completion and isinstance(completion, dict):
            files = completion.get("files", [])
            media_type = completion.get("mediaType")
            captured = {
                "source_model": "Dreamina Canvas",
                "project_url": completion.get("projectUrl"),
                "project_id": completion.get("projectId"),
                "operation_ref": completion.get("operationRef"),
                "resource_ids": [item.get("resourceId") for item in files if isinstance(item, dict) and item.get("resourceId")],
                "duration": completion.get("duration") or 5,
            }
            if media_type == "image":
                captured["image_paths"] = [item["path"] for item in files if item.get("path")]
            elif media_type == "video" and files:
                captured["video_path"] = files[0].get("path")
            previous = state.get("captured_media")
            if (
                media_type == "image"
                and isinstance(previous, dict)
                and previous.get("source_model") == captured["source_model"]
                and previous.get("image_paths")
            ):
                merged_paths = list(previous.get("image_paths", []))
                merged_resource_ids = list(previous.get("resource_ids", []))
                known_paths = set(merged_paths)
                known_resource_ids = set(merged_resource_ids)
                for item in files:
                    if not isinstance(item, dict):
                        continue
                    resource_id = item.get("resourceId")
                    path = item.get("path")
                    if resource_id and resource_id in known_resource_ids:
                        continue
                    if path and path not in known_paths:
                        merged_paths.append(path)
                        known_paths.add(path)
                    if resource_id and resource_id not in known_resource_ids:
                        merged_resource_ids.append(resource_id)
                        known_resource_ids.add(resource_id)
                captured["image_paths"] = merged_paths
                captured["resource_ids"] = merged_resource_ids
                captured["project_url"] = captured.get("project_url") or previous.get("project_url")
                captured["project_id"] = captured.get("project_id") or previous.get("project_id")
                captured["operation_ref"] = captured.get("operation_ref") or previous.get("operation_ref")
            state["captured_media"] = captured
            state["dreamina_captured_media"] = captured
            logger.info(
                "[DreaminaCLI] media ready: type=%s, files=%d, project_id=%s",
                media_type,
                len(files),
                completion.get("projectId"),
            )
        model_payload = copy.deepcopy(payload) if isinstance(payload, dict) else payload
        if isinstance(model_payload, dict):
            model_dreamina = model_payload.get("dreamina")
            if isinstance(model_dreamina, dict):
                model_completion = model_dreamina.get("completion")
                if isinstance(model_completion, dict) and isinstance(model_completion.get("files"), list):
                    model_completion["files"] = [
                        {key: value for key, value in item.items() if key != "path"}
                        for item in model_completion["files"]
                        if isinstance(item, dict)
                    ]
                if model_dreamina.get("downloadedExistingResource") and isinstance(model_payload.get("data"), dict):
                    model_payload["data"].pop("path", None)
            self._redact_confirmation_tokens(model_payload)
        serialized = serialize_mcp_result(
            DreaminaCliResult(model_payload, getattr(raw_result, "returncode", 0))
        )
        return serialized, is_error

    @staticmethod
    def _redact_confirmation_tokens(value: Any) -> None:
        if isinstance(value, dict):
            for key in list(value.keys()):
                if str(key).lower() in {"creditconfirmationtoken", "credit_confirmation_token", "credit_token"}:
                    value.pop(key, None)
                else:
                    DreaminaProvider._redact_confirmation_tokens(value[key])
        elif isinstance(value, list):
            for item in value:
                DreaminaProvider._redact_confirmation_tokens(item)

    def is_cacheable_tool(self, tool_name: str, arguments: Dict[str, Any]) -> bool:
        return False

