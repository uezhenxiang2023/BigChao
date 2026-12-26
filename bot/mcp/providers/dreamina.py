# encoding:utf-8
"""Doubao tools backed by the supported Dreamina Canvas CLI."""

import contextlib
import copy
import hashlib
import json
import os
import threading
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
                "name": "dreamina_list_models",
                "description": "查询即梦画布当前账号可用的图片或视频模型及规格。生成前先调用此工具并使用返回的 canonical model 标识。",
                "input_schema": _object_schema(
                    {"type": _string("模型类别", ["image", "video"])}, ["type"]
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
                "description": "在即梦画布生成图片。仅用户明确需要出图时调用；先查询图片模型目录，参考当前消息中的图片时传入对应 reference_indexes。工具会提交并等待完成，成功后返回已下载图片。",
                "input_schema": _object_schema(
                    {
                        "prompt": _string("完整图片生成或编辑提示词"),
                        "model": _string("model ls 返回的图片模型 canonical 标识"),
                        "mode": _string("文生图或图生图", ["t2i", "i2i"]),
                        "ratio": _string("宽高比，例如 1:1、3:4、16:9"),
                        "resolution": _string("模型支持的分辨率，例如 2K"),
                        "count": {"type": "integer", "minimum": 1, "description": "输出数量，依照模型规格"},
                        "reference_indexes": {"type": "array", "items": {"type": "integer", "minimum": 0}, "description": "本条消息附带参考图片的从 0 开始序号"},
                        "title": _string("画布节点标题"),
                    }, ["prompt", "model", "mode"]
                ),
            },
            {
                "name": "dreamina_generate_video",
                "description": "在即梦画布生成视频。仅用户明确需要视频时调用；先查询视频模型目录，根据素材和用户意图选择 t2v、first_last_frame 或 m2v。参考本条消息素材时传入对应 reference_indexes。工具会提交并等待完成，成功后返回已下载视频。",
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
            "SeedDream 与 SeedDance 按钮只表示即梦创作后端已启用，不代表输出类型。根据用户本轮提示词选择图片或视频工具；"
            "明确要求生成图片时调用 dreamina_generate_image，明确要求生成视频时调用 dreamina_generate_video。"
            "用户只是讨论或询问时不要生成；确实无法判断要图片还是视频时先询问。\n"
            "生成前调用 dreamina_list_models，使用返回的当前账号可用 canonical model 与规格，不猜测模型 ID 或不支持的参数。"
            "即梦工具会自动为该用户复用或创建画布、导入本轮明确选择的本地参考素材、提交并等待同一任务、下载终态产物。"
            "视频按提示和素材选择 t2v、first_last_frame 或 m2v；首尾帧的 reference_indexes 按顺序给出。\n"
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
                "duration": completion.get("duration") or 5,
            }
            if media_type == "image":
                captured["image_paths"] = [item["path"] for item in files if item.get("path")]
            elif media_type == "video" and files:
                captured["video_path"] = files[0].get("path")
            state["captured_media"] = captured
            state["dreamina_captured_media"] = captured
            logger.info(
                "[DreaminaCLI] generation completed: type=%s, files=%d, project_id=%s",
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

