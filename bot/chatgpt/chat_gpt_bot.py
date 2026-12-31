# encoding:utf-8

import base64
import asyncio
import json
import os
import time

import openai

from openai import OpenAI
from bot.bot import Bot
from bot.chatgpt.chat_gpt_session import ChatGPTSession
from bot.openai.openai_error import (
    format_openai_error,
    is_openai_api_error,
    is_openai_connection_error,
    is_openai_error,
    is_openai_rate_limit_error,
    is_openai_timeout_error,
)
from bot.session_manager import SessionManager
from bridge.context import ContextType
from bridge.reply import Reply, ReplyType
from common.log import logger
from common.model_status import model_state
from common.token_bucket import TokenBucket
from common import memory,const
from config import conf

_chatgpt_sessions = SessionManager(ChatGPTSession, model="gpt-3.5-turbo")

# OpenAI对话模型API (可用)
class ChatGPTBot(Bot):
    def __init__(self):
        super().__init__()
        self.api_key = conf().get("openai_api_key")
        self.use_responses_api = conf().get("openai_use_responses_api", False)
        self.base_url=self._normalize_openai_base_url(conf().get("openai_api_base"))
        self.client = OpenAI(api_key=self.api_key, base_url=self.base_url)
        if conf().get("rate_limit_chatgpt"):
            self.tb4chatgpt = TokenBucket(conf().get("rate_limit_chatgpt", 20))
        self.sessions = _chatgpt_sessions

    def _should_use_responses_api(self, model: str) -> bool:
        return (
            self.use_responses_api
            or model in const.GPT54_LIST
            or model in const.GPT6_LIST
        )

    def _normalize_openai_base_url(self, base_url: str | None) -> str:
        normalized = str(base_url or "https://api.openai.com/v1").rstrip("/")
        if not normalized.endswith("/v1"):
            normalized = f"{normalized}/v1"
        return normalized

    def reply(self, query, context=None):
        try:
            session_id = context["session_id"]
            self.model = model_state.get_basic_state(session_id)
            self.Model_ID = self.model.upper()

            self.args = {
                "model": self.model,
                "temperature": conf().get("temperature", 0.9),
                "max_tokens": 4096,
                "top_p": conf().get("top_p", 1),
                "frequency_penalty": conf().get("frequency_penalty", 0.0),
                "presence_penalty": conf().get("presence_penalty", 0.0),
                "timeout": conf().get("request_timeout", None),
            }

            if context.type != ContextType.TEXT:
                return Reply(ReplyType.ERROR, f"[{self.Model_ID}]不支持处理{context.type}类型的消息")

            logger.info(f"[{self.Model_ID}] query={query}, requester={session_id}")

            media_contents = self._consume_media_contents(session_id)
            if media_contents:
                logger.info(
                    f"[{self.Model_ID}] media injection summary, "
                    f"blocks={self._summarize_user_media_blocks(media_contents)}"
                )
                media_contents.append({"type": "text", "text": query})
                query = media_contents

            session = self.sessions.build_session(session_id)
            session.model = self.model
            session = self.sessions.session_query(query, session_id)
            logger.debug(f"[{self.Model_ID}] session query={session.messages}")

            reply_content = self.reply_text(session_id, session, args=self.args)
            logger.debug(
                "[{}] new_query={}, session_id={}, reply_cont={}, completion_tokens={}".format(
                    self.Model_ID,
                    session.messages,
                    session_id,
                    reply_content["content"],
                    reply_content["completion_tokens"],
                )
            )
            if reply_content["completion_tokens"] == 0 and len(reply_content["content"]) > 0:
                return Reply(ReplyType.ERROR, reply_content["content"])
            if reply_content["completion_tokens"] > 0:
                media_info = reply_content.get("media_info")
                reply_text = reply_content["content"]
                if (
                    (media_info and media_info.get("image_paths"))
                    or model_state.is_blender_mcp_enabled(session_id)
                    or model_state.is_unreal_mcp_enabled(session_id)
                ):
                    from bot.mcp.hub import MCPHub

                    reply_text = MCPHub.strip_local_file_paths(reply_text)
                logger.info(f"[{self.Model_ID}] reply={reply_text}, requester={session_id}")
                self.sessions.session_reply(reply_text, session_id, reply_content["total_tokens"])
                function_response = reply_content.get("function_response")
                if function_response:
                    return Reply(ReplyType.FILE, {
                        "reply_text": reply_text,
                        "function_response": function_response,
                    })
                if media_info and (media_info.get("image_urls") or media_info.get("image_paths")):
                    images = (media_info.get("image_urls") or []) + (media_info.get("image_paths") or [])
                    clean_reply = reply_text
                    if media_info.get("source_model") == "Dreamina Canvas" and media_info.get("project_url"):
                        canvas_link = f"画布：{media_info['project_url']}"
                        if canvas_link not in clean_reply:
                            clean_reply = f"{clean_reply}\n\n{canvas_link}".strip()
                    return Reply(ReplyType.IMAGE_URL, {"images": images, "text": clean_reply})
                if media_info and media_info.get("video_url"):
                    return Reply(
                        ReplyType.VIDEO_URL,
                        (
                            media_info.get("duration", 5),
                            media_info["video_url"],
                            reply_text,
                        ),
                    )
                if media_info and media_info.get("video_path"):
                    return Reply(
                        ReplyType.VIDEO_URL,
                        (
                            media_info.get("duration", 5),
                            media_info["video_path"],
                            reply_text,
                        ),
                    )
                return Reply(ReplyType.TEXT, reply_text)

            logger.debug("[{}] reply {} used 0 tokens.".format(self.Model_ID, reply_content))
            return Reply(ReplyType.ERROR, reply_content["content"])
        except Exception as e:
            model_id = getattr(self, "Model_ID", "OPENAI")
            logger.error(f"[{model_id}] fetch reply error, {e}")
            if is_openai_error(e):
                return Reply(ReplyType.ERROR, format_openai_error(e, getattr(self, "model", model_id)))
            return Reply(ReplyType.ERROR, f"[{model_id}] {e}")

    def reply_text(self,session_id:str, session: ChatGPTSession, args=None, retry_count=0) -> dict:
        """
        call openai's API to get the answer
        :param session: a conversation session
        :param session_id: session id
        :param retry_count: retry count
        :return: {}
        """
        try:
            if conf().get("rate_limit_chatgpt") and not self.tb4chatgpt.get_token():
                logger.warn("[{}] local rate limit exceeded".format(self.model))
                return {
                    "total_tokens": 0,
                    "completion_tokens": 0,
                    "content": f"[{self.model.upper()}] OpenAI 当前请求过多，已触发限流，请稍后重试。",
                }
            messages = session.messages
            if self._should_use_responses_api(args["model"]):
                try:
                    response, media_info, function_response = asyncio.run(
                        self._run_mcp_chat(session_id, session, messages, args)
                    )
                    normalized_response = self._normalize_response_payload(response)
                    return {
                        "total_tokens": self._extract_response_total_tokens(normalized_response),
                        "completion_tokens": self._extract_response_output_tokens(normalized_response),
                        "content": self._extract_response_text(normalized_response),
                        "media_info": media_info,
                        "function_response": function_response,
                    }
                except openai.NotFoundError as e:
                    logger.warning(
                        "[{}] Responses API not supported by current upstream, fallback to Chat Completions: {}".format(
                            self.Model_ID, e
                        )
                    )
                    session.previous_response_id = None
                    session.remote_history_outdated = True
                except openai.APIError as e:
                    session.previous_response_id = None
                    session.remote_history_outdated = True
                    if "404" in str(e):
                        logger.warning(
                            "[{}] Responses API returned 404, fallback to Chat Completions: {}".format(
                                self.Model_ID, e
                            )
                        )
                    else:
                        raise
                except Exception:
                    session.previous_response_id = None
                    session.remote_history_outdated = True
                    raise
            response = self.client.chat.completions.create(messages=messages, **args)
            return {
                "total_tokens": response.usage.total_tokens,
                "completion_tokens": response.usage.completion_tokens,
                "content": response.choices[0].message.content,
            }
        except Exception as e:
            from bot.mcp.hub import MCPHub

            e = MCPHub.unwrap_exception_group(e)
            need_retry = retry_count < 2
            result = {"completion_tokens": 0, "content": "我现在有点累了，等会再来吧"}
            if is_openai_rate_limit_error(e):
                logger.warn("[{}] RateLimitError: {}".format(self.model, e))
                result["content"] = format_openai_error(e, self.model)
                if need_retry:
                    time.sleep(20)
            elif is_openai_timeout_error(e):
                logger.warn("[{}] Timeout: {}".format(self.model, e))
                result["content"] = format_openai_error(e, self.model)
                if need_retry:
                    time.sleep(5)
            elif is_openai_connection_error(e):
                logger.warn("[{}] APIConnectionError: {}".format(self.model, e))
                result["content"] = format_openai_error(e, self.model)
                if need_retry:
                    time.sleep(5)
            elif is_openai_api_error(e):
                logger.warn("[{}] APIError: {}".format(self.model, e))
                result["content"] = format_openai_error(e, self.model)
                if need_retry:
                    time.sleep(10)
            else:
                logger.exception("[{}] Exception: {}".format(self.model, e))
                need_retry = False
                self.sessions.clear_session(session.session_id)

            if need_retry:
                logger.warn("[{}] 第{}次重试".format(self.model, retry_count + 1))
                return self.reply_text(session_id,session, args, retry_count + 1)
            else:
                return result

    def _create_response(
        self,
        session: ChatGPTSession,
        messages: list,
        args: dict,
        tools=None,
        instructions=None,
    ):
        request_kwargs = {
            "model": args["model"],
            "input": self._to_response_input(messages),
            "store": True,
        }
        temperature = args.get("temperature")
        if (
            temperature is not None
            and args["model"] not in const.GPT54_LIST
            and args["model"] not in const.GPT6_LIST
        ):
            request_kwargs["temperature"] = temperature
        max_output_tokens = args.get("max_tokens")
        if max_output_tokens is not None:
            request_kwargs["max_output_tokens"] = max_output_tokens
        if tools:
            request_kwargs["tools"] = tools
            request_kwargs["tool_choice"] = "auto"
        if instructions:
            request_kwargs["instructions"] = instructions

        logger.info(
            "[{}] call Responses API, base_url={}, use_config_flag={}, stream={}, session_previous_response_id={}, remote_history_outdated={}".format(
                self.Model_ID,
                self._normalize_openai_base_url(conf().get("openai_api_base")),
                conf().get("openai_use_responses_api", False),
                request_kwargs.get("stream", False),
                session.previous_response_id,
                session.remote_history_outdated,
            )
        )

        if session.previous_response_id and not session.remote_history_outdated:
            request_kwargs["input"] = self._to_response_input([messages[-1]])
            request_kwargs["previous_response_id"] = session.previous_response_id
            logger.info(
                f"[{self.Model_ID}] Responses API using previous_response_id={session.previous_response_id} "
                f"with latest user turn only"
            )
            try:
                response = self.client.responses.create(**request_kwargs)
                session.previous_response_id = getattr(response, "id", None)
                session.remote_history_outdated = False
                logger.info(
                    f"[{self.Model_ID}] Responses API response_id={getattr(response, 'id', None)}, "
                    f"previous_response_id={getattr(response, 'previous_response_id', None)}"
                )
                return response

            except Exception as e:
                logger.warning(
                    "[{}] Responses API continuation failed, fallback to local history replay: {}".format(
                        self.Model_ID, e
                    )
                )
                session.previous_response_id = None
                session.remote_history_outdated = True

        request_kwargs.pop("previous_response_id", None)
        logger.info(
            f"[{self.Model_ID}] Responses API using local history replay, "
            f"message_count={len(messages)}"
        )
        response = self.client.responses.create(**request_kwargs)
        session.previous_response_id = getattr(response, "id", None)
        session.remote_history_outdated = False
        logger.info(
            f"[{self.Model_ID}] Responses API response_id={getattr(response, 'id', None)}, "
            f"previous_response_id={getattr(response, 'previous_response_id', None)}"
        )
        return response

    async def _run_mcp_chat(self, session_id, session, messages, args):
        from bot.mcp.hub import mcp_hub

        context = {
            "session_id": session_id,
            "messages": messages,
        }
        async with mcp_hub.session(session_id=session_id, context=context) as mcp:
            if not mcp.has_tools:
                logger.info(f"[{self.Model_ID}] 无可用 MCP 工具，回退为普通会话")
                return self._create_response(session, messages, args), None, None

            tools = [
                {
                    "type": "function",
                    "name": tool["name"],
                    "description": tool["description"],
                    "parameters": tool["input_schema"],
                }
                for tool in mcp.tool_definitions
            ]
            instructions = mcp.instructions or None
            max_rounds = mcp.max_tool_rounds
            stateless_input = self._to_response_input(messages)
            use_stateless_continuation = False
            response = self._create_response(
                session,
                messages,
                args,
                tools=tools,
                instructions=instructions,
            )

            for round_idx in range(max_rounds):
                output_items = self._get_attr_or_key(response, "output", []) or []
                tool_calls = [
                    item
                    for item in output_items
                    if self._get_attr_or_key(item, "type") == "function_call"
                ]
                if not tool_calls:
                    media_info = await mcp.finalize()
                    captured_image_paths = []
                    image_sources = []
                    for state_key, source_label in (
                        ("blender_image_paths", "Blender MCP"),
                        ("unreal_image_paths", "Unreal MCP"),
                    ):
                        paths = mcp.state.get(state_key) or []
                        if paths:
                            captured_image_paths.extend(
                                path for path in paths if path not in captured_image_paths
                            )
                            image_sources.append(source_label)
                    if captured_image_paths:
                        if not isinstance(media_info, dict):
                            media_info = {}
                        media_info["image_paths"] = captured_image_paths
                        media_info.setdefault(
                            "source_model",
                            image_sources[0] if len(image_sources) == 1 else " + ".join(image_sources),
                        )
                    return response, media_info, mcp.state.get("function_response")

                logger.info(
                    f"[{self.Model_ID}] MCP round {round_idx + 1}/{max_rounds}, tool_calls={len(tool_calls)}"
                )
                response_id = self._get_attr_or_key(response, "id")
                if not use_stateless_continuation and not response_id:
                    raise RuntimeError("GPT Responses API 工具调用响应缺少 response id")

                tool_outputs = []
                for tool_call in tool_calls:
                    tool_name = self._get_attr_or_key(tool_call, "name")
                    call_id = self._get_attr_or_key(tool_call, "call_id")
                    raw_arguments = self._get_attr_or_key(tool_call, "arguments", "{}")
                    if not call_id:
                        raise RuntimeError(f"GPT 工具调用缺少 call_id: {tool_name}")
                    try:
                        arguments = (
                            json.loads(raw_arguments)
                            if isinstance(raw_arguments, str)
                            else raw_arguments
                        )
                    except json.JSONDecodeError as error:
                        raise ValueError(f"GPT 工具参数不是有效 JSON：{tool_name}") from error
                    if not isinstance(arguments, dict):
                        raise ValueError(f"GPT 工具参数必须是 JSON 对象：{tool_name}")

                    serialized_res, is_error = await mcp.call_tool(tool_name, arguments)
                    tool_outputs.append({
                        "type": "function_call_output",
                        "call_id": call_id,
                        "output": serialized_res,
                    })

                serialized_output_items = self._serialize_response_output_for_input(output_items)
                stateless_input.extend(serialized_output_items)
                stateless_input.extend(tool_outputs)

                base_request_kwargs = {
                    "model": args["model"],
                    "tools": tools,
                    "tool_choice": "auto",
                }
                if instructions:
                    base_request_kwargs["instructions"] = instructions
                max_output_tokens = args.get("max_tokens")
                if max_output_tokens is not None:
                    base_request_kwargs["max_output_tokens"] = max_output_tokens

                if use_stateless_continuation:
                    request_kwargs = {
                        **base_request_kwargs,
                        "store": False,
                        "input": stateless_input,
                    }
                    response = self.client.responses.create(**request_kwargs)
                else:
                    request_kwargs = {
                        **base_request_kwargs,
                        "store": True,
                        "previous_response_id": response_id,
                        "input": tool_outputs,
                    }
                    try:
                        response = self.client.responses.create(**request_kwargs)
                    except Exception as e:
                        if not self._is_missing_previous_response_error(e):
                            raise
                        logger.warning(
                            f"[{self.Model_ID}] Responses API tool continuation failed for "
                            f"previous_response_id={response_id}, fallback to stateless input replay: {e}"
                        )
                        use_stateless_continuation = True
                        session.previous_response_id = None
                        session.remote_history_outdated = True
                        stateless_request_kwargs = {
                            **base_request_kwargs,
                            "store": False,
                            "input": stateless_input,
                        }
                        response = self.client.responses.create(**stateless_request_kwargs)

            raise RuntimeError(f"MCP 工具调用超过最大轮次（{max_rounds}）")

    def _is_missing_previous_response_error(self, error: Exception) -> bool:
        error_text = str(error).lower()
        return (
            ("previous response" in error_text or "previous_response_id" in error_text)
            and any(
                keyword in error_text
                for keyword in ("not found", "not persisted", "cannot be continued")
            )
        )

    def _serialize_response_output_for_input(self, output_items) -> list:
        serialized_items = []
        for item in output_items or []:
            serialized = self._serialize_response_output_item(item)
            if serialized is not None:
                serialized_items.append(serialized)
        return serialized_items

    def _serialize_response_output_item(self, item):
        item_type = self._get_attr_or_key(item, "type")
        if item_type == "function_call":
            call_id = self._get_attr_or_key(item, "call_id")
            name = self._get_attr_or_key(item, "name")
            raw_arguments = self._get_attr_or_key(item, "arguments", "{}")
            if not call_id or not name:
                return None
            if isinstance(raw_arguments, str):
                arguments = raw_arguments
            else:
                arguments = json.dumps(raw_arguments, ensure_ascii=False)
            return {
                "type": "function_call",
                "call_id": call_id,
                "name": name,
                "arguments": arguments,
            }

        if item_type == "message":
            role = self._get_attr_or_key(item, "role", "assistant")
            content = self._get_attr_or_key(item, "content")
            if content is None:
                return None
            if hasattr(content, "model_dump"):
                content = content.model_dump(exclude_none=True)
            elif isinstance(content, list):
                content = [
                    block.model_dump(exclude_none=True) if hasattr(block, "model_dump") else block
                    for block in content
                ]
            return {
                "type": "message",
                "role": role,
                "content": content,
            }

        if item_type == "reasoning":
            encrypted_content = self._get_attr_or_key(item, "encrypted_content")
            if not encrypted_content:
                return None
            reasoning_item = {
                "type": "reasoning",
                "encrypted_content": encrypted_content,
            }
            summary = self._get_attr_or_key(item, "summary")
            if summary is not None:
                if isinstance(summary, list):
                    reasoning_item["summary"] = [
                        entry.model_dump(exclude_none=True) if hasattr(entry, "model_dump") else entry
                        for entry in summary
                    ]
                else:
                    reasoning_item["summary"] = summary
            return reasoning_item

        return None

    def _to_response_input(self, messages: list):
        response_input = []
        for message in messages:
            role = message.get("role", "user")
            content = message.get("content", "")
            if isinstance(content, str):
                response_input.append({
                    "role": role,
                    "content": content,
                })
                continue

            if isinstance(content, list):
                if role == "assistant":
                    response_input.append(self._convert_assistant_multimodal_message(content))
                    continue
                response_input.append({
                    "role": role,
                    "content": self._normalize_response_content_blocks(content),
                })
                continue

            if isinstance(content, dict):
                response_input.append({
                    "role": role,
                    "content": self._normalize_response_content_blocks([content]),
                })
                continue

            response_input.append({
                "role": role,
                "content": str(content),
            })
        return response_input

    def _convert_assistant_multimodal_message(self, blocks):
        normalized_blocks = self._normalize_response_content_blocks(blocks)
        has_media = any(
            isinstance(block, dict) and block.get("type") in {"input_image", "input_video", "input_file"}
            for block in normalized_blocks
        )
        if has_media:
            return {
                "role": "user",
                "content": normalized_blocks,
            }

        return {
            "role": "assistant",
            "content": self._summarize_assistant_multimodal_content(blocks),
        }

    def _summarize_assistant_multimodal_content(self, blocks):
        text_parts = []
        image_count = 0
        video_count = 0
        file_count = 0

        for block in blocks:
            if not isinstance(block, dict):
                text_parts.append(str(block))
                continue

            block_type = block.get("type")
            if block_type == "text":
                text = block.get("text", "")
                if text:
                    text_parts.append(text)
            elif block_type == "image_url":
                image_count += 1
            elif block_type == "video_url":
                video_count += 1
            elif block_type == "file":
                file_count += 1

        summary_parts = []
        if image_count:
            summary_parts.append(f"[assistant injected {image_count} image]")
        if video_count:
            summary_parts.append(f"[assistant injected {video_count} video]")
        if file_count:
            summary_parts.append(f"[assistant injected {file_count} file]")
        summary_parts.extend(text_parts)
        return "\n".join(summary_parts) if summary_parts else "[assistant multimodal content]"

    def _normalize_response_content_blocks(self, blocks: list):
        normalized = []
        for block in blocks:
            if not isinstance(block, dict):
                normalized.append({"type": "input_text", "text": str(block)})
                continue

            block_type = block.get("type")
            if block_type == "text":
                normalized.append({
                    "type": "input_text",
                    "text": block.get("text", ""),
                })
            elif block_type == "image_url":
                normalized.append({
                    "type": "input_image",
                    "image_url": block.get("image_url", {}).get("url", ""),
                })
            elif block_type == "video_url":
                video_payload = block.get("video_url", {})
                video_url = video_payload.get("url", "")
                if video_url:
                    normalized.append({
                        "type": "input_video",
                        "video_url": video_url,
                        "fps": video_payload.get("fps", 1),
                    })
            elif block_type == "file":
                file_content = self._normalize_file_block(block.get("file", {}))
                if file_content:
                    normalized.append(file_content)
            else:
                normalized.append({
                    "type": "input_text",
                    "text": str(block),
                })
        return normalized

    def _consume_media_contents(self, session_id):
        image_cache = memory.USER_IMAGE_CACHE.get(session_id)
        video_cache = memory.USER_VIDEO_CACHE.get(session_id)
        file_cache = memory.USER_FILE_CACHE.get(session_id)
        quoted_image_cache = memory.USER_QUOTED_IMAGE_CACHE.get(session_id)
        quoted_file_cache = memory.USER_QUOTED_FILE_CACHE.get(session_id)

        logger.info(
            f"[{self.Model_ID}] cache summary before request, "
            f"quoted_files={len((quoted_file_cache or {}).get('files', []))}, "
            f"files={len((file_cache or {}).get('files', []))}, "
            f"quoted_images={len((quoted_image_cache or {}).get('files', []))}, "
            f"images={len((image_cache or {}).get('files', []))}, "
            f"videos={len((video_cache or {}).get('files', []))}"
        )

        media_contents = []
        if quoted_file_cache:
            quoted_file_contents = self._build_file_contents(quoted_file_cache)
            if quoted_file_contents:
                media_contents.extend(quoted_file_contents)
                logger.info(f"[{self.Model_ID}] 从引用回复文档缓存取内容, count={len(quoted_file_contents)}")
            memory.USER_QUOTED_FILE_CACHE.pop(session_id, None)
        if file_cache:
            file_contents = self._build_file_contents(file_cache)
            if file_contents:
                media_contents.extend(file_contents)
                logger.info(f"[{self.Model_ID}] 从内存文档缓存取内容, count={len(file_contents)}")
            memory.USER_FILE_CACHE.pop(session_id, None)
        if quoted_image_cache:
            quoted_image_contents = self._build_image_contents(quoted_image_cache)
            if quoted_image_contents:
                media_contents.extend(quoted_image_contents)
                logger.info(f"[{self.Model_ID}] 从引用回复图片缓存取内容, count={len(quoted_image_contents)}")
            memory.USER_QUOTED_IMAGE_CACHE.pop(session_id, None)
        if image_cache:
            image_contents = self._build_image_contents(image_cache)
            if image_contents:
                media_contents.extend(image_contents)
                logger.info(f"[{self.Model_ID}] 从内存参考图取内容, count={len(image_contents)}")
            memory.USER_IMAGE_CACHE.pop(session_id, None)
        if video_cache:
            video_contents = self._build_video_contents(video_cache)
            if video_contents:
                media_contents.extend(video_contents)
                logger.info(f"[{self.Model_ID}] 从内存参考视频取内容, count={len(video_contents)}")
            memory.USER_VIDEO_CACHE.pop(session_id, None)
        return media_contents

    def _build_image_contents(self, image_cache):
        if not image_cache:
            return []

        contents = []
        image_paths = image_cache.get("path", [])
        image_files = image_cache.get("files", [])
        for image_path, image_file in zip(image_paths, image_files):
            data_url = self._encode_image_file(image_path, image_file)
            if data_url:
                contents.append({
                    "type": "image_url",
                    "image_url": {"url": data_url},
                })
        return contents

    def _build_video_contents(self, video_cache):
        contents = []
        for video_file in video_cache.get("files", []):
            if not isinstance(video_file, dict):
                logger.warning(f"[{self.Model_ID}] unsupported cached video type: {type(video_file).__name__}")
                continue
            video_path = video_file.get("path")
            if not video_path:
                logger.warning(f"[{self.Model_ID}] cached video missing path")
                continue
            data_url = self._encode_video_file(video_path, video_file)
            if data_url:
                contents.append({
                    "type": "video_url",
                    "video_url": {
                        "url": data_url,
                        "fps": 1,
                    }
                })
        return contents

    def _build_file_contents(self, file_cache):
        contents = []
        for cached_file in file_cache.get("files", []):
            if not isinstance(cached_file, dict):
                logger.warning(f"[{self.Model_ID}] unsupported cached file type: {type(cached_file).__name__}")
                continue

            mime_type = cached_file.get("mime_type", "")
            file_path = cached_file.get("path", "")
            file_name = os.path.basename(file_path) if file_path else "unknown"
            file_size = os.path.getsize(file_path) if file_path and os.path.exists(file_path) else 0
            logger.info(
                f"[{self.Model_ID}] preparing file block, "
                f"name={file_name}, mime_type={mime_type}, size={file_size}"
            )

            if mime_type == "application/pdf":
                raw_data = cached_file.get("data", "")
                if raw_data:
                    contents.append({
                        "type": "file",
                        "file": {
                            "filename": file_name,
                            "mime_type": mime_type,
                            "file_data": f"data:{mime_type};base64,{raw_data}",
                        },
                    })
                continue

            if mime_type in ("application/docx", "application/doc", "application/plain", "application/txt"):
                raw_text = cached_file.get("data", "")
                if raw_text:
                    contents.append({
                        "type": "text",
                        "text": f"<document>\n{raw_text}\n</document>",
                    })
                    logger.info(
                        f"[{self.Model_ID}] document text block added, "
                        f"name={file_name}, mime_type={mime_type}, text_length={len(raw_text)}"
                    )
                continue

            logger.warning(f"[{self.Model_ID}] unsupported file mime_type: {mime_type}")
        return contents

    def _normalize_file_block(self, file_payload):
        file_id = file_payload.get("file_id")
        file_name = file_payload.get("filename", "upload.pdf")
        file_data = file_payload.get("file_data")

        normalized = {
            "type": "input_file",
        }
        if file_id:
            normalized["file_id"] = file_id
        elif file_data:
            normalized["filename"] = file_name
            normalized["file_data"] = file_data
        else:
            return None
        return normalized

    def _encode_image_file(self, image_path, image_file):
        try:
            image_type = type(image_file).__name__
            mime_type = "image/png" if image_type == "PngImageFile" else "image/jpeg"
            with open(image_path, "rb") as file:
                base64_image = base64.b64encode(file.read()).decode("utf-8")
            return f"data:{mime_type};base64,{base64_image}"
        except Exception as e:
            logger.warning(f"[{self.Model_ID}] failed to encode image {image_path}: {e}")
            return None

    def _encode_video_file(self, video_path, video_file):
        try:
            public_url = video_file.get("public_url") if isinstance(video_file, dict) else None
            if public_url:
                return public_url
            mime_type = video_file.get("mime_type") if isinstance(video_file, dict) else None
            if not mime_type:
                suffix = video_path.rsplit(".", 1)[-1].lower() if "." in video_path else "mp4"
                mime_type = f"video/{suffix}"
            with open(video_path, "rb") as file:
                base64_video = base64.b64encode(file.read()).decode("utf-8")
            return f"data:{mime_type};base64,{base64_video}"
        except Exception as e:
            logger.warning(f"[{self.Model_ID}] failed to encode video {video_path}: {e}")
            return None

    def _summarize_user_media_blocks(self, blocks):
        summary = {"text": 0, "image": 0, "video": 0, "file": 0}
        for block in blocks:
            if not isinstance(block, dict):
                summary["text"] += 1
                continue
            block_type = block.get("type")
            if block_type == "text":
                summary["text"] += 1
            elif block_type == "image_url":
                summary["image"] += 1
            elif block_type == "video_url":
                summary["video"] += 1
            elif block_type == "file":
                summary["file"] += 1
        return summary

    def _extract_response_text(self, response) -> str:
        response = self._normalize_response_payload(response)

        output_text = self._get_attr_or_key(response, "output_text", None)
        if output_text:
            return output_text

        collected = []
        for item in self._get_attr_or_key(response, "output", []) or []:
            item_type = self._get_attr_or_key(item, "type")
            if item_type != "message":
                continue

            for content in self._get_attr_or_key(item, "content", []) or []:
                text = self._extract_text_from_content(content)
                if text:
                    collected.append(text)

        if collected:
            return "".join(collected)

        if isinstance(response, dict):
            try:
                return json.dumps(response, ensure_ascii=False)
            except TypeError:
                return str(response)
        return str(response)

    def _extract_response_total_tokens(self, response) -> int:
        response = self._normalize_response_payload(response)

        usage = self._get_attr_or_key(response, "usage", None)
        total_tokens = self._get_attr_or_key(usage, "total_tokens", None)
        if total_tokens is not None:
            return total_tokens
        input_tokens = self._get_attr_or_key(usage, "input_tokens", 0) or 0
        output_tokens = self._get_attr_or_key(usage, "output_tokens", 0) or 0
        return input_tokens + output_tokens

    def _extract_response_output_tokens(self, response) -> int:
        response = self._normalize_response_payload(response)

        usage = self._get_attr_or_key(response, "usage", None)
        output_tokens = self._get_attr_or_key(usage, "output_tokens", None)
        if output_tokens is not None:
            return output_tokens
        return 0

    def _extract_text_from_content(self, content):
        content_type = self._get_attr_or_key(content, "type")
        if content_type in {"output_text", "text", "input_text"}:
            text = self._get_attr_or_key(content, "text")
            if isinstance(text, str):
                return text
            if hasattr(text, "value"):
                return getattr(text, "value", "")

        text_obj = self._get_attr_or_key(content, "text")
        if isinstance(text_obj, str):
            return text_obj
        if hasattr(text_obj, "value"):
            return getattr(text_obj, "value", "")
        return ""

    def _get_attr_or_key(self, data, name, default=None):
        if isinstance(data, dict):
            return data.get(name, default)
        return getattr(data, name, default)

    def _normalize_response_payload(self, response):
        if not isinstance(response, str):
            return response

        parsed_payload, payload_format = self._parse_response_string_payload(response)
        if parsed_payload is None:
            logger.warning(
                f"[{self.Model_ID}] upstream returned raw string payload but parsing failed, "
                f"base_url={self.base_url}, preview={response[:200]!r}"
            )
            return response

        logger.warning(
            f"[{self.Model_ID}] diagnostic upstream_string_payload "
            f"format={payload_format} base_url={self.base_url} normalized=true"
        )
        if payload_format == "sse":
            self._log_sse_proxy_diagnostics(response)
        return parsed_payload

    def _parse_response_string_payload(self, response_text: str):
        if not isinstance(response_text, str):
            return None, None

        response_text = response_text.strip()
        if not response_text:
            return None, None

        if response_text.startswith("event:"):
            return self._parse_sse_response_payload(response_text), "sse"

        try:
            return json.loads(response_text), "json"
        except json.JSONDecodeError:
            return None, None

    def _parse_sse_response_payload(self, response_text: str):
        if not isinstance(response_text, str):
            return None

        response_text = response_text.strip()
        if not response_text:
            return None

        final_message_text = ""
        completed_response = None
        event_types = []

        for raw_block in response_text.split("\n\n"):
            block = raw_block.strip()
            if not block:
                continue

            data_lines = []
            for line in block.splitlines():
                if line.startswith("data:"):
                    data_lines.append(line[len("data:"):].strip())

            if not data_lines:
                continue

            data_str = "\n".join(data_lines)
            if data_str == "[DONE]":
                continue

            try:
                payload = json.loads(data_str)
            except json.JSONDecodeError:
                logger.warning(f"[{self.Model_ID}] failed to parse SSE data block")
                continue

            event_type = payload.get("type")
            if event_type:
                event_types.append(event_type)
            if event_type == "response.output_text.done":
                final_message_text = payload.get("text", final_message_text)
            elif event_type == "response.completed":
                completed_response = payload.get("response")

        if isinstance(completed_response, dict):
            if final_message_text:
                completed_response["output_text"] = final_message_text
            logger.info(
                f"[{self.Model_ID}] parsed SSE response successfully, "
                f"event_count={len(event_types)}, completed=true, has_output_text={bool(final_message_text)}"
            )
            return completed_response

        if final_message_text:
            logger.info(
                f"[{self.Model_ID}] parsed SSE response partially, "
                f"event_count={len(event_types)}, completed=false, has_output_text=true"
            )
            return {"output_text": final_message_text}
        logger.warning(
            f"[{self.Model_ID}] parsed SSE response but no completed payload or final text found, "
            f"event_count={len(event_types)}"
        )
        return None

    def _log_sse_proxy_diagnostics(self, response_text: str):
        preview_lines = []
        for line in response_text.splitlines():
            stripped = line.strip()
            if stripped:
                preview_lines.append(stripped)
            if len(preview_lines) >= 4:
                break

        preview = " | ".join(preview_lines)[:300]
        logger.warning(
            f"[{self.Model_ID}] diagnostic sse_proxy_mismatch base_url={self.base_url} "
            f"stream=false issue='upstream returned SSE text instead of final JSON payload' "
            f"check='proxy forced streaming or forwarded raw text/event-stream' preview={preview!r}"
        )
