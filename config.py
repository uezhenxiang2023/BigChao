# encoding:utf-8

import json
import logging
import os
import pickle
from copy import deepcopy

from common.log import logger

# 将所有可用的配置项写在字典里, 请使用小写字母
# 此处的配置值无实际意义，程序不会读取此处的配置，仅用于提示格式，请将配置加入到config.json中
available_setting = {
    # openai api配置
    "openai_api_key": "",  # openai api key
    # openai apibase，当use_azure_chatgpt为true时，需要设置对应的api base
    "openai_api_base": "https://api.openai.com/v1",
    "proxy": "",  # openai使用的代理
    "openai_use_responses_api": False,  # ChatGPT 文本理解是否切换到 Responses API
    # chatgpt模型， 当use_azure_chatgpt为true时，其名称为Azure上model deployment名称
    "model": "gpt-3.5-turbo",  # 还支持 gpt-4, gpt-4-turbo, wenxin, xunfei, qwen, openAIAssistant
    "use_azure_chatgpt": False,  # 是否使用azure的chatgpt
    "azure_deployment_id": "",  # azure 模型部署名称
    "azure_api_version": "",  # azure api版本
    # Bot触发配置
    "single_chat_prefix": ["bot", "@bot"],  # 私聊时文本需要包含该前缀才能触发机器人回复
    "single_chat_reply_prefix": "[bot] ",  # 私聊时自动回复的前缀，用于区分真人
    "single_chat_reply_suffix": "",  # 私聊时自动回复的后缀，\n 可以换行
    "group_chat_prefix": ["@bot"],  # 群聊时包含该前缀则会触发机器人回复
    "group_chat_reply_prefix": "",  # 群聊时自动回复的前缀
    "group_chat_reply_suffix": "",  # 群聊时自动回复的后缀，\n 可以换行
    "group_chat_keyword": [],  # 群聊时包含该关键词则会触发机器人回复
    "group_at_off": False,  # 是否关闭群聊时@bot的触发
    "group_name_white_list": ["ChatGPT测试群", "ChatGPT测试群2"],  # 开启自动回复的群名称列表
    "group_name_keyword_white_list": [],  # 开启自动回复的群名称关键词列表
    "group_chat_in_one_session": ["ChatGPT测试群"],  # 支持会话上下文共享的群名称
    "nick_name_black_list": [],  # 用户昵称黑名单
    "group_welcome_msg": "",  # 配置新人进群固定欢迎语，不配置则使用随机风格欢迎 
    "trigger_by_self": False,  # 是否允许机器人触发
    "text_to_image": "dall-e-2",  # 图片生成模型，可选 dall-e-2, dall-e-3，gemini-2.0-flash-preview-image-generation, gemini-2.5-flash-image-preview
    "image_proxy": True,  # 是否需要图片代理，国内访问LinkAI时需要
    "image_create_prefix": ["画", "看", "找"],  # 开启图片回复的前缀
    "video_create_prefix": ["//"], # 开启视频回复的前缀
    "concurrency_in_session": 1,  # 同一会话最多有多少条消息在处理中，大于1可能乱序
    "image_create_size": "256x256",  # 图片大小,可选有 1k、2k、4k(seedream4.5不支持1k,seedream5仅支持2k和3k)
    "image_mode": "Generation", # 图片生成模式，可选 Generation、Editing
    "image_aspect_ratio":"16:9", # 图片长宽比例，可选有16:9、9:16、1:1、4:3、3:4、3:2、2:3、21:9、auto
    "image_create_quality": "low",  # GPT Image 质量档位，可选 low、medium、high、auto
    "text_to_video": "doubao-seedance-1-0-pro-250528", # 视频编辑模型
    "video_mode": "FirstLast", # 视频生成模式，可选 FirstLast、Reference
    "duration_seconds": 4, # 视频默认时长
    "video_resolution": "720p", # 视频默认分辨率
    "watermark": True, # 图片/视频 模型生成内容是否带水印
    "group_chat_exit_group": False, 
    # chatgpt会话参数
    "expires_in_seconds": 3600,  # 无操作会话的过期时间
    # 人格描述
    "character_desc": "你是ChatGPT, 一个由OpenAI训练的大型语言模型, 你旨在回答并解决人们的任何问题，并且可以使用多种语言与人交流。",
    "conversation_max_tokens": 1000,  # 支持上下文记忆的最多字符数
    # chatgpt限流配置
    "rate_limit_chatgpt": 20,  # chatgpt的调用频率限制
    "rate_limit_dalle": 50,  # openai dalle的调用频率限制
    # chatgpt api参数 参考https://platform.openai.com/docs/api-reference/chat/create
    "temperature": 0.9,
    "top_p": 1,
    "frequency_penalty": 0,
    "presence_penalty": 0,
    "request_timeout": 180,  # chatgpt请求超时时间，openai接口默认设置为600，对于难问题一般需要较长时间
    "timeout": 120,  # chatgpt重试超时时间，在这个时间内，将会自动重试
    # Baidu 文心一言参数
    "baidu_wenxin_model": "eb-instant",  # 默认使用ERNIE-Bot-turbo模型
    "baidu_wenxin_api_key": "",  # Baidu api key
    "baidu_wenxin_secret_key": "",  # Baidu secret key
    # 讯飞星火API
    "xunfei_app_id": "",  # 讯飞应用ID
    "xunfei_api_key": "",  # 讯飞 API key
    "xunfei_api_secret": "",  # 讯飞 API secret
    # claude 配置
    "anthropic_api_key": "",
    "anthropic_base_url": "",
    "anthropic_api_cookie": "",
    "anthropic_uuid": "",
    "anthropic_timeout": 300,  # Claude API 总请求超时时间（秒）
    "anthropic_connect_timeout": 15,  # Claude API 建立连接/握手超时时间（秒）
    "claude_max_tokens": 8192,  # Claude 模型单次回复/工具调用最大生成输出 Token 数
    # Blender MCP（通过 Bot 调用本地 stdio Server）
    "blender_mcp_enabled": False,  # 是否启用 Blender MCP
    "blender_mcp_command": "",  # MCP 服务启动程序的绝对路径
    "blender_mcp_args": "",  # MCP 服务启动参数列表
    "blender_mcp_cwd": "",  # MCP 服务工作目录
    "blender_mcp_max_tool_rounds": "",  # 单条消息内允许的最大工具调用轮数
    "blender_mcp_lock_timeout": "",  # 等待 Blender 独占锁的超时秒数
    # 公共 MCP 配置
    "mcp_tool_retries": 3,  # MCP 工具调用重试次数
    "mcp_max_result_chars": 40000,  # 单次 MCP 工具结果最大字符截断限制
    # 可灵 MCP（通过 Streamable HTTP 调用官方 https://klingai.com/mcp 服务）
    "kling_mcp_enabled": False,
    "kling_mcp_server_url": "https://klingai.com/mcp",
    "kling_mcp_redirect_port": 3344,
    "kling_mcp_max_tool_rounds": 20,
    # 即梦画布 CLI（由 SeedDream / SeedDance 飞书菜单按用户启用）
    "dreamina_cli_path": "",
    "dreamina_cli_profile": "default",
    "dreamina_cli_region": "cn",
    "dreamina_cli_command_timeout": 120,
    "dreamina_cli_wait_timeout": 620,
    # Unreal Engine MCP（连接本机 Unreal 编辑器内置的 Streamable HTTP 服务，编辑器需先启动）
    "unreal_mcp_enabled": False,
    "unreal_mcp_url": "http://127.0.0.1:8000/mcp",
    "unreal_mcp_allowed_users": [],  # 允许使用 Unreal 的 session_id 列表；留空表示不限制
    "unreal_mcp_max_tool_rounds": 50,  # 单条消息内最多工具调用轮数
    "unreal_mcp_max_result_chars": 40000,  # 单次工具结果回传给模型的最大字符数（list_toolsets 完整输出约 3 万）
    "unreal_mcp_lock_timeout": 120,  # 等待其他会话释放 Unreal 的最长秒数
    "unreal_mcp_busy_retries": 3,  # 编辑器忙（如编译着色器）时的自动重试次数
    # Script Breakdown MCP（剧本拆解与标准化排版 FastMCP 本地服务）
    "script_breakdown_mcp_enabled": False,
    "script_breakdown_mcp_dir": "/Users/fu/work/MCP/script_breakdown_mcp",  # FastMCP 服务根目录
    "script_breakdown_output_dir": "",  # 生成 .docx 剧本文件的输出目录，为空时默认 ~/Documents/Script_Breakdown
    "script_breakdown_mcp_command": "uv",
    "script_breakdown_mcp_args": [],
    "script_breakdown_mcp_cwd": "",
    "script_breakdown_mcp_max_tool_rounds": 15,
    "script_breakdown_mcp_lock_timeout": 60,
    # 通义千问API, 获取方式查看文档 https://help.aliyun.com/document_detail/2587494.html
    "qwen_access_key_id": "",
    "qwen_access_key_secret": "",
    "qwen_agent_key": "",
    "qwen_app_id": "",
    "qwen_node_id": "",  # 流程编排模型用到的id，如果没有用到qwen_node_id，请务必保持为空字符串
    # Google Gemini Api Key
    "gemini_api_key": "", # Free tier
    "gemini_api_key_paid": "", # Paid tier 
    "gemini_use_interactions_api": False,  # 是否使用 Google Gemini Interactions API 
    # Volcengine ARK 配置
    "ark_api_key": "",
    "ark_use_responses_api": False,  # Ark 文本/图片/视频理解及工具调用是否使用 Responses API
    "ark_video_input_mode": "base64",  # Ark 视频理解输入方式，支持：base64、public_url
    "thinking": "", # "disabled",不使用深度思考能力; "enabled",使用深度思考能力; "auto",模型自行判断是否使用深度思考能力
    # xAI Grok 配置
    "grok_api_key": "",
    "grok_base_url": "https://api.x.ai/v1",
    # Luma Agents 配置
    "luma_agents_api_key": "",
    # wework的通用配置
    "wework_smart": True,  # 配置wework是否使用已登录的企业微信，False为多开
    # 语音设置
    "speech_recognition": True,  # 是否开启语音识别
    "group_speech_recognition": False,  # 是否开启群组语音识别
    "voice_reply_voice": False,  # 是否使用语音回复语音，需要设置对应语音合成引擎的api key
    "always_reply_voice": False,  # 是否一直使用语音回复
    "voice_to_text": "openai",  # 语音识别引擎，支持openai,baidu,google,azure
    "voice_to_text_model": "whisper-1",
    "text_to_voice": "openai",  # 语音合成引擎，支持openai,baidu,google,pytts(offline),azure,elevenlabs
    "text_to_voice_model": "tts-1",
    "tts_voice_id": "alloy",
    # baidu 语音api配置， 使用百度语音识别和语音合成时需要
    "baidu_app_id": "",
    "baidu_api_key": "",
    "baidu_secret_key": "",
    # 1536普通话(支持简单的英文识别) 1737英语 1637粤语 1837四川话 1936普通话远场
    "baidu_dev_pid": "1536",
    # azure 语音api配置， 使用azure语音识别和语音合成时需要
    "azure_voice_api_key": "",
    "azure_voice_region": "japaneast",
    # elevenlabs 语音api配置
    "xi_api_key": "",    #获取ap的方法可以参考https://docs.elevenlabs.io/api-reference/quick-start/authentication
    "xi_voice_id": "",   #ElevenLabs提供了9种英式、美式等英语发音id，分别是“Adam/Antoni/Arnold/Bella/Domi/Elli/Josh/Rachel/Sam”
    # 图像模型设置
    "image_recognition": False, # 是否开启图片识别
    # 服务时间限制，目前支持itchat
    "chat_time_module": False,  # 是否开启服务时间限制
    "chat_start_time": "00:00",  # 服务开始时间
    "chat_stop_time": "24:00",  # 服务结束时间
    # 翻译api
    "translate": "baidu",  # 翻译api，支持baidu
    # baidu翻译api的配置
    "baidu_translate_app_id": "",  # 百度翻译api的appid
    "baidu_translate_app_key": "",  # 百度翻译api的秘钥
    # itchat的配置
    "hot_reload": False,  # 是否开启热重载
    # wechaty的配置
    "wechaty_puppet_service_token": "",  # wechaty的token
    # WeChat config
    "weixin_token": "",  # bot_token obtained after WeChat login; leave empty to auto scan-login on startup
    "weixin_base_url": "https://ilinkai.weixin.qq.com",  # Weixin ilink API base URL
    "weixin_cdn_base_url": "https://novac2c.cdn.weixin.qq.com/c2c",  # CDN base URL
    "weixin_credentials_path": "~/.weixin_cow_credentials.json",  # credentials file path
    # wechatmp的配置
    "wechatmp_token": "",  # 微信公众平台的Token
    "wechatmp_port": 8080,  # 微信公众平台的端口,需要端口转发到80或443
    "wechatmp_app_id": "",  # 微信公众平台的appID
    "wechatmp_app_secret": "",  # 微信公众平台的appsecret
    "wechatmp_aes_key": "",  # 微信公众平台的EncodingAESKey，加密模式需要
    # wechatcom的通用配置
    "wechatcom_corp_id": "",  # 企业微信公司的corpID
    # wechatcomapp的配置
    "wechatcomapp_token": "",  # 企业微信app的token
    "wechatcomapp_port": 9898,  # 企业微信app的服务端口,不需要端口转发
    "wechatcomapp_secret": "",  # 企业微信app的secret
    "wechatcomapp_agent_id": "",  # 企业微信app的agent_id
    "wechatcomapp_aes_key": "",  # 企业微信app的aes_key

    # 飞书配置
    "feishu_port": 80,  # 飞书bot监听端口
    "feishu_app_id": "",  # 飞书机器人应用APP Id
    "feishu_app_secret": "",  # 飞书机器人APP secret
    "feishu_encrypt_key": "",  # 飞书加密密钥
    "feishu_verify_token": "",  # 飞书 verification token
    "feishu_bot_name": "",  # 飞书机器人的名字
    "feishu_websocket": False,  # 是否使用websocket长链接接收飞书事件
    "feishu_webhook_port": 7777, # 本地回调服务器端口
    "ngrok_enabled": True,  # 自动启动 ngrok 隧道
    "ngrok_domain": "",  # 可选；ngrok 域名，同时作为 Feishu 和媒体公网地址
    "feishu_event_dedupe_seconds": 60 * 60 * 24,  # 飞书事件去重缓存时间，避免平台重投导致重复处理
    "feishu_event_max_age_seconds": 60 * 10,  # 飞书消息事件最大允许延迟，超过则视为旧重试丢弃
    "media_public_base_url": "",  # 用于对外暴露 tmp 媒体文件的公网根地址，如 https://bot.example.com
    "media_store_provider": "local",  # 媒体对外访问方式，支持：local、tos
    "tos_access_key": "",  # 火山引擎 TOS Access Key
    "tos_secret_key": "",  # 火山引擎 TOS Secret Key
    "tos_endpoint": "",  # 火山引擎 TOS Endpoint
    "tos_region": "",  # 火山引擎 TOS Region
    "tos_bucket": "",  # 火山引擎 TOS Bucket
    "tos_public_base_url": "",  # TOS 对外访问域名，如 https://bucket.tos-cn-beijing.volces.com
    "tos_prefix": "bigchao/tmp_media/",  # TOS 对象前缀

    # 钉钉配置
    "dingtalk_client_id": "",  # 钉钉机器人Client ID 
    "dingtalk_client_secret": "",  # 钉钉机器人Client Secret 
    
    # chatgpt指令自定义触发词
    "clear_memory_commands": ["#清除记忆"],  # 重置会话指令，必须以#开头
    # channel配置
    "channel_type": "wx",  # 通道类型，支持：{wx,wxy,terminal,wechatmp,wechatmp_service,wechatcom_app}
    "subscribe_msg": "",  # 订阅消息, 支持: wechatmp, wechatmp_service, wechatcom_app
    "debug": False,  # 是否开启debug模式，开启后会打印更多日志
    "appdata_dir": "",  # 数据目录
    # 插件配置
    "plugin_trigger_prefix": "$",  # 规范插件提供聊天相关指令的前缀，建议不要和管理员指令前缀"#"冲突
    # 是否使用全局插件配置
    "use_global_plugin_config": False,
    # 知识库平台配置
    "use_linkai": False,
    "linkai_api_key": "",
    "linkai_app_code": "",
    "linkai_api_base": "https://api.link-ai.chat",  # linkAI服务地址，若国内无法访问或延迟较高可改为 https://api.link-ai.tech

    "OpenAI_RAG": False, # Freedom of Retrieval Augmented Generation
    "OpenAI_Assistant_ID": "" ,# Assistant ID in openai platform
    "OpenAI_Vector_Stores_ID": "" ,# Vector Stores in openai API

    # web channel配置
    "web_port": 9899,  # web channel的端口

    # telegram channel配置
    "telegram_bot_token": "",  # telegram bot token
    "telegram_proxy_url": "",  # telegram bot proxy url
    "stream": False,           # 是否启用流式响应，目前支持 claude bot + telegram 通道

    # 可灵API配置
    "kling_access_key": "", # 身份密钥
    "kling_secret_key": "",  # 授权密钥

    # 视频生成时是否同时生成声音
    "video_sound": "off",  # on/off
}


class Config(dict):
    def __init__(self, d=None):
        super().__init__()
        if d is None:
            d = {}
        for k, v in d.items():
            self[k] = v
        # user_datas: 用户数据，key为用户名，value为用户数据，也是dict
        self.user_datas = {}

    def __getitem__(self, key):
        if key not in available_setting:
            raise Exception("key {} not in available_setting".format(key))
        return super().__getitem__(key)

    def __setitem__(self, key, value):
        if key not in available_setting:
            raise Exception("key {} not in available_setting".format(key))
        return super().__setitem__(key, value)

    def get(self, key, default=None):
        try:
            return self[key]
        except KeyError as e:
            return default
        except Exception as e:
            raise e

    # Make sure to return a dictionary to ensure atomic
    def get_user_data(self, user) -> dict:
        if self.user_datas.get(user) is None:
            self.user_datas[user] = {}
        return self.user_datas[user]

    def load_user_datas(self):
        try:
            with open(os.path.join(get_appdata_dir(), "user_datas.pkl"), "rb") as f:
                self.user_datas = pickle.load(f)
                logger.info("[Config] User datas loaded.")
        except FileNotFoundError as e:
            logger.info("[Config] User datas file not found, ignore.")
        except Exception as e:
            logger.info("[Config] User datas error: {}".format(e))
            self.user_datas = {}

    def save_user_datas(self):
        try:
            with open(os.path.join(get_appdata_dir(), "user_datas.pkl"), "wb") as f:
                pickle.dump(self.user_datas, f)
                logger.info("[Config] User datas saved.")
        except Exception as e:
            logger.info("[Config] User datas error: {}".format(e))


config = Config()


_SENSITIVE_KEYWORDS = (
    "key",
    "secret",
    "token",
    "password",
    "cookie",
    "credential",
)


def _is_sensitive_config_key(key):
    lowered = str(key).lower()
    return any(keyword in lowered for keyword in _SENSITIVE_KEYWORDS)


def _mask_sensitive_value(value):
    if value is None:
        return None
    text = str(value)
    if not text:
        return text
    if len(text) <= 8:
        return "*" * len(text)
    return f"{text[:4]}***{text[-4:]}"


def _sanitize_config_for_log(value):
    if isinstance(value, dict):
        sanitized = {}
        for key, item in value.items():
            if _is_sensitive_config_key(key):
                sanitized[key] = _mask_sensitive_value(item)
            else:
                sanitized[key] = _sanitize_config_for_log(item)
        return sanitized
    if isinstance(value, list):
        return [_sanitize_config_for_log(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_sanitize_config_for_log(item) for item in value)
    return value


def load_config():
    global config
    config_path = "./config.json"
    if not os.path.exists(config_path):
        logger.info("配置文件不存在，将使用config-template.json模板")
        config_path = "./config-template.json"

    config_str = read_file(config_path)
    logger.debug("[INIT] config str: {}".format(config_str))

    # 将json字符串反序列化为dict类型
    config = Config(json.loads(config_str))

    # Fill missing config values with environment variables.
    # config.json has higher priority; environment variables are only used as fallback.
    for name, value in os.environ.items():
        name = name.lower()
        if name in available_setting:
            if name in config and config.get(name) not in (None, ""):
                continue
            display_value = _mask_sensitive_value(value) if _is_sensitive_config_key(name) else value
            logger.info("[INIT] fallback config by environ args: {}={}".format(name, display_value))
            try:
                config[name] = eval(value)
            except:
                if value == "false":
                    config[name] = False
                elif value == "true":
                    config[name] = True
                else:
                    config[name] = value

    if config.get("debug", False):
        logger.setLevel(logging.DEBUG)
        logger.debug("[INIT] set log level to DEBUG")

    logger.info("[INIT] load config: {}".format(_sanitize_config_for_log(deepcopy(config))))

    config.load_user_datas()


def get_root():
    return os.path.dirname(os.path.abspath(__file__))


def read_file(path):
    with open(path, mode="r", encoding="utf-8") as f:
        return f.read()


def conf():
    return config


def get_appdata_dir():
    data_path = os.path.join(get_root(), conf().get("appdata_dir", ""))
    if not os.path.exists(data_path):
        logger.info("[INIT] data path not exists, create it: {}".format(data_path))
        os.makedirs(data_path)
    return data_path


def subscribe_msg():
    trigger_prefix = conf().get("single_chat_prefix", [""])[0]
    msg = conf().get("subscribe_msg", "")
    return msg.format(trigger_prefix=trigger_prefix)


# global plugin config
plugin_config = {}


def write_plugin_config(pconf: dict):
    """
    写入插件全局配置
    :param pconf: 全量插件配置
    """
    global plugin_config
    for k in pconf:
        plugin_config[k.lower()] = pconf[k]


def pconf(plugin_name: str) -> dict:
    """
    根据插件名称获取配置
    :param plugin_name: 插件名称
    :return: 该插件的配置项
    """
    return plugin_config.get(plugin_name.lower())


# 全局配置，用于存放全局生效的状态
global_config = {
    "admin_users": []
}
