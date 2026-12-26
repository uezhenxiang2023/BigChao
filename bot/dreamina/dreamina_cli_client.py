# encoding:utf-8
"""Safe subprocess adapter for the supported Dreamina Canvas CLI."""

import asyncio
import json
import os
import shutil
import subprocess
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from config import conf


@dataclass
class DreaminaCliResult:
    payload: Dict[str, Any]
    returncode: int = 0

    @property
    def is_error(self) -> bool:
        return self.returncode != 0 or self.payload.get("ok") is False

    @property
    def structured_content(self) -> Dict[str, Any]:
        return self.payload

    @property
    def content(self) -> List[Dict[str, str]]:
        return [{"type": "text", "text": json.dumps(self.payload, ensure_ascii=False)}]


class DreaminaCliClient:
    """Run only explicit CLI argument vectors; never invoke a shell."""

    def __init__(self):
        configured_path = str(conf().get("dreamina_cli_path") or os.environ.get("DREAMINA_CANVAS_BIN") or "dreamina-canvas")
        resolved_path = shutil.which(configured_path)
        if not resolved_path and os.path.isfile(configured_path):
            resolved_path = os.path.abspath(configured_path)
        self.binary = resolved_path
        self.profile = str(conf().get("dreamina_cli_profile") or os.environ.get("DREAMINA_CANVAS_PROFILE") or "default")
        self.region = str(conf().get("dreamina_cli_region") or os.environ.get("DREAMINA_CANVAS_REGION") or "cn")
        self.command_timeout = float(conf().get("dreamina_cli_command_timeout", 120))

    def is_installed(self) -> bool:
        return bool(self.binary)

    def _argv(self, command: List[str]) -> List[str]:
        if not self.binary:
            raise FileNotFoundError("dreamina-canvas CLI is not installed or not on the application PATH")
        return [
            self.binary,
            *command,
            "--profile", self.profile,
            "--region", self.region,
            "--non-interactive",
            "--format", "json",
        ]

    @staticmethod
    def _decode(stdout: str, stderr: str, returncode: int) -> DreaminaCliResult:
        output = (stdout or "").strip()
        try:
            payload = json.loads(output)
            if not isinstance(payload, dict):
                payload = {"ok": False, "error": {"message": "CLI returned a non-object JSON response"}}
        except (TypeError, json.JSONDecodeError):
            message = output or (stderr or "").strip() or "CLI returned no JSON response"
            payload = {"ok": False, "error": {"message": message[:4000]}}
        return DreaminaCliResult(payload=payload, returncode=returncode)

    async def run(self, command: List[str], timeout: Optional[float] = None) -> DreaminaCliResult:
        argv = self._argv(command)
        process = await asyncio.create_subprocess_exec(
            *argv,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            stdout, stderr = await asyncio.wait_for(
                process.communicate(), timeout=timeout or self.command_timeout
            )
        except asyncio.TimeoutError:
            process.kill()
            stdout, stderr = await process.communicate()
            result = self._decode(stdout.decode("utf-8", "replace"), stderr.decode("utf-8", "replace"), 20)
            if not isinstance(result.payload.get("error"), dict):
                result.payload["error"] = {}
            result.payload["error"].setdefault("message", "CLI command timed out; check the original operation before retrying")
            return result
        return self._decode(stdout.decode("utf-8", "replace"), stderr.decode("utf-8", "replace"), process.returncode or 0)

    def run_sync(self, command: List[str], timeout: Optional[float] = None) -> DreaminaCliResult:
        argv = self._argv(command)
        try:
            completed = subprocess.run(
                argv,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout or self.command_timeout,
                check=False,
            )
            return self._decode(completed.stdout, completed.stderr, completed.returncode)
        except subprocess.TimeoutExpired as error:
            stdout = error.stdout.decode("utf-8", "replace") if isinstance(error.stdout, bytes) else (error.stdout or "")
            stderr = error.stderr.decode("utf-8", "replace") if isinstance(error.stderr, bytes) else (error.stderr or "")
            result = self._decode(stdout, stderr, 20)
            if not isinstance(result.payload.get("error"), dict):
                result.payload["error"] = {}
            result.payload["error"].setdefault("message", "CLI command timed out; check the original operation before retrying")
            return result

    def auth_account(self) -> DreaminaCliResult:
        return self.run_sync(["auth", "account"], timeout=30)

    def auth_login(self) -> DreaminaCliResult:
        return self.run_sync(["auth", "login", "--no-browser"], timeout=30)

    def auth_wait(self, device_code: str, timeout: str = "5m") -> DreaminaCliResult:
        return self.run_sync(
            ["auth", "wait", "--device-code", device_code, "--timeout", timeout],
            timeout=330,
        )


def find_value(value: Any, names: set) -> Optional[Any]:
    """Find a named value in CLI JSON envelopes without assuming one release shape."""
    if isinstance(value, dict):
        for key, item in value.items():
            if key in names and item not in (None, ""):
                return item
        for item in value.values():
            found = find_value(item, names)
            if found not in (None, ""):
                return found
    elif isinstance(value, list):
        for item in value:
            found = find_value(item, names)
            if found not in (None, ""):
                return found
    return None


def invocation_id(payload: Dict[str, Any]) -> Optional[str]:
    return find_value(payload.get("meta", {}), {"invocationId", "invocation_id"})


def safe_error_message(payload: Dict[str, Any]) -> str:
    error = payload.get("error") if isinstance(payload, dict) else None
    if not isinstance(error, dict):
        return "即梦 CLI 未返回可识别的错误信息。"
    parts = []
    if error.get("code") is not None:
        parts.append(f"错误码 {error['code']}")
    if error.get("message"):
        parts.append(str(error["message"]))
    diagnostics = error.get("diagnostics") or []
    for diagnostic in diagnostics:
        if isinstance(diagnostic, dict) and diagnostic.get("detail"):
            parts.append(str(diagnostic["detail"]))
    call_id = invocation_id(payload)
    if call_id:
        parts.append(f"排查编号 {call_id}")
    return "；".join(parts) or "即梦 CLI 调用失败。"


def extract_challenge(payload: Dict[str, Any]) -> Dict[str, Optional[str]]:
    challenge = payload.get("data", {}).get("challenge", {}) if isinstance(payload.get("data"), dict) else {}
    if not isinstance(challenge, dict):
        challenge = {}
    auth_url = find_value(challenge, {"authorizationUrl", "authorizationURL", "verificationUrl", "verificationUri", "url"})
    device_code = find_value(challenge, {"deviceCode", "device_code"})
    user_code = find_value(challenge, {"userCode", "user_code"})
    return {
        "authorization_url": str(auth_url) if auth_url else None,
        "device_code": str(device_code) if device_code else None,
        "user_code": str(user_code) if user_code else None,
    }

