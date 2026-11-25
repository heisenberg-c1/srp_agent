"""认证层单测（06 章）：匿名令牌签发 / 验签 / 伪造身份失效。

覆盖三类验收：
① **可用**：`POST /auth/anonymous` 换到的 token 能直接访问受保护接口，`/auth/me`
   回显的 `sub` 与签发时一致；
② **不可伪造**：缺 token / 签名错 / 过期 / `alg=none` / 缺 `exp` / `typ` 不符 → 401，
   且错误码可区分（前端据此决定「重新换发」还是「直接报错」）；
③ **身份只认 token**：即使同时带上 `X-User-Id: victim`，归属也只看 token 的 `sub`
   —— 这是上一版 IDOR 漏洞的回归测试，翻红即代表漏洞复活。
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

import jwt
import pytest
from httpx import ASGITransport, AsyncClient
from pydantic import SecretStr

from app.security import create_access_token, ensure_jwt_configured
from tests.conftest import bearer_headers

# 测试密钥：≥32 字节，避免 PyJWT 的 InsecureKeyLengthWarning（与被测逻辑无关）。
_TEST_SECRET = "test-secret-" + "x" * 32

SESSIONS_URL = "/api/v1/sessions"
ANON_URL = "/api/v1/auth/anonymous"
ME_URL = "/api/v1/auth/me"


async def _client(app: Any) -> AsyncClient:
    return AsyncClient(transport=ASGITransport(app=app), base_url="http://test")


def _exp(seconds: int = 60) -> int:
    return int((datetime.now(UTC) + timedelta(seconds=seconds)).timestamp())


# —— ① 签发与可用性 ——


async def test_anonymous_token_is_usable(api_app_factory: Any) -> None:
    """匿名令牌能直接访问受保护接口，且 `sub` 是服务端发号的 `anon_` 身份。"""
    app, runtime = await api_app_factory([])
    try:
        async with await _client(app) as client:
            issued = await client.post(ANON_URL)
            assert issued.status_code == 201
            body = issued.json()
            resp = await client.get(
                SESSIONS_URL, headers={"Authorization": f"Bearer {body['access_token']}"}
            )
        assert resp.status_code == 200
        assert body["user_id"].startswith("anon_")
    finally:
        await runtime.aclose()


async def test_anonymous_token_response_shape(api_app_factory: Any) -> None:
    """响应契约：ok / access_token / token_type / expires_in / user_id 五件套齐全。"""
    app, runtime = await api_app_factory([])
    try:
        async with await _client(app) as client:
            body = (await client.post(ANON_URL)).json()
    finally:
        await runtime.aclose()
    assert body["ok"] is True
    assert body["token_type"] == "bearer"
    assert body["access_token"]
    assert body["expires_in"] > 0
    # `anon_` + uuid4().hex：不含点号，满足 SessionManager._validate_label 的约束。
    assert body["user_id"].startswith("anon_")
    assert "." not in body["user_id"]


async def test_me_echoes_token_subject(api_app_factory: Any) -> None:
    """GET /auth/me：回显验签后的 user_id（前端启动自检的唯一依据）。"""
    app, runtime = await api_app_factory([])
    try:
        async with await _client(app) as client:
            resp = await client.get(ME_URL, headers=bearer_headers("alice"))
        assert resp.status_code == 200
        assert resp.json() == {"ok": True, "user_id": "alice"}
    finally:
        await runtime.aclose()


# —— ② 不可伪造 ——


async def test_missing_token_401(api_app_factory: Any) -> None:
    """不带 Authorization → 401 auth.identity_required。"""
    app, runtime = await api_app_factory([])
    try:
        async with await _client(app) as client:
            resp = await client.get(SESSIONS_URL)
        assert resp.status_code == 401
        assert resp.json()["error"]["code"] == "auth.identity_required"
    finally:
        await runtime.aclose()


async def test_invalid_signature_401(api_app_factory: Any) -> None:
    """签名被改动（末尾加一个字符）→ 401 auth.token_invalid。"""
    token = bearer_headers("alice")["Authorization"].removeprefix("Bearer ")
    app, runtime = await api_app_factory([])
    try:
        async with await _client(app) as client:
            resp = await client.get(
                SESSIONS_URL, headers={"Authorization": f"Bearer {token}x"}
            )
        assert resp.status_code == 401
        assert resp.json()["error"]["code"] == "auth.token_invalid"
    finally:
        await runtime.aclose()


async def test_expired_token_401(api_app_factory: Any) -> None:
    """过期 token → 401 auth.token_expired（前端据此自动换发）。"""
    token, _ = create_access_token("alice", ttl_minutes=-1)
    app, runtime = await api_app_factory([])
    try:
        async with await _client(app) as client:
            resp = await client.get(SESSIONS_URL, headers={"Authorization": f"Bearer {token}"})
        assert resp.status_code == 401
        assert resp.json()["error"]["code"] == "auth.token_expired"
    finally:
        await runtime.aclose()


async def test_algorithm_none_rejected(api_app_factory: Any) -> None:
    """`alg=none` 的无签名 token 必须被拒（验签端显式声明 algorithms 的意义）。"""
    unsigned = jwt.encode({"sub": "victim", "exp": _exp()}, "", algorithm="none")
    app, runtime = await api_app_factory([])
    try:
        async with await _client(app) as client:
            resp = await client.get(
                SESSIONS_URL, headers={"Authorization": f"Bearer {unsigned}"}
            )
        assert resp.status_code == 401
        assert resp.json()["error"]["code"] == "auth.token_invalid"
    finally:
        await runtime.aclose()


async def test_missing_exp_rejected(monkeypatch: pytest.MonkeyPatch, api_app_factory: Any) -> None:
    """缺 `exp` 的 token 视为永久凭据 → 401（`options={"require": [...]}` 的作用）。"""
    monkeypatch.setattr("app.security._secret", lambda: _TEST_SECRET)
    no_exp = jwt.encode({"sub": "alice"}, _TEST_SECRET, algorithm="HS256")
    app, runtime = await api_app_factory([])
    try:
        async with await _client(app) as client:
            resp = await client.get(SESSIONS_URL, headers={"Authorization": f"Bearer {no_exp}"})
        assert resp.status_code == 401
        assert resp.json()["error"]["code"] == "auth.token_invalid"
    finally:
        await runtime.aclose()


async def test_wrong_token_type_rejected(
    monkeypatch: pytest.MonkeyPatch, api_app_factory: Any
) -> None:
    """`typ != access` 的 token 不能当访问令牌用（为将来的 refresh token 预留护栏）。"""
    monkeypatch.setattr("app.security._secret", lambda: _TEST_SECRET)
    refresh_like = jwt.encode(
        {"sub": "alice", "typ": "refresh", "exp": _exp()}, _TEST_SECRET, algorithm="HS256"
    )
    app, runtime = await api_app_factory([])
    try:
        async with await _client(app) as client:
            resp = await client.get(
                SESSIONS_URL, headers={"Authorization": f"Bearer {refresh_like}"}
            )
        assert resp.status_code == 401
        assert resp.json()["error"]["code"] == "auth.token_invalid"
    finally:
        await runtime.aclose()


# —— ③ 身份只认 token ——


async def test_identity_comes_from_token_not_header(api_app_factory: Any) -> None:
    """同时带合法 token 与伪造 `X-User-Id`：归属只看 token（IDOR 回归测试）。

    上一版实现里，`X-User-Id: victim` 足以让服务端在 victim 名下建会话；
    现在它只是一个普通请求头，既不参与鉴权、也不参与归属判定。
    """
    app, runtime = await api_app_factory([])
    try:
        async with await _client(app) as client:
            resp = await client.post(
                SESSIONS_URL, headers={**bearer_headers("alice"), "X-User-Id": "victim"}
            )
        assert resp.status_code == 201
        assert resp.json()["user_id"] == "alice"
    finally:
        await runtime.aclose()


async def test_forged_header_alone_is_rejected(api_app_factory: Any) -> None:
    """只带 `X-User-Id`、不带 token → 401（旧漏洞的最短复现路径）。"""
    app, runtime = await api_app_factory([])
    try:
        async with await _client(app) as client:
            resp = await client.get(SESSIONS_URL, headers={"X-User-Id": "victim"})
        assert resp.status_code == 401
        assert resp.json()["error"]["code"] == "auth.identity_required"
    finally:
        await runtime.aclose()


# —— 启动期配置校验 ——


def test_prod_without_secret_refuses_to_start(monkeypatch: pytest.MonkeyPatch) -> None:
    """prod 缺 JWT_SECRET → 启动失败（空密钥等于没有签名，必须 fail-closed）。"""

    class _ProdSettings:
        environment = "prod"
        jwt_secret = SecretStr("")

    monkeypatch.setattr("app.security.get_settings", lambda: _ProdSettings())
    with pytest.raises(RuntimeError):
        ensure_jwt_configured()


def test_dev_without_secret_only_warns(monkeypatch: pytest.MonkeyPatch) -> None:
    """dev 缺 JWT_SECRET → 不抛错（用进程内随机密钥，保证 clone 即跑）。"""

    class _DevSettings:
        environment = "dev"
        jwt_secret = SecretStr("")

    monkeypatch.setattr("app.security.get_settings", lambda: _DevSettings())
    monkeypatch.setattr("app.security._ephemeral_warned", False)
    ensure_jwt_configured()  # 不抛错即通过
