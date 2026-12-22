"""Tests for the prefix-affinity router.

Only pytest, the standard library and aiohttp are used. Each async test spins up
the router in front of a tiny fake upstream on an aiohttp TestServer.
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
from pathlib import Path

import aiohttp
from aiohttp import web
from aiohttp.test_utils import TestServer

ROUTER_PATH = Path(__file__).with_name("affinity_router.py")


def _load_router():
    spec = importlib.util.spec_from_file_location("affinity_router", ROUTER_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


router = _load_router()


class FakeUpstream:
    """Records what the router forwarded and replies with a fixed payload."""

    def __init__(self):
        self.requests: list[dict] = []
        self.status = 200

    async def handle(self, request: web.Request) -> web.Response:
        raw = await request.read()
        self.requests.append({
            "method": request.method,
            "path": request.path_qs,
            "headers": dict(request.headers),
            "raw": raw,
        })
        return web.json_response({"ok": True, "status": self.status}, status=self.status)

    def app(self) -> web.Application:
        app = web.Application()
        app.router.add_route("*", "/{tail:.*}", self.handle)
        return app


async def _run_with_router(fn, *, dp: int = 4, prefix_chars: int = 2048):
    """Start FakeUpstream + Router on TestServers, call ``await fn(client, router, upstream)``."""
    upstream = FakeUpstream()
    upstream_server = TestServer(upstream.app())
    await upstream_server.start_server()

    r = router.Router(upstream_server.make_url("").human_repr(), dp=dp, slack=0.25,
                      prefix_chars=prefix_chars)
    app = web.Application(client_max_size=256 * 1024 * 1024)
    app.on_startup.append(r.start)
    app.on_cleanup.append(r.stop)
    app.router.add_get("/router/stats", r.stats)
    app.router.add_route("*", "/{tail:.*}", r.handle)
    router_server = TestServer(app)
    await router_server.start_server()

    try:
        async with aiohttp.ClientSession() as client:
            await fn(client, r, upstream, str(router_server.make_url("")).rstrip("/"))
    finally:
        await router_server.close()
        await upstream_server.close()


def run(coro_fn, **kwargs):
    return asyncio.run(_run_with_router(coro_fn, **kwargs))


# --- affinity_key unit tests -------------------------------------------------


def test_chat_key_hashes_whole_messages_not_truncated():
    system = {"role": "system", "content": "S" * 4096}
    body_a = {"messages": [system, {"role": "user", "content": "turn A"}]}
    body_b = {"messages": [system, {"role": "user", "content": "turn B"}]}
    key_a = router.affinity_key({}, body_a, prefix_chars=2048)
    key_b = router.affinity_key({}, body_b, prefix_chars=2048)
    assert key_a is not None and key_b is not None
    assert key_a != key_b


def test_chat_key_same_for_later_turn_of_same_conversation():
    system = {"role": "system", "content": "S" * 4096}
    first = {"role": "user", "content": "hello"}
    two_turns = {"messages": [system, first]}
    three_turns = {"messages": [system, first, {"role": "assistant", "content": "hi there"},
                                {"role": "user", "content": "follow up"}]}
    assert router.affinity_key({}, two_turns, 2048) == router.affinity_key({}, three_turns, 2048)


def test_chat_key_with_lone_surrogate_is_routable():
    # \ud83d in JSON decodes to a lone surrogate, which plain UTF-8 rejects.
    body = json.loads('{"messages": [{"role": "system", "content": "be nice"},'
                      ' {"role": "user", "content": "hi \\ud83d"}]}')
    key = router.affinity_key({}, body, 2048)
    assert isinstance(key, str) and key.startswith("m:")
    order = router.rendezvous_order(key, 4)
    assert sorted(order) == [0, 1, 2, 3]
    # the same conversation with a later turn still pins to the same key
    later = {"messages": body["messages"] + [{"role": "assistant", "content": "ok"},
                                             {"role": "user", "content": "more"}]}
    assert router.affinity_key({}, later, 2048) == key


def test_http_chat_body_with_lone_surrogate_is_routed_not_500():
    raw = b'{"messages": [{"role": "user", "content": "hi \\ud83d"}]}'

    async def scenario(client, r, upstream, base):
        async with client.post(base + "/v1/chat/completions", data=raw,
                               headers={"Content-Type": "application/json"}) as resp:
            assert resp.status == 200
            assert await resp.json() == {"ok": True, "status": 200}
        got = upstream.requests[0]
        assert got["raw"] == raw
        assert got["headers"]["X-data-parallel-rank"] in {str(i) for i in range(r.dp)}
        assert r.inflight == [0] * r.dp

    run(scenario)


def test_session_header_takes_precedence():
    body = {"user": "u1", "messages": [{"role": "user", "content": "x"}]}
    assert router.affinity_key({"X-Session-ID": "abc"}, body, 2048) == "s:abc"


def test_user_field_key():
    body = {"user": "alice", "messages": [{"role": "user", "content": "x"}]}
    assert router.affinity_key({}, body, 2048) == "u:alice"


def test_completions_string_prompt_truncates_to_prefix_chars():
    body = {"prompt": "P" * 100}
    assert router.affinity_key({}, body, 10) == "p:" + "P" * 10
    other = {"prompt": "P" * 10 + "Z" * 90}
    assert router.affinity_key({}, body, 10) == router.affinity_key({}, other, 10)


def test_completions_token_ids_truncate_to_512():
    tokens = list(range(1000))
    key = router.affinity_key({}, {"prompt": tokens}, 2048)
    assert key == "t:" + ",".join(map(str, tokens[:512]))
    extended = {"prompt": tokens + [1, 2, 3]}
    assert router.affinity_key({}, extended, 2048) == key


# --- HTTP-level tests through the router ------------------------------------


def test_http_non_object_bodies_are_routed_and_forwarded_unchanged():
    payloads = [b"[]", b'["a", "b"]', b'"hello"', b"42", b"null", b"true"]

    async def scenario(client, r, upstream, base):
        for raw in payloads:
            for path in ("/v1/chat/completions", "/v1/completions"):
                upstream.requests.clear()
                async with client.post(base + path, data=raw,
                                       headers={"Content-Type": "application/json"}) as resp:
                    assert resp.status == 200
                    body = await resp.json()
                    assert body == {"ok": True, "status": 200}
                assert len(upstream.requests) == 1
                got = upstream.requests[0]
                assert got["path"] == path
                assert got["raw"] == raw
                rank_header = got["headers"].get("X-data-parallel-rank")
                assert rank_header in {str(i) for i in range(r.dp)}
        # inflight must be back to zero after all requests finished
        assert r.inflight == [0] * r.dp

    run(scenario)


def test_http_responses_and_inflight_accounting_on_non_object_body():
    async def scenario(client, r, upstream, base):
        upstream.status = 503
        async with client.post(base + "/v1/chat/completions", data=b"null",
                               headers={"Content-Type": "application/json"}) as resp:
            assert resp.status == 503
            assert await resp.json() == {"ok": True, "status": 503}
        assert len(upstream.requests) == 1
        assert "X-data-parallel-rank" in upstream.requests[0]["headers"]
        assert r.inflight == [0] * r.dp
        assert sum(r.routed) == 1

    run(scenario)


def test_http_long_system_prompt_differing_user_turns_route_to_different_ranks():
    system = {"role": "system", "content": "S" * 4096}
    body_a = {"messages": [system, {"role": "user", "content": "turn A"}]}
    body_b = {"messages": [system, {"role": "user", "content": "turn B"}]}

    async def scenario(client, r, upstream, base):
        ranks = []
        for body in (body_a, body_b):
            upstream.requests.clear()
            async with client.post(base + "/v1/chat/completions", data=json.dumps(body),
                                   headers={"Content-Type": "application/json"}) as resp:
                assert resp.status == 200
            ranks.append(upstream.requests[0]["headers"]["X-data-parallel-rank"])
        assert ranks[0] != ranks[1]
        # sanity: the naive truncation to 2048 chars would collide, the hash does not
        assert router.affinity_key({}, body_a, 2048) != router.affinity_key({}, body_b, 2048)

    run(scenario)


def test_http_same_conversation_later_turn_same_rank():
    system = {"role": "system", "content": "S" * 4096}
    first = {"role": "user", "content": "hello"}
    bodies = [
        {"messages": [system, first]},
        {"messages": [system, first, {"role": "assistant", "content": "hi"},
                      {"role": "user", "content": "next"}]},
    ]

    async def scenario(client, r, upstream, base):
        ranks = []
        for body in bodies:
            upstream.requests.clear()
            async with client.post(base + "/v1/chat/completions", data=json.dumps(body),
                                   headers={"Content-Type": "application/json"}) as resp:
                assert resp.status == 200
            ranks.append(upstream.requests[0]["headers"]["X-data-parallel-rank"])
        assert ranks[0] == ranks[1]

    run(scenario)


def test_http_session_header_and_user_field_ranks_stable():
    async def scenario(client, r, upstream, base):
        expected_s = str(r.pick("s:convo-1"))
        expected_u = str(r.pick("u:alice"))
        # session header beats user field and messages
        upstream.requests.clear()
        async with client.post(
            base + "/v1/chat/completions",
            json={"user": "alice", "messages": [{"role": "user", "content": "x"}]},
            headers={"X-Session-ID": "convo-1"},
        ) as resp:
            assert resp.status == 200
        assert upstream.requests[0]["headers"]["X-data-parallel-rank"] == expected_s
        # user field when no session header
        upstream.requests.clear()
        async with client.post(
            base + "/v1/chat/completions",
            json={"user": "alice", "messages": [{"role": "user", "content": "x"}]},
        ) as resp:
            assert resp.status == 200
        assert upstream.requests[0]["headers"]["X-data-parallel-rank"] == expected_u

    run(scenario)


def test_http_completions_prompt_truncation_is_preserved():
    prompt = "P" * 100

    async def scenario(client, r, upstream, base):
        expected = str(r.pick(router.affinity_key({}, {"prompt": prompt}, r.prefix_chars)))
        upstream.requests.clear()
        async with client.post(base + "/v1/completions", json={"prompt": prompt}) as resp:
            assert resp.status == 200
        assert upstream.requests[0]["headers"]["X-data-parallel-rank"] == expected

    run(scenario, prefix_chars=10)


def test_http_non_generation_request_is_proxied_unchanged():
    async def scenario(client, r, upstream, base):
        async with client.get(base + "/v1/models", headers={"X-Session-ID": "abc"}) as resp:
            assert resp.status == 200
        got = upstream.requests[0]
        assert got["path"] == "/v1/models"
        assert "X-data-parallel-rank" not in got["headers"]
        assert r.inflight == [0] * r.dp

    run(scenario)
