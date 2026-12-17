import json

import httpx2
from ucp.client import UCPClient
from ucp.protocol import DEFAULT_AGENT_CAPABILITIES, AgentProfile, AllowlistHostPolicy
from ucp.testing import fake_payment

from ap2.ucp import AP2_EXTENSION, mandate_fields


def _spec_checkout(status: str = "incomplete") -> dict:
    return {
        "ucp": {"version": "2026-08-25", "payment_handlers": {}},
        "id": "chk-1",
        "status": status,
        "currency": "USD",
        "links": [],
        "line_items": [
            {
                "id": "li-1",
                "item": {"id": "sku-42", "title": "Runner Pro", "price": 7950},
                "quantity": 1,
                "totals": [{"type": "total", "amount": 7950}],
            }
        ],
        "totals": [{"type": "total", "amount": 7950}],
    }


def _spec_product(item_id: str = "item-1", title: str = "Runner Pro") -> dict:
    return {
        "id": item_id,
        "title": title,
        "description": {"plain": title},
        "price_range": {
            "min": {"amount": 7950, "currency": "USD"},
            "max": {"amount": 7950, "currency": "USD"},
        },
        "variants": [
            {
                "id": "sku-42",
                "title": "Size 10",
                "description": {"plain": "Size 10"},
                "price": {"amount": 7950, "currency": "USD"},
                "options": [{"name": "Size", "label": "10"}],
            }
        ],
    }


def _mcp_control_response(body: dict) -> httpx2.Response:
    if body["method"] == "tools/list":
        return httpx2.Response(
            200,
            json={
                "jsonrpc": "2.0",
                "id": body["id"],
                "result": {
                    "resultType": "complete",
                    "tools": [],
                    "cacheScope": "private",
                    "ttlMs": 0,
                },
            },
        )
    assert body["method"] == "server/discover"
    return httpx2.Response(
        200,
        json={
            "jsonrpc": "2.0",
            "id": body["id"],
            "result": {
                "capabilities": {"tools": {}},
                "supportedVersions": ["2026-07-28"],
                "resultType": "complete",
                "_meta": {"io.modelcontextprotocol/serverInfo": {"name": "test", "version": "1"}},
            },
        },
    )


def _merchant_profile_json(*, transport: str = "mcp", with_ap2: bool = True) -> dict:
    caps = {
        "dev.ucp.shopping.catalog": [{"version": "2026-08-25"}],
        "dev.ucp.shopping.checkout": [{"version": "2026-08-25"}],
    }
    if with_ap2:
        caps[AP2_EXTENSION] = [{"version": "2026-08-25", "extends": "dev.ucp.shopping.checkout"}]
    service = (
        {"version": "2026-08-25", "transport": "mcp", "endpoint": "https://shop.example/ucp/mcp"}
        if transport == "mcp"
        else {"version": "2026-08-25", "transport": "rest", "endpoint": "https://shop.example/ucp"}
    )
    return {
        "ucp": {
            "version": "2026-08-25",
            "services": {"dev.ucp.shopping": [service]},
            "capabilities": caps,
        }
    }


async def test_negotiate_search_lookup_and_checkout_over_mcp() -> None:
    calls: list[str] = []
    arguments: dict[str, list[dict]] = {}

    def handler(request: httpx2.Request) -> httpx2.Response:
        if request.url.path == "/.well-known/ucp":
            return httpx2.Response(200, json=_merchant_profile_json(transport="mcp"))
        body = json.loads(request.content)
        if body["method"] != "tools/call":
            return _mcp_control_response(body)
        op = body["params"]["name"]
        calls.append(op)
        arguments.setdefault(op, []).append(body["params"]["arguments"])
        assert request.headers["Request-Id"]
        if op == "search_catalog":
            payload = {
                "products": [_spec_product()],
                "messages": [{"type": "info", "content": "Live inventory"}],
            }
        elif op == "get_product":
            payload = {"product": _spec_product()}
        elif op == "create_checkout":
            payload = _spec_checkout("incomplete")
        elif op == "get_checkout":
            payload = _spec_checkout("ready_for_complete")
        elif op == "cancel_checkout":
            payload = _spec_checkout("canceled")
        else:
            payload = _spec_checkout("completed")
        return httpx2.Response(
            200,
            json={
                "jsonrpc": "2.0",
                "id": body["id"],
                "result": {
                    "resultType": "complete",
                    "content": [{"type": "text", "text": json.dumps(payload)}],
                },
            },
        )

    policy = AllowlistHostPolicy(["shop.example"])
    agent = AgentProfile(
        profile_url="https://agent.example/.well-known/ucp",
        supported_capabilities=DEFAULT_AGENT_CAPABILITIES | {AP2_EXTENSION},
    )
    async with httpx2.AsyncClient(transport=httpx2.MockTransport(handler)) as http:
        client = UCPClient(
            agent_profile_url=agent.profile_url, policy=policy, agent=agent, http=http
        )
        session = (await client.connect("shop.example")).negotiated
        assert session.supports(AP2_EXTENSION) is True
        await client.profile("shop.example")
        await client.profile("shop.example", force_refresh=True)

        res = await (await client.connect("shop.example")).search_catalog("runner")
        assert len(res.data) == 1
        assert res.data[0].variants[0].price.amount_minor == 7950
        assert res.messages[0].message == "Live inventory"

        looked_up = await (await client.connect("shop.example")).get_product("item-1")
        assert looked_up.data is not None
        assert looked_up.data.item_id == "item-1"

        created = await (await client.connect("shop.example")).create_checkout(
            line_items=[{"sku_id": "sku-42", "quantity": 1}],
            buyer={"email": "a@example.com"},
        )
        assert created.data.id == "chk-1"
        await (await client.connect("shop.example")).create_checkout(
            line_items=[{"sku_id": "sku-42", "quantity": 1}]
        )

        fetched = await (await client.connect("shop.example")).get_checkout("chk-1")
        assert fetched.data.status == "ready_for_complete"

        completed = await (await client.connect("shop.example")).complete_checkout(
            "chk-1",
            payment=fake_payment("tok"),
            extension_fields=mandate_fields("open~d~~closed~d~"),
            require_capability=AP2_EXTENSION,
        )
        assert completed.data.status == "completed"
        await (await client.connect("shop.example")).complete_checkout(
            "chk-1", payment=fake_payment("tok")
        )

        canceled = await (await client.connect("shop.example")).cancel_checkout("chk-1")
        assert canceled.data.status == "canceled"

    search_args = arguments["search_catalog"][0]
    assert search_args["catalog"] == {"query": "runner", "pagination": {"limit": 20}}
    assert search_args["meta"]["ucp-agent"] == {"profile": "https://agent.example/.well-known/ucp"}
    assert arguments["get_product"][0]["catalog"] == {"id": "item-1"}
    assert arguments["create_checkout"][0]["checkout"]["buyer"] == {"email": "a@example.com"}
    complete_args = arguments["complete_checkout"][0]
    assert complete_args["id"] == "chk-1"
    assert complete_args["checkout"] == {
        "payment": fake_payment("tok"),
        "ap2": {"checkout_mandate": "open~d~~closed~d~"},
    }
    assert complete_args["meta"]["idempotency-key"]
    assert calls == [
        "search_catalog",
        "get_product",
        "create_checkout",
        "create_checkout",
        "get_checkout",
        "complete_checkout",
        "complete_checkout",
        "cancel_checkout",
    ]
