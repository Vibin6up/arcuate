"""Lightweight aiohttp HTTPS + WebSocket reverse proxy for LAN mobile PWA access."""

from __future__ import annotations

import argparse
import asyncio
import ssl
from pathlib import Path

from aiohttp import ClientSession, WSMsgType, web


async def _proxy_http(request: web.Request) -> web.StreamResponse:
    upstream: str = request.app["upstream"]
    session: ClientSession = request.app["client_session"]
    target_url = f"{upstream}{request.rel_url}"

    if request.headers.get("Upgrade", "").lower() == "websocket":
        ws_server = web.WebSocketResponse(max_msg_size=8 * 1024 * 1024)
        await ws_server.prepare(request)
        ws_url = target_url.replace("http://", "ws://", 1).replace("https://", "wss://", 1)
        async with session.ws_connect(ws_url, max_msg_size=8 * 1024 * 1024) as ws_client:
            async def _c2s() -> None:
                async for msg in ws_server:
                    if msg.type == WSMsgType.TEXT:
                        await ws_client.send_str(msg.data)
                    elif msg.type == WSMsgType.BINARY:
                        await ws_client.send_bytes(msg.data)
                    elif msg.type in (WSMsgType.CLOSE, WSMsgType.ERROR):
                        await ws_client.close()
                        break

            async def _s2c() -> None:
                async for msg in ws_client:
                    if msg.type == WSMsgType.TEXT:
                        await ws_server.send_str(msg.data)
                    elif msg.type == WSMsgType.BINARY:
                        await ws_server.send_bytes(msg.data)
                    elif msg.type in (WSMsgType.CLOSE, WSMsgType.ERROR):
                        await ws_server.close()
                        break

            await asyncio.gather(_c2s(), _s2c(), return_exceptions=True)
        return ws_server

    body = await request.read()
    headers = {
        k: v
        for k, v in request.headers.items()
        if k.lower() not in {"host", "content-length", "transfer-encoding"}
    }
    async with session.request(
        request.method,
        target_url,
        headers=headers,
        data=body if body else None,
        allow_redirects=False,
    ) as resp:
        raw = await resp.read()
        resp_headers = {
            k: v
            for k, v in resp.headers.items()
            if k.lower() not in {"transfer-encoding", "content-encoding", "content-length"}
        }
        return web.Response(status=resp.status, headers=resp_headers, body=raw)


def main() -> None:
    parser = argparse.ArgumentParser(description="Arcuate Mobile HTTPS Reverse Proxy")
    parser.add_argument("--listen-host", default="0.0.0.0")
    parser.add_argument("--listen-port", type=int, default=8443)
    parser.add_argument("--upstream", default="http://127.0.0.1:8020")
    parser.add_argument("--cert", required=True)
    parser.add_argument("--key", required=True)
    args = parser.parse_args()

    app = web.Application(client_max_size=16 * 1024 * 1024)
    app["upstream"] = args.upstream.rstrip("/")

    async def _on_startup(the_app: web.Application) -> None:
        the_app["client_session"] = ClientSession()

    async def _on_cleanup(the_app: web.Application) -> None:
        await the_app["client_session"].close()

    app.on_startup.append(_on_startup)
    app.on_cleanup.append(_on_cleanup)
    app.router.add_route("*", "/{tail:.*}", _proxy_http)

    ssl_ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ssl_ctx.load_cert_chain(certfile=str(Path(args.cert)), keyfile=str(Path(args.key)))
    web.run_app(app, host=args.listen_host, port=args.listen_port, ssl_context=ssl_ctx)


if __name__ == "__main__":
    main()
