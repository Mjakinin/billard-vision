from __future__ import annotations

import asyncio
import logging
import os
import socket
import uvicorn


def _bind_dual_stack_sockets(port: int) -> list[socket.socket]:
    """Binds both IPv4 (0.0.0.0) and IPv6 (::) so http://maxim:8765, localhost, and 192.168.x.x all work on Windows."""
    sockets: list[socket.socket] = []

    s4 = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    if os.name != "nt":
        s4.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s4.bind(("0.0.0.0", port))
    s4.listen(128)
    sockets.append(s4)

    try:
        s6 = socket.socket(socket.AF_INET6, socket.SOCK_STREAM)
        if os.name != "nt":
            s6.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        if hasattr(socket, "IPV6_V6ONLY"):
            s6.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 1)
        s6.bind(("::", port))
        s6.listen(128)
        sockets.append(s6)
    except OSError:
        # IPv6 unavailable on host; IPv4 socket is already bound
        pass

    return sockets


from app.live_tunnel import LiveTunnelManager


async def _serve_dual() -> None:
    admin_port = int(os.environ.get("VISION_PORT", "8765"))
    viewer_port = int(os.environ.get("VIEWER_PORT", "8766"))

    admin_sockets = _bind_dual_stack_sockets(admin_port)
    admin_cfg = uvicorn.Config("app.server:app", host="0.0.0.0", port=admin_port, log_level="info")
    admin_srv = uvicorn.Server(admin_cfg)

    tasks = [asyncio.create_task(admin_srv.serve(sockets=admin_sockets))]

    viewer_srv = None
    tunnel_mgr: LiveTunnelManager | None = None
    tunnel_task: asyncio.Task | None = None
    if viewer_port > 0 and viewer_port != admin_port:
        try:
            viewer_sockets = _bind_dual_stack_sockets(viewer_port)
            viewer_cfg = uvicorn.Config(
                "app.viewer_server:viewer_app",
                host="0.0.0.0",
                port=viewer_port,
                log_level="info",
            )
            viewer_srv = uvicorn.Server(viewer_cfg)
            tasks.append(asyncio.create_task(viewer_srv.serve(sockets=viewer_sockets)))
            tunnel_mgr = LiveTunnelManager(viewer_port=viewer_port)
            tunnel_task = asyncio.create_task(tunnel_mgr.run())
        except OSError as exc:
            logging.warning("Read-Only Viewer Port %s konnte nicht gebunden werden: %s", viewer_port, exc)

    try:
        await asyncio.gather(*tasks)
    finally:
        admin_srv.should_exit = True
        if viewer_srv is not None:
            viewer_srv.should_exit = True
        if tunnel_mgr is not None:
            await tunnel_mgr.stop()
        if tunnel_task is not None:
            tunnel_task.cancel()


def main() -> None:
    asyncio.run(_serve_dual())


if __name__ == "__main__":
    main()
