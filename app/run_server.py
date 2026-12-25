from __future__ import annotations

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


def main() -> None:
    port = int(os.environ.get("VISION_PORT", "8765"))
    sockets = _bind_dual_stack_sockets(port)
    config = uvicorn.Config("app.server:app", host="0.0.0.0", port=port, log_level="info")
    server = uvicorn.Server(config)
    server.run(sockets=sockets)


if __name__ == "__main__":
    main()
