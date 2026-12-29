"""
Automatic Read-Only Cloudflare Quick Tunnel Manager for Port 8766.

Security guarantee:
- Tunnels ONLY the strictly read-only viewer port (default 127.0.0.1:8766).
- Admin port 8765 and local Astro port 4321 are NEVER exposed.
- Publishes the temporary https://*.trycloudflare.com URL (plus periodic heartbeat)
  to https://snooker.maxim.tk/api/live-endpoint authenticated with Maxim's local
  gitignored secret (data/live_publish_key.txt), and marks offline cleanly on exit.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import shutil
import urllib.error
import urllib.request
from pathlib import Path
from typing import Optional

log = logging.getLogger("live_tunnel")

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("VISION_DATA_DIR", BASE_DIR / "data"))
DEFAULT_KEY_PATH = DATA_DIR / "live_publish_key.txt"
DEFAULT_ENDPOINT_URL = "https://snooker.maxim.tk/api/live-endpoint"
TUNNEL_URL_RE = re.compile(r"https://[a-z0-9][a-z0-9-]{2,80}\.trycloudflare\.com")


def find_cloudflared() -> Optional[str]:
    found = shutil.which("cloudflared")
    if found:
        return found
    candidates = [
        Path(r"C:\Program Files (x86)\cloudflared\cloudflared.exe"),
        Path(r"C:\Program Files\cloudflared\cloudflared.exe"),
        Path(os.environ.get("LOCALAPPDATA", "")) / "Microsoft" / "WinGet" / "Links" / "cloudflared.exe",
    ]
    for p in candidates:
        if p.is_file():
            return str(p)
    return None


def _load_publish_key() -> str:
    env_key = os.environ.get("LIVE_PUBLISH_KEY", "").strip()
    if env_key:
        return env_key
    if DEFAULT_KEY_PATH.exists():
        try:
            return DEFAULT_KEY_PATH.read_text(encoding="utf-8").strip()
        except OSError:
            return ""
    return ""


def _post_endpoint_sync(endpoint_url: str, key: str, online: bool, tunnel_url: Optional[str]) -> bool:
    if not key:
        return False
    body = json.dumps({"online": online, "url": tunnel_url if online else None}).encode("utf-8")
    req = urllib.request.Request(
        endpoint_url,
        data=body,
        method="POST",
        headers={
            "Content-Type": "application/json",
            "X-Live-Publish-Key": key,
            "User-Agent": "SnookerVisionLivePublisher/1.0",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=8) as resp:
            return 200 <= resp.status < 300
    except Exception as exc:
        log.warning("Live-Endpoint Update fehlgeschlagen (%s): %s", endpoint_url, exc)
        return False


class LiveTunnelManager:
    def __init__(
        self,
        viewer_port: int = 8766,
        endpoint_url: str = DEFAULT_ENDPOINT_URL,
        heartbeat_interval: float = 35.0,
    ) -> None:
        self.viewer_port = viewer_port
        self.endpoint_url = os.environ.get("LIVE_ENDPOINT_URL", endpoint_url).strip()
        self.heartbeat_interval = heartbeat_interval
        self.current_url: Optional[str] = None
        self._proc: Optional[asyncio.subprocess.Process] = None
        self._stop = asyncio.Event()
        self._key = _load_publish_key()

    async def _publish(self, online: bool, url: Optional[str] = None) -> bool:
        if not self._key:
            return False
        return await asyncio.to_thread(
            _post_endpoint_sync, self.endpoint_url, self._key, online, url
        )

    async def _heartbeat_loop(self) -> None:
        while not self._stop.is_set():
            try:
                await asyncio.wait_for(self._stop.wait(), timeout=self.heartbeat_interval)
                break
            except asyncio.TimeoutError:
                if self.current_url:
                    await self._publish(True, self.current_url)

    async def run(self) -> None:
        if os.environ.get("VISION_AUTO_TUNNEL", "1") != "1" or "PYTEST_CURRENT_TEST" in os.environ:
            return
        exe = find_cloudflared()
        if not exe:
            log.warning(
                "cloudflared nicht gefunden – Online-Zuschauer-Tunnel wird uebersprungen."
            )
            return
        if not self._key:
            log.warning(
                "Publish-Key (%s) fehlt – Tunnel laeuft ohne Auto-Registrierung auf snooker.maxim.tk.",
                DEFAULT_KEY_PATH,
            )

        hb_task = asyncio.create_task(self._heartbeat_loop())
        try:
            while not self._stop.is_set():
                self.current_url = None
                cmd = [
                    exe,
                    "tunnel",
                    "--no-autoupdate",
                    "--url",
                    f"http://127.0.0.1:{self.viewer_port}",
                ]
                log.info(
                    "Starte Read-Only Online-Tunnel (nur Port %s) fuer snooker.maxim.tk ...",
                    self.viewer_port,
                )
                try:
                    self._proc = await asyncio.create_subprocess_exec(
                        *cmd,
                        stdout=asyncio.subprocess.PIPE,
                        stderr=asyncio.subprocess.PIPE,
                    )
                except Exception as exc:
                    log.warning("cloudflared konnte nicht gestartet werden: %s", exc)
                    await asyncio.sleep(10.0)
                    continue

                assert self._proc.stderr is not None
                while not self._stop.is_set():
                    line_bytes = await self._proc.stderr.readline()
                    if not line_bytes:
                        break
                    line = line_bytes.decode("utf-8", errors="ignore")
                    match = TUNNEL_URL_RE.search(line)
                    if match and match.group(0) != self.current_url:
                        self.current_url = match.group(0)
                        ok = await self._publish(True, self.current_url)
                        log.info(
                            "Online-Zuschauer-Tunnel aktiv: %s (snooker.maxim.tk Sync: %s)",
                            self.current_url,
                            "OK" if ok else "warte auf Deploy",
                        )

                if self._proc and self._proc.returncode is None:
                    self._proc.terminate()
                    try:
                        await asyncio.wait_for(self._proc.wait(), timeout=3.0)
                    except asyncio.TimeoutError:
                        self._proc.kill()
                self._proc = None

                if not self._stop.is_set():
                    log.warning("Online-Tunnel beendet – starte in 5 Sekunden neu ...")
                    try:
                        await asyncio.wait_for(self._stop.wait(), timeout=5.0)
                    except asyncio.TimeoutError:
                        pass
        finally:
            hb_task.cancel()
            await self.stop()

    async def stop(self) -> None:
        self._stop.set()
        if self._proc and self._proc.returncode is None:
            try:
                self._proc.terminate()
                await asyncio.wait_for(self._proc.wait(), timeout=3.0)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
        self._proc = None
        if self.current_url:
            self.current_url = None
            await self._publish(False, None)


def main() -> None:
    import sys

    if "--offline" in sys.argv:
        key = _load_publish_key()
        endpoint = os.environ.get("LIVE_ENDPOINT_URL", DEFAULT_ENDPOINT_URL).strip()
        if key:
            _post_endpoint_sync(endpoint, key, False, None)


if __name__ == "__main__":
    main()
