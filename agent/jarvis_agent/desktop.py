"""Serve the built desktop UI and the existing node together on loopback."""
from __future__ import annotations

import argparse
import asyncio
import logging
import os
import socket
import sys
import webbrowser
from pathlib import Path

import uvicorn
from starlette.applications import Starlette
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.requests import Request
from starlette.responses import HTMLResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from agent.jarvis_agent.node import JarvisNode, build_control_app, default_data_dir
from agent.jarvis_agent.voice.local import add_voice_routes
from mesh.protocol import DEFAULT_MESH_PORT

LOOPBACK = "127.0.0.1"
ROOT = Path(__file__).resolve().parents[2]


def assets() -> Path:
    packaged = Path(__file__).with_name("web")
    return packaged if (packaged / "index.html").is_file() else ROOT / "dashboard" / "dist"


def load_index(folder: Path) -> str:
    index = folder / "index.html"
    if not index.is_file() or not (folder / "assets").is_dir():
        raise FileNotFoundError("Build the UI first. In dashboard run npm ci and npm run build.")
    return index.read_text(encoding="utf-8").replace(
        "</head>", '<meta name="jarvis-desktop" content="local"></head>', 1)


def desktop_app(node: JarvisNode, folder: Path) -> Starlette:
    index = load_index(folder)

    async def home(request: Request) -> HTMLResponse:
        return HTMLResponse(index, headers={
            "Cache-Control": "no-store",
            "X-Frame-Options": "DENY",
            "Referrer-Policy": "no-referrer",
            "Permissions-Policy": "microphone=(self), camera=(), geolocation=()",
            "Content-Security-Policy": "default-src 'self'; style-src 'self' 'unsafe-inline'; "
                                       "object-src 'none'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'",
        })

    # Only the public UI shell is unauthenticated. The node's FastAPI dependencies
    # also apply to the desktop-only transcription endpoint.
    control = build_control_app(node)
    add_voice_routes(control)
    app = Starlette(routes=[
        Route("/", home), Route("/node", home),
        Mount("/assets", app=StaticFiles(directory=folder / "assets")),
        Mount("/", app=control),
    ])
    allowed_hosts = [LOOPBACK, "localhost"]
    mobile_host = os.getenv("JARVIS_MOBILE_HOST", "").strip().lower()
    if mobile_host:
        labels = mobile_host.split(".")
        if (not mobile_host.endswith(".ts.net") or len(labels) < 4
                or any(not label or not label.isascii() or not label.replace("-", "").isalnum()
                       or label.startswith("-") or label.endswith("-") for label in labels)):
            raise ValueError("JARVIS_MOBILE_HOST must be an exact Tailscale DNS hostname")
        allowed_hosts.append(mobile_host)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=allowed_hosts)
    return app


async def serve_desktop(node: JarvisNode, listener: socket.socket, folder: Path, launch: bool) -> None:
    port = listener.getsockname()[1]
    app = desktop_app(node, folder)
    server = uvicorn.Server(uvicorn.Config(app, log_level="warning", lifespan="off", access_log=False))
    address = f"http://{LOOPBACK}:{port}/node"
    port_file = node.data_dir / "control.port"

    async def ready():
        while not server.started and not server.should_exit:
            await asyncio.sleep(0.05)
        if not server.started:
            return
        port_file.write_text(str(port), encoding="utf-8")
        print(f"JARVIS is ready at {address}\nChoose {node.data_dir / 'control.token'} on this computer.", flush=True)
        if launch:
            await asyncio.to_thread(webbrowser.open, address)

    await node.start()
    opening = asyncio.create_task(ready())
    warm = asyncio.create_task(asyncio.to_thread(lambda: node.runtime))
    try:
        await server.serve(sockets=[listener])
    finally:
        opening.cancel()
        await asyncio.gather(opening, warm, return_exceptions=True)
        await node.stop()
        if port_file.exists() and port_file.read_text().strip() == str(port):
            port_file.unlink(missing_ok=True)


def install_shortcut() -> Path:
    """Install only for this account. Existing unrelated shortcuts are never overwritten."""
    if not sys.platform.startswith("linux"):
        raise SystemExit("The desktop menu installer currently supports Linux. Use jarvis-desktop directly.")
    destination = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local/share")) / "applications"
    destination.mkdir(parents=True, exist_ok=True)
    file = destination / "jarvis-local.desktop"
    marker = "X-Jarvis-Local=true"
    if file.exists() and marker not in file.read_text().splitlines():
        raise SystemExit(f"An unrelated shortcut already exists at {file}")
    interpreter = str(Path(sys.executable).absolute())
    if any(ch in interpreter for ch in '\n\r"$`\\%'):
        raise SystemExit("Install the Python environment under a simple path before creating a shortcut.")
    entry = ("[Desktop Entry]\nType=Application\nName=JARVIS Local\n"
             "Comment=Start the local assistant and paired device controls\n"
             f'Exec="{interpreter}" -m agent.jarvis_agent.desktop\n'
             "Terminal=true\nIcon=utilities-terminal\nCategories=Utility;\n" + marker + "\n")
    file.write_text(entry, encoding="utf-8")
    return file


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name")
    parser.add_argument("--data-dir", type=Path, default=default_data_dir())
    parser.add_argument("--control-port", type=int, default=DEFAULT_MESH_PORT + 1)
    parser.add_argument("--port", type=int, default=DEFAULT_MESH_PORT, help="Peer port")
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--no-discovery", action="store_true")
    parser.add_argument("--install-shortcut", action="store_true")
    args = parser.parse_args(argv)
    folder = assets()
    try:
        load_index(folder)
        if args.install_shortcut:
            print(install_shortcut())
            return
        logging.basicConfig(level=logging.INFO)
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
            # Claim the UI port before opening the node databases or resuming tasks.
            listener.bind((LOOPBACK, args.control_port))
            node = JarvisNode(args.data_dir, name=args.name, port=args.port, hub=False,
                              discovery=not args.no_discovery)
            asyncio.run(serve_desktop(node, listener, folder, not args.no_browser))
    except (OSError, ValueError) as exc:
        raise SystemExit(f"JARVIS could not start: {exc}") from None
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
