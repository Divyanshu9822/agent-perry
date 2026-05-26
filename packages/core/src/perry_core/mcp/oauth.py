"""OAuth flow for streamable-HTTP MCP servers.

The SDK's OAuthClientProvider handles PKCE, dynamic client registration,
and refresh. This module supplies the durable disk-backed TokenStorage
and the localhost callback server that catches the redirect.
"""

from __future__ import annotations

import asyncio
import logging
import webbrowser
from pathlib import Path
from typing import Optional
from urllib.parse import parse_qs, urlparse

from mcp.client.auth import OAuthClientProvider, TokenStorage
from mcp.shared.auth import (
    OAuthClientInformationFull,
    OAuthClientMetadata,
    OAuthToken,
)

logger = logging.getLogger(__name__)

TOKEN_DIR = Path.home() / ".perry" / "mcp-tokens"

# Conservative — providers often walk users through 2FA on first use.
_CALLBACK_TIMEOUT = 300.0


class FileTokenStorage(TokenStorage):
    """Disk-backed TokenStorage, owner-only (0600) so other users can't read tokens."""

    def __init__(self, server_name: str) -> None:
        TOKEN_DIR.mkdir(parents=True, exist_ok=True)
        try:
            TOKEN_DIR.chmod(0o700)
        except OSError:
            pass
        self._client_path = TOKEN_DIR / f"{server_name}.client.json"
        self._tokens_path = TOKEN_DIR / f"{server_name}.tokens.json"

    async def get_client_info(self) -> Optional[OAuthClientInformationFull]:
        if not self._client_path.exists():
            return None
        try:
            return OAuthClientInformationFull.model_validate_json(
                self._client_path.read_text()
            )
        except Exception as e:
            logger.warning(f"Bad client info at {self._client_path}: {e}")
            return None

    async def set_client_info(self, info: OAuthClientInformationFull) -> None:
        self._client_path.write_text(info.model_dump_json())
        try:
            self._client_path.chmod(0o600)
        except OSError:
            pass

    async def get_tokens(self) -> Optional[OAuthToken]:
        if not self._tokens_path.exists():
            return None
        try:
            return OAuthToken.model_validate_json(self._tokens_path.read_text())
        except Exception as e:
            logger.warning(f"Bad tokens at {self._tokens_path}: {e}")
            return None

    async def set_tokens(self, tokens: OAuthToken) -> None:
        self._tokens_path.write_text(tokens.model_dump_json())
        try:
            self._tokens_path.chmod(0o600)
        except OSError:
            pass


class _CallbackServer:
    """One-shot localhost HTTP server that captures the OAuth redirect."""

    def __init__(self) -> None:
        loop = asyncio.get_running_loop()
        self._result_future: asyncio.Future[tuple[str, Optional[str]]] = (
            loop.create_future()
        )
        self._server: Optional[asyncio.AbstractServer] = None
        self._port: int = 0

    @property
    def redirect_uri(self) -> str:
        return f"http://127.0.0.1:{self._port}/callback"

    async def start(self) -> None:
        self._server = await asyncio.start_server(
            self._handle, host="127.0.0.1", port=0
        )
        sock = self._server.sockets[0]
        self._port = sock.getsockname()[1]

    async def _handle(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
    ) -> None:
        try:
            request_line = await reader.readline()
            if not request_line:
                return
            parts = request_line.decode("latin-1", errors="replace").split(" ")
            if len(parts) < 2:
                return
            path = parts[1]

            # Drain headers — must read the full request before responding.
            while True:
                line = await reader.readline()
                if line in (b"\r\n", b"\n", b""):
                    break

            parsed = urlparse(path)
            qs = parse_qs(parsed.query)
            code = (qs.get("code") or [None])[0]
            state = (qs.get("state") or [None])[0]
            error = (qs.get("error") or [None])[0]
            error_description = (qs.get("error_description") or [None])[0]

            if error:
                body_html = (
                    f"<html><body><h1>Authorization failed</h1>"
                    f"<p>{error}: {error_description or ''}</p></body></html>"
                ).encode()
            elif code:
                body_html = (
                    b"<html><body><h1>Authorization complete</h1>"
                    b"<p>You can close this tab and return to the agent.</p>"
                    b"</body></html>"
                )
            else:
                body_html = b"<html><body><h1>No code received</h1></body></html>"

            response = (
                b"HTTP/1.1 200 OK\r\n"
                b"Content-Type: text/html; charset=utf-8\r\n"
                b"Content-Length: " + str(len(body_html)).encode() + b"\r\n"
                b"Connection: close\r\n\r\n"
            ) + body_html
            writer.write(response)
            await writer.drain()

            if not self._result_future.done():
                if error:
                    self._result_future.set_exception(
                        RuntimeError(
                            f"OAuth error: {error}: {error_description or ''}"
                        )
                    )
                elif code:
                    self._result_future.set_result((code, state))
                else:
                    self._result_future.set_exception(
                        RuntimeError("OAuth callback missing 'code' parameter")
                    )
        finally:
            writer.close()
            try:
                await writer.wait_closed()
            except Exception:
                pass

    async def wait(self) -> tuple[str, Optional[str]]:
        return await asyncio.wait_for(self._result_future, timeout=_CALLBACK_TIMEOUT)

    async def stop(self) -> None:
        if self._server is not None:
            self._server.close()
            try:
                await self._server.wait_closed()
            except Exception:
                pass
            self._server = None


async def build_oauth_provider(
    server_name: str,
    server_url: str,
) -> tuple[OAuthClientProvider, _CallbackServer]:
    """Wire up an OAuthClientProvider plus a callback server for one MCP server."""
    callback = _CallbackServer()
    await callback.start()

    metadata = OAuthClientMetadata(
        redirect_uris=[callback.redirect_uri],
        client_name=f"Perry Agent ({server_name})",
    )

    storage = FileTokenStorage(server_name)

    async def redirect_handler(auth_url: str) -> None:
        # Print the URL too — headless boxes (CI, SSH without X11)
        # can still copy-paste it when the browser can't open.
        logger.info(
            f"MCP server '{server_name}' needs authorization. "
            f"Opening browser… If it doesn't open, visit:\n  {auth_url}"
        )
        try:
            webbrowser.open(auth_url)
        except Exception as e:
            logger.warning(f"Could not open browser: {e}")

    async def callback_handler() -> tuple[str, Optional[str]]:
        return await callback.wait()

    provider = OAuthClientProvider(
        server_url=server_url,
        client_metadata=metadata,
        storage=storage,
        redirect_handler=redirect_handler,
        callback_handler=callback_handler,
    )
    return provider, callback
