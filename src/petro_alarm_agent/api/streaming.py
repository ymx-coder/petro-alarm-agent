"""Response-lifetime ownership for an ordinary asynchronous stream."""

from collections.abc import AsyncGenerator, Awaitable, Callable
from typing import Any

from starlette.responses import StreamingResponse
from starlette.types import Receive, Scope, Send


class OwnedStreamingResponse(StreamingResponse):
    """Acquire before sending headers, and release after closing the stream."""

    def __init__(
        self,
        content: AsyncGenerator[Any, None],
        *,
        acquire: Callable[[], Awaitable[None]],
        release: Callable[[], None],
        **kwargs: Any,
    ) -> None:
        super().__init__(content, **kwargs)
        self._content = content
        self._acquire = acquire
        self._release = release

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        await self._acquire()
        try:
            await super().__call__(scope, receive, send)
        finally:
            try:
                await self._content.aclose()
            finally:
                self._release()
