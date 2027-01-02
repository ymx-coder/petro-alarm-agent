"""Response-lifetime ownership for an ordinary asynchronous stream."""

import asyncio
import contextlib
from collections.abc import AsyncGenerator, Awaitable, Callable
from typing import Any

import anyio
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
        self._content = content
        self._acquire = acquire
        self._release = release
        self._pending_step: asyncio.Task[Any] | None = None
        super().__init__(self._iter_content(), **kwargs)

    async def _iter_content(self) -> AsyncGenerator[Any, None]:
        iterator = self._content.__aiter__()
        while True:
            # 在独立 Task 中推进 __anext__，使外层 anyio.CancelScope（如 Starlette
            # http.disconnect 触发的 task_group 取消）不会在生成器 finally 清理阶段二次追杀。
            step: asyncio.Task[Any] = asyncio.create_task(iterator.__anext__())
            self._pending_step = step
            try:
                chunk = await asyncio.shield(step)
            except StopAsyncIteration:
                self._pending_step = None
                return
            self._pending_step = None
            yield chunk

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            await self._acquire()
        except BaseException:
            with anyio.CancelScope(shield=True):
                await self._content.aclose()
            raise
        try:
            await super().__call__(scope, receive, send)
        finally:
            try:
                with anyio.CancelScope(shield=True):
                    step = self._pending_step
                    self._pending_step = None
                    if step is not None and not step.done():
                        step.cancel()
                        with contextlib.suppress(
                            asyncio.CancelledError, StopAsyncIteration, Exception
                        ):
                            await step
                    elif step is not None and step.done() and not step.cancelled():
                        with contextlib.suppress(StopAsyncIteration, Exception):
                            step.exception()
                    await self._content.aclose()
            finally:
                self._release()
