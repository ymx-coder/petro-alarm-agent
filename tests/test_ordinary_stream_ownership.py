import asyncio

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from petro_alarm_agent.api.streaming import OwnedStreamingResponse


SCOPE = {"type": "http", "asgi": {"spec_version": "2.4"}}


async def receive():
    raise AssertionError("local send-only fixture")


def make_fixture(log):
    async def acquire():
        log.append("acquire")

    def release():
        log.append("release")

    async def body():
        log.append("body")
        try:
            yield "sample"
        finally:
            log.append("closed")

    return OwnedStreamingResponse(body(), acquire=acquire, release=release)


@pytest.mark.asyncio
async def test_normal_response_closes_before_releasing():
    log = []
    messages = []
    response = make_fixture(log)

    async def send(message):
        messages.append(message)

    await response(SCOPE, receive, send)
    assert log == ["acquire", "body", "closed", "release"]
    assert messages[0]["status"] == 200
    assert messages[-1]["more_body"] is False


@pytest.mark.parametrize("phase", ["http.response.start", "http.response.body"])
@pytest.mark.asyncio
async def test_single_response_cancellation_releases_owned_resource(phase):
    log = []
    sending = asyncio.Event()
    response = make_fixture(log)

    async def send(message):
        if message["type"] == phase:
            sending.set()
            await asyncio.Event().wait()

    task = asyncio.create_task(response(SCOPE, receive, send))
    await asyncio.wait_for(sending.wait(), timeout=2)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert log == (
        ["acquire", "release"]
        if phase == "http.response.start"
        else ["acquire", "body", "closed", "release"]
    )


def test_fixture_acquisition_error_preserves_pre_header_http_status():
    log = []
    app = FastAPI()

    async def acquire():
        raise HTTPException(status_code=429, detail="fixture unavailable")

    def release():
        log.append("release")

    async def body():
        log.append("body")
        yield "sample"

    @app.get("/fixture")
    async def endpoint():
        return OwnedStreamingResponse(body(), acquire=acquire, release=release)

    with TestClient(app) as client:
        response = client.get("/fixture")
    assert response.status_code == 429
    assert response.json() == {"detail": "fixture unavailable"}
    assert log == []


@pytest.mark.asyncio
async def test_ordinary_asgi_disconnect_closes_body_before_release():
    log = []
    sending = asyncio.Event()
    response = make_fixture(log)

    async def send(message):
        if message["type"] == "http.response.body":
            sending.set()
            await asyncio.Event().wait()

    async def disconnect():
        await sending.wait()
        return {"type": "http.disconnect"}

    await asyncio.wait_for(
        response({"type": "http", "asgi": {"spec_version": "2.0"}}, disconnect, send),
        timeout=2,
    )
    assert log == ["acquire", "body", "closed", "release"]
