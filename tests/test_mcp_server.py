import importlib
import shutil
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import yaml

pytest.importorskip("mcp")
from mcp.shared.memory import create_connected_server_and_client_session  # noqa: E402

from llmprogram import mcp_server  # noqa: E402
from llmprogram.mcp_server import program_server  # noqa: E402

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
# The package re-exports the LLMProgram class under the module's name, so patch the
# module object directly; string targets resolve to the class on Python 3.10.
LLM_MODULE = importlib.import_module("llmprogram.LLMProgram")


@pytest.mark.asyncio
async def test_list_and_call_programs(tmp_path, mock_openai_client, monkeypatch):
    examples = Path(__file__).resolve().parents[1] / "examples"
    for path in examples.glob("*.yaml"):
        shutil.copy(path, tmp_path / path.name)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "sentiment_analysis.yaml").rename(tmp_path / "renamed.yml")
    cfg = yaml.safe_load((tmp_path / "renamed.yml").read_text())
    response = mock_openai_client.chat.completions.create.return_value
    response.choices[0].message.content = '{"sentiment":"positive","score":1}'
    with (
        patch.object(LLM_MODULE, "AsyncOpenAI", return_value=mock_openai_client),
        patch.object(LLM_MODULE, "get_analytics_engine", new=AsyncMock(return_value=AsyncMock())),
    ):
        async with program_server(str(tmp_path), enable_cache=False) as server:
            async with create_connected_server_and_client_session(server) as session:
                tools = (await session.list_tools()).tools
                assert len(tools) == len(list(examples.glob("*.yaml")))
                tool = next(t for t in tools if t.name == cfg["name"])
                assert tool.inputSchema == cfg["input_schema"]
                assert tool.outputSchema == cfg["output_schema"]
                assert tool.description == cfg["description"]
                result = await session.call_tool(tool.name, {"text": "good"})
                assert not result.isError
                assert result.structuredContent == {"sentiment": "positive", "score": 1}
                assert (await session.call_tool(tool.name, {})).isError
                response.choices[0].message.content = '{"wrong":true}'
                assert (await session.call_tool(tool.name, {"text": "invalid response"})).isError


@pytest.mark.asyncio
async def test_unknown_tool_and_log_id_kept_when_declared(tmp_path, mock_openai_client):
    cfg = yaml.safe_load((EXAMPLES / "sentiment_analysis.yaml").read_text())
    cfg["output_schema"]["properties"]["log_id"] = {"type": "string"}
    (tmp_path / "p.yaml").write_text(yaml.safe_dump(cfg))
    response = mock_openai_client.chat.completions.create.return_value
    response.choices[0].message.content = '{"sentiment":"positive","score":1}'
    with (
        patch.object(LLM_MODULE, "AsyncOpenAI", return_value=mock_openai_client),
        patch.object(LLM_MODULE, "get_analytics_engine", new=AsyncMock(return_value=AsyncMock())),
    ):
        async with program_server(str(tmp_path), enable_cache=False) as server:
            async with create_connected_server_and_client_session(server) as session:
                assert (await session.call_tool("nope", {})).isError
                result = await session.call_tool(cfg["name"], {"text": "good"})
                assert not result.isError
                assert result.structuredContent is not None
                assert "log_id" in result.structuredContent


@pytest.mark.asyncio
async def test_duplicate_program_names_are_rejected(tmp_path):
    shutil.copy(EXAMPLES / "sentiment_analysis.yaml", tmp_path / "a.yaml")
    shutil.copy(EXAMPLES / "sentiment_analysis.yaml", tmp_path / "b.yml")
    with (
        patch.object(LLM_MODULE, "AsyncOpenAI", return_value=AsyncMock()),
        pytest.raises(ValueError, match="Duplicate"),
    ):
        async with program_server(str(tmp_path), enable_cache=False):
            pass


@pytest.mark.asyncio
async def test_missing_directory_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="does not exist"):
        async with program_server(str(tmp_path / "missing")):
            pass


@pytest.mark.asyncio
async def test_serve_stdio(tmp_path):
    stdio = MagicMock()
    stdio.return_value.__aenter__.return_value = ("reader", "writer")
    with (
        patch("llmprogram.mcp_server.stdio_server", stdio),
        patch("mcp.server.lowlevel.Server.run", new=AsyncMock()) as run,
    ):
        await mcp_server.serve(str(tmp_path), http=False)
    assert run.await_args.args[:2] == ("reader", "writer")


@pytest.mark.asyncio
async def test_serve_http_binds_loopback(tmp_path):
    with patch("llmprogram.mcp_server.uvicorn.Server") as uvicorn_server:
        uvicorn_server.return_value.serve = AsyncMock()
        await mcp_server.serve(str(tmp_path), http=True)
    config = uvicorn_server.call_args.args[0]
    assert (config.host, config.port) == ("127.0.0.1", 8000)
    uvicorn_server.return_value.serve.assert_awaited_once()
