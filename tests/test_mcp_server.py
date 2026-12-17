import shutil
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest
import yaml

pytest.importorskip("mcp")
from mcp.shared.memory import create_connected_server_and_client_session  # noqa: E402

from llmprogram.mcp_server import program_server  # noqa: E402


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
    with patch("llmprogram.LLMProgram.AsyncOpenAI", return_value=mock_openai_client), patch(
        "llmprogram.LLMProgram.get_analytics_engine", new=AsyncMock(return_value=AsyncMock())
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
