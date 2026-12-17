"""Expose program schemas and results through the optional MCP SDK."""

from contextlib import AsyncExitStack, asynccontextmanager
from typing import Any

import uvicorn
from mcp import types
from mcp.server.lowlevel import Server
from mcp.server.stdio import stdio_server
from mcp.server.streamable_http_manager import StreamableHTTPSessionManager
from mcp.server.transport_security import TransportSecuritySettings
from starlette.applications import Starlette
from starlette.routing import Mount

from llmprogram.LLMProgram import LLMProgram
from llmprogram.program_files import program_files


@asynccontextmanager
async def program_server(directory: str, **options: Any):
    server = Server("llmprogram")
    programs = {}
    tools = []
    async with AsyncExitStack() as stack:
        for path in program_files(directory):
            program = await stack.enter_async_context(LLMProgram(str(path), **options))
            cfg = program.config
            name = cfg["name"]
            if name in programs:
                raise ValueError(f"Duplicate program name {name!r} in {path}")
            programs[name] = program
            tools.append(
                types.Tool(
                    name=name,
                    description=cfg.get("description"),
                    inputSchema=cfg["input_schema"],
                    outputSchema=cfg["output_schema"],
                )
            )

        @server.list_tools()
        async def list_tools():
            return tools

        @server.call_tool()
        async def call_tool(name: str, arguments: dict):
            result = await programs[name](**arguments)
            # The runtime appends a database log ID after validating the model's output.
            if "log_id" not in programs[name].config["output_schema"].get("properties", {}):
                result = {k: v for k, v in result.items() if k != "log_id"}
            return result

        yield server


async def serve(directory: str, http: bool, **options: Any) -> None:
    async with program_server(directory, **options) as server:
        if http:
            manager = StreamableHTTPSessionManager(
                server,
                security_settings=TransportSecuritySettings(
                    enable_dns_rebinding_protection=True,
                    allowed_hosts=["localhost:*", "127.0.0.1:*"],
                    allowed_origins=["http://localhost:*", "http://127.0.0.1:*"],
                ),
            )
            app = Starlette(routes=[Mount("/mcp", app=manager.handle_request)])
            async with manager.run():
                await uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=8000)).serve()
        else:
            async with stdio_server() as (reader, writer):
                await server.run(reader, writer, server.create_initialization_options())
