"""Discover and invoke the locally running Lumi MCP tool."""

import asyncio
import json

from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client


async def main() -> None:
    async with streamable_http_client("http://127.0.0.1:18765/mcp") as (read, write, _):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools = await session.list_tools()
            for tool in tools.tools:
                print("工具名称:", tool.name)
                print("工具说明:", tool.description)
                print("输入格式:", json.dumps(tool.inputSchema, ensure_ascii=False, indent=2))
            result = await session.call_tool(
                "search_knowledge_base", {"query": "退款多久到账", "top_k": 3}
            )
            print("调用结果:")
            for item in result.content:
                if getattr(item, "text", None):
                    print(item.text)
            if result.isError:
                raise RuntimeError("MCP 工具调用失败")


if __name__ == "__main__":
    asyncio.run(main())
