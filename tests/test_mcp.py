"""Actual SDK client -> subprocess -> stdio server -> validated inference."""

import asyncio
from pathlib import Path
import sys

from mcp.client import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client

from modelport.engine import Registry
from modelport.schemas import PredictRequest

ROOT = Path(__file__).resolve().parent.parent
ROW = {"tenure_months": 12, "monthly_spend": 85.0, "support_tickets": 3,
       "usage_minutes": 1500.0, "contract_monthly": True}


def test_real_stdio_tools_predict_identically_and_reject_unauthorized_calls():
    async def exercise():
        params = StdioServerParameters(command=sys.executable,
            args=["-m", "modelport.mcp_server"], cwd=str(ROOT), env={"PYTHONPATH": str(ROOT)})
        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write, read_timeout_seconds=10) as session:
                await session.initialize()
                tools = (await session.list_tools()).tools
                assert {t.name for t in tools} == {"predict", "model_info"}
                assert all(t.annotations.read_only_hint for t in tools)
                for version in ("v1", "v2"):
                    request = {"model_version": version, "instances": [ROW]}
                    result = await session.call_tool("predict", {"request": request})
                    assert not result.is_error
                    assert result.structured_content == Registry().predict(PredictRequest.model_validate(request))
                    info = await session.call_tool("model_info", {"model_version": version})
                    assert not info.is_error
                    assert info.structured_content["model_sha256"] == Registry().info(version)["model_sha256"]
                bad_version = await session.call_tool("model_info", {"model_version": "../../secret"})
                assert bad_version.is_error
                bad_row = await session.call_tool("predict", {"request": {
                    "model_version": "v1", "instances": [{**ROW, "usage_minutes": -1}]}})
                assert bad_row.is_error
                unknown = await session.call_tool("execute_shell", {"command": "echo unauthorized"})
                assert unknown.is_error
    asyncio.run(asyncio.wait_for(exercise(), timeout=30))
