"""Official MCP SDK, local stdio only. Exactly two read-only tools."""

import json
import sys

from mcp.server import MCPServer
from mcp.types import ToolAnnotations

from .engine import Registry
from .schemas import ModelInfo, PredictRequest, PredictResponse, Version

registry = Registry()
server = MCPServer("ModelPort", version="0.1.0", log_level="WARNING",
                   instructions="Synthetic predictive scoring only. No commands, paths, network access or model changes.")
READ_ONLY = ToolAnnotations(readOnlyHint=True, destructiveHint=False, idempotentHint=True, openWorldHint=False)


@server.tool(annotations=READ_ONLY, structured_output=True)
def predict(request: PredictRequest) -> PredictResponse:
    """Score 1–64 synthetic account records with fixed v1 or v2. Not a real churn decision."""
    sys.stderr.write(json.dumps({"event": "tool_call", "tool": "predict", "outcome": "validated"}) + "\n")
    return PredictResponse.model_validate(registry.predict(request))


@server.tool(annotations=READ_ONLY, structured_output=True)
def model_info(model_version: Version) -> ModelInfo:
    """Return a fixed model's release hash, feature contract and synthetic-data provenance."""
    sys.stderr.write(json.dumps({"event": "tool_call", "tool": "model_info", "outcome": "validated"}) + "\n")
    return ModelInfo.model_validate(registry.info(model_version))


if __name__ == "__main__":
    server.run(transport="stdio")
