import os

from google.adk.tools import McpToolset
from google.adk.tools.mcp_tool import StreamableHTTPConnectionParams

GOOGLE_MAPS_API_KEY = os.environ.get(
    "GOOGLE_MAPS_API_KEY",
    os.environ.get("GOOOGLE_MAPS_API_KEY", ""),
)

maps_toolset = McpToolset(
    connection_params=StreamableHTTPConnectionParams(
        url="https://mapstools.googleapis.com/mcp",
        headers={"X-Goog-Api-Key": GOOGLE_MAPS_API_KEY},
        timeout=10.0,
    ),
    tool_filter=["search_places"]
)
