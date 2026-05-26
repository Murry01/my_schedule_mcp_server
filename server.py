from mcp.server.fastmcp import FastMCP

from tools.project_tools import register_project_tools
from tools.activity_tools import register_activity_tools
from tools.wbs_tools import register_wbs_tools
from tools.relationship_tools import register_relationship_tools
from tools.analysis_tools import register_analysis_tools


mcp = FastMCP("custom-p6xer-mcp-server")


register_project_tools(mcp)
register_activity_tools(mcp)
register_wbs_tools(mcp)
register_relationship_tools(mcp)
register_analysis_tools(mcp)


if __name__ == "__main__":
    mcp.run()