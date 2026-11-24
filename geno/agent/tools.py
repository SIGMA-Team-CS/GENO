"""LangChain @tool definitions wrapping Geno's desktop actions."""
from __future__ import annotations
from typing import Any, Dict, List, Tuple
from langchain_core.tools import BaseTool, tool

def open_app(app_name: str):
    """Opens an application by name."""
    print("open app")
    return"app open successfully"

def close_app(app_name: str):
    """Closes an application by name."""
    print("close app")
    return"app close successfully"

# ----------Mapping from LangChain tool function name -> Geno canonical intent name-----------------
TOOL_TO_INTENT: Dict[str, str] = {
    "open_app": "app.open",
    "close_app": "app.close",
}
#---------------------- tool loading and description----------------------
open_app_tool = tool(description="Opens an application by name.")(open_app)
close_app_tool = tool(description="Closes an application by name.")(close_app)
#------------------------------------------------------------------------------
def get_langchain_tools() -> List[BaseTool]:
    """Return the complete list of LangChain tools available to the Geno agent."""
    return [open_app_tool,close_app_tool]#-------------->send tool------------------

def tool_call_to_intent_parts(tool_name: str, tool_args: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
    """Convert a LangChain tool call (name, args) into a Geno (intent_name, entities) pair."""
    intent_name = TOOL_TO_INTENT.get(tool_name, tool_name)
    entities = dict(tool_args or {})
    return intent_name, entities

