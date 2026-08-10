from langchain_core.messages import HumanMessage, SystemMessage, AnyMessage , ToolMessage , AIMessage
from typing_extensions import Annotated,Literal,Any
from langgraph.graph import MessagesState,START,END,StateGraph
from langgraph.graph.message import add_messages


def merge_dicts(left: dict, right: dict) -> dict:
    """合并两个 dict，right 覆盖 left 中同名的 key。"""
    return {**left, **right}

class WeatherState():
    weather_messages : Annotated[list[AnyMessage],add_messages]
    subagents_reports_submit : Annotated[dict[str, Any], merge_dicts]
    instructions_for_subagents : Annotated[dict[str, Any], merge_dicts]

class RailwayState():
    railway_messages : Annotated[list[AnyMessage],add_messages]
    subagents_reports_submit : Annotated[dict[str, Any], merge_dicts]
    instructions_for_subagents : Annotated[dict[str, Any], merge_dicts]

class MapState():
    map_messages : Annotated[list[AnyMessage],add_messages]
    subagents_reports_submit : Annotated[dict[str, Any], merge_dicts]
    instructions_for_subagents : Annotated[dict[str, Any], merge_dicts]

class WebSearchState():
    web_search_messages : Annotated[list[AnyMessage],add_messages]
    subagents_reports_submit : Annotated[dict[str, Any], merge_dicts]
    instructions_for_subagents : Annotated[dict[str, Any], merge_dicts]
    
class ExtendedMessagesState(MessagesState):
    subagents_reports_submit : Annotated[dict[str, Any], merge_dicts]
    instructions_for_subagents : Annotated[dict[str, Any], merge_dicts]
    instructions_ids : Annotated[dict[str, Any], merge_dicts]
    extracted_human_message : str
    next_summerize_thresh_hold : int