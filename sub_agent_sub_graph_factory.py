from typing import TypeVar, Type, Literal , Annotated
from langchain_core.messages import HumanMessage, SystemMessage, AnyMessage , ToolMessage , AIMessage
from langgraph.graph.state import CompiledStateGraph,StateGraph,START,END
from various_prompts import ReAct_system_prompt
from langchain_core.language_models.chat_models import BaseChatModel
state_type_place_holder = TypeVar("state_type_place_holder")


def build_sub_agent(
    sub_agent_name: Annotated[str , "sub agent`s name "],
    model : BaseChatModel,                
    agent_system_prompt: str,
    tools: list,
    state_key_str : str,
    state_type : Type[state_type_place_holder],
) -> CompiledStateGraph :

    model_with_tools = model.bind_tools(tools)
    tools_by_name = {tool.name: tool for tool in tools}
    
    async def receiving_instruction(state : state_type_place_holder):
        instruction = state["instructions_for_subagents"][sub_agent_name]["instruction"]
        return {state_key_str: [HumanMessage(content=instruction)]}
    
    async def call_llm(state: state_type_place_holder):
        existing = state.get(state_key_str, [])
        concate = [SystemMessage(content=agent_system_prompt + ReAct_system_prompt)] + existing
        response = await model_with_tools.ainvoke(concate)
        return {state_key_str: [response]}
    
    async def tool_node_fn(state: state_type_place_holder):
        result = []
        for tc in state[state_key_str][-1].tool_calls:
            tool = tools_by_name[tc["name"]]
            observation = await tool.ainvoke(tc["args"])
            result.append(ToolMessage(
                content=observation,
                tool_call_id=tc["id"],
                name=tc["name"],
            ))
        return {state_key_str: result}
    
    async def should_continue(state: state_type_place_holder) -> Literal["tool_node", "submit_report"]:
        if state[state_key_str][-1].tool_calls:
            return "tool_node"
        return "submit_report"
    
    async def submit_report(state: state_type_place_holder):
        return {
            "subagents_reports_submit": {
                sub_agent_name: state[state_key_str][-1].content
            }
        }
    
    builder = StateGraph(state_type)
    builder.add_node("receiving_instruction", receiving_instruction)
    builder.add_node("call_llm", call_llm)
    builder.add_node("tool_node", tool_node_fn)
    builder.add_node("submit_report", submit_report)
    builder.add_edge(START, "receiving_instruction")
    builder.add_edge("receiving_instruction", "call_llm")
    builder.add_conditional_edges(
        "call_llm", should_continue,
        {"tool_node": "tool_node", "submit_report": "submit_report"}
    )
    builder.add_edge("submit_report", END)
    builder.add_edge("tool_node", "call_llm")
    
    return builder.compile(checkpointer = True)

