import asyncio
import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
import selectors
import uuid
import langchain_core
from typing import Any
from langchain.messages import RemoveMessage
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_core.messages import HumanMessage, SystemMessage , ToolMessage , AIMessage
from langgraph.graph import START,END,StateGraph
from langchain.chat_models import init_chat_model
from dotenv import load_dotenv
from typing_extensions import Annotated
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.store.postgres import AsyncPostgresStore
from langgraph.types import interrupt , Command
from langchain_community.agent_toolkits.file_management.toolkit import FileManagementToolkit
from langchain_core.tools.structured import StructuredTool
from astream_consume import consume_all,consume_subgraphs,consume_values
from langgraph.store.base import IndexConfig
from langchain_huggingface import HuggingFaceEmbeddings
from variant_message_state import WeatherState , ExtendedMessagesState, RailwayState , MapState , WebSearchState
from various_prompts import summery_promt,ReAct_system_prompt
from sub_agent_sub_graph_factory import build_sub_agent

#you may set the token threshold of summerize here
SUMERIZE_GAP_TOKENWISE = 10 * 10000
FLUSH_HISTORY_TOKENWISE = 60 * 10000
#how many recent chats to reserve when flushing out chat history
RESERVE_MESSAGE_ROUND = 2

load_dotenv()
# to fill in your llm api key here, the llms defaultly used here are nothing else but deepseek v4 pro
# actually, they are all recorded in the .env file
WEATHER_AGENT_DEEPSEEK_API_KEY = os.getenv("WEATHER_AGENT_DEEPSEEK_API_KEY")
MAIN_AGENT_DEEPSEEK_API_KEY = os.getenv("MAIN_AGENT_DEEPSEEK_API_KEY")
RAILWAY_AGENT_DEEPSEEK_API_KEY = os.getenv("RAILWAY_AGENT_DEEPSEEK_API_KEY")
MAP_AGENT_DEEPSEEK_API_KEY = os.getenv("MAP_AGENT_DEEPSEEK_API_KEY")
WEB_AGENT_DEEPSEEK_API_KEY = os.getenv("WEB_AGENT_DEEPSEEK_API_KEY")

print("Debug Mark : before bge_embeddings ")

# model used for embedding for semantic similarity searching
bge_embeddings = HuggingFaceEmbeddings(
    model_name="BAAI/bge-m3", # I use bge-m3 here, you may change to something else
    model_kwargs={
        "device": "cpu",
        "local_files_only": True, # disable the ping to hugging-face hub every time the program runs
        },            
    encode_kwargs={"normalize_embeddings": True},
    cache_folder = r"", # the path to your local model
)

print("Debug Mark : after bge_embeddings ")

#______________________________________ mcp_clients ______________________________________
weather_client = MultiServerMCPClient(
    {
        "caiyun_weather_search": {
            "command": "python",
            "args": [" PATH:\\To\\caiyun_weather_mcp.py"], #path of the caiyun_weather_mcp.py
            "transport" : "stdio"
        },
        "juhe_weather_search" :{
            "transport":"http",
            "url":"https://mcp.juhe.cn/mcp" # please go to the website to claim your api, this web along won`t work
        }
    }
)
map_client = MultiServerMCPClient(
    {
        "map_consult": {
            "command": "python",
            "args": ["C:\\Path\\To\\gaode_map_mcp.py"],# path of gaode_map_mcp.py
            "transport" : "stdio"
        },
    }
)
railway_client = MultiServerMCPClient(
    {
        "12306": {
            "transport": "http",
            "url": "http://localhost:8000/mcp", # 12306 docker runs locally, I uses drfccv/mcp-server-12306:latest
        },
    }
)
web_search_client = MultiServerMCPClient(
    {
        "web_search": {
            "transport": "http",
            "url": "http://localhost:8888/mcp", # web_search docker runs locally
        },# I use searXNG here, which is quite some troublesome work to set up
    }# you may claim some api from Bing or Google directly, which is much more easier
)


#______________________________________ main_model _________________________________________________________________________________
main_model = init_chat_model(
    model="deepseek:deepseek-v4-pro",
    api_key = MAIN_AGENT_DEEPSEEK_API_KEY,
)# different api key for different model (agent) to retain KV Cache

main_system_prompt = """
You are a main agent.
You have four subagent: weather_agent, railway_agent,web_search_agent and  map_agent at your disposal.
You may not invoke the same sub-agent multiple times in a single message.
"""

#______________________________________ weather_model ______________________________________________________________
weather_model = init_chat_model(
    model="deepseek:deepseek-v4-pro",
    api_key = WEATHER_AGENT_DEEPSEEK_API_KEY,
)
railway_model = init_chat_model(
    model="deepseek:deepseek-v4-pro",
    api_key = RAILWAY_AGENT_DEEPSEEK_API_KEY,
)
web_search_model = init_chat_model(
    model="deepseek:deepseek-v4-pro",
    api_key = WEB_AGENT_DEEPSEEK_API_KEY,
)
map_model = init_chat_model(
    model="deepseek:deepseek-v4-pro",
    api_key = WEATHER_AGENT_DEEPSEEK_API_KEY,
)
weather_agent_system_prompt = """
You are a weather query agent.
"""
railway_agent_system_prompt = """
You are a railway info agent.
"""
web_search_agent_system_prompt ='''
You are a web search agent.
'''
map_agent_system_prompt='''
You are a map info agent.
'''

#______________________________________ postgres_conn_string ______________________________________
postgres_conn_string =  "postgresql://postgres:your_passwd@localhost:5432/postgres"
# set your PostgresSQL port and passwd here, get the docker container version of postgres directly will save some work
# windows user may come across "CREATE EXTENSION vector;"  issue of postgres

#______________________________________ make_sub_agent_tool ______________________________________
def make_sub_agent_tool(name: str, description: str) -> StructuredTool:
    async def fake_function(instruction: Annotated[str , "用自然语言描述你要委托给子 agent 的任务"]) -> str:
        pass
    return StructuredTool.from_function(
        name=name,
        description=description,
        coroutine=fake_function,          
    )
sub_agent_specs = [
    {
        "name": "weather_agent",
        "description": "天气查询子agent。能够查询指定地域的实时天气，逐小时天气，未来三天天气，以及天气预警。",
    },
    {
        "name": "railway_agent",
        "description": "铁路票务车次相关信息查询子agent。给定出发地和目的地后，默认只搜索直达车次。考虑中转，最好明确给出中转城市",
    },
    {
        "name": "web_search_agent",
        "description": "联网搜索子agent。将你需要联网搜索的内容和需要注意的事项 告诉他即可。",
    },
    {
        "name": "map_agent",
        "description": "地图信息查询子agent。可以查询骑行，公共交通，驾车（网约车）等多种行程实现方式的价格、路程、时长等，还可以查询购物，美食以及风景名胜地点，",
    },
]
sub_agent_tools = [
    make_sub_agent_tool(**spec) for spec in sub_agent_specs
]

#______________________________________ file_edit_tool ___________________________________________________________________
agent_work_dir = r"" # regulate your agent work space here ( a path) where agent may manipulate files in his way
file_toolkit = FileManagementToolkit(root_dir= agent_work_dir)
file_tools = file_toolkit.get_tools()
file_tools_by_name = {tool.name : tool for tool in file_tools}

#______________________________________ TheWorld ___________________________________________________________________
async def TheWorld(user_input : dict[str,Any],
                   thread_id_config : dict[str,Any], 
                   store_namespace : tuple[str]):
    async with (
        AsyncSqliteSaver.from_conn_string("agent_memory.sqlite") as thread_checkpoint,
        AsyncPostgresStore.from_conn_string(
            postgres_conn_string,
            index=IndexConfig(
                embed=bge_embeddings,  
                dims=1024,              
                fields=["$"],         
            )
        ) as store
    ):
        await store.setup()

        sub_agent_dict = {}
#______________________________________ weather_subgraph ______________________________________
        weather_tools = await weather_client.get_tools() 
        weather_agent = build_sub_agent(
            sub_agent_name= "weather_agent",
            model= weather_model,
            agent_system_prompt= weather_agent_system_prompt,
            tools= weather_tools,
            state_key_str= "weather_messages",
            state_type= WeatherState,
        )
        sub_agent_dict = sub_agent_dict | {"weather_agent" : weather_agent}
#______________________________________ railway_subgraph ______________________________________
        railway_tools = await railway_client.get_tools() 
        railway_agent = build_sub_agent(
            sub_agent_name= "railway_agent",
            model= railway_model,
            agent_system_prompt= railway_agent_system_prompt,
            tools= railway_tools,
            state_key_str= "railway_messages",
            state_type= RailwayState,
        )
        sub_agent_dict = sub_agent_dict | {"railway_agent" : railway_agent}
#______________________________________ map_subgraph ______________________________________
        map_tools = await map_client.get_tools() 
        map_agent = build_sub_agent(
            sub_agent_name= "map_agent",
            model= map_model,
            agent_system_prompt= map_agent_system_prompt,
            tools= map_tools,
            state_key_str= "map_messages",
            state_type= MapState,
        )
        sub_agent_dict = sub_agent_dict | {"map_agent" : map_agent}
#______________________________________ web_search_subgraph ______________________________________
        web_search_tools = await web_search_client.get_tools() 
        web_search_agent = build_sub_agent(
            sub_agent_name= "web_search_agent",
            model= web_search_model,
            agent_system_prompt= web_search_agent_system_prompt,
            tools= web_search_tools,
            state_key_str= "web_search_messages",
            state_type= WebSearchState,
        )
        sub_agent_dict = sub_agent_dict | {"web_search_agent" : web_search_agent}


#______________________________________ main_graph _____________________________________________________________________________
#______________________________________ main_graph _____________________________________________________________________________
#______________________________________ main_graph _____________________________________________________________________________
#______________________________________ main_graph _____________________________________________________________________________
#______________________________________ memory_tools _____________________________________________________________________________
        @langchain_core.tools.tool
        async def write_memory (
            subject : Annotated[str , "What this memory is about (the subject)"],
            content: Annotated[str , "The plain content of the memory"],
        )-> str:
            """
            用于写入记忆，可以写入用户偏好，重要知识，或者任何你认为需要长期存储，需要时复用的信息。
            支持一轮会话多次调用该工具
            """
            await store.aput(store_namespace , str(uuid.uuid4()) , {subject : content})
            return "write_in success"

        @langchain_core.tools.tool
        async def read_memory (
            query: Annotated[str , "what memory you want to read about?"],
            number_of_retrieval : Annotated[int , "how many semantic-similar memories to return"]
        )-> str:
            """
            用于读取记忆，给出你想要读取什么记忆（采用语义相似匹配（Maximun Inner Product Search））
            支持一轮会话多次调用该工具
            """
            outcome = await store.asearch(store_namespace , query= query , limit= number_of_retrieval)
            memories = ""
            for piece in outcome:
                for key,value in piece.value.items():
                    memories = memories + "\n" + key + ":" + value
            return memories
        memory_tools = [write_memory , read_memory]
        main_nonagent_tools_by_name = {tool.name : tool for tool in memory_tools} | file_tools_by_name
        main_model_with_tools = main_model.bind_tools(sub_agent_tools + file_tools + memory_tools)

#______________________________________ main_graph ______________________________________________________________________
        main_agent_builder = StateGraph(ExtendedMessagesState)

#______________________________________ to_merge_memory ______________________________________________________________________
        async def is_human_msg_or_not (state : ExtendedMessagesState):
            human_message = state["messages"][-1]
            if not isinstance(human_message , HumanMessage):
                print("\n" + "-" * 60 + "\nAin`t Human Message\n" + "-" * 60)
                return "call_main_llm"
            else:
                return "extract_human_message"
            
        async def extract_human_message (state :ExtendedMessagesState):
            human_message = state["messages"][-1]
            return {"messages" : [RemoveMessage(id = human_message.id) ],
                    "extracted_human_message" : human_message.content }
        async def merge_human_message_with_memory ( state: ExtendedMessagesState):
            human_message_content = state["extracted_human_message"]
            retrieved_memory = await read_memory.coroutine(
                query = human_message_content , number_of_retrieval = 3)
            if retrieved_memory:
                human_message = HumanMessage(content=
                                         "用户此次发送的信息如下：\n" + human_message_content
                                         + "\n与用户此次发送信息相关联的记忆如下：" + retrieved_memory + "\n")
            else:
                human_message = HumanMessage(content= human_message_content)
            return {"messages" : [human_message]}

#______________________________________ to_summerize ______________________________________________________________________
        async def period_summerize_evaluate(state:ExtendedMessagesState):
            msg_list = state["messages"]
            last_ai_msg = None
            for message_iter in range( len(msg_list) - 1 , -1 , -1):
                msg_here = msg_list[message_iter]
                if isinstance(msg_here , AIMessage):
                    last_ai_msg = msg_here
                    break
            if not last_ai_msg:
                return Command(goto= "merge_human_message_with_memory")
            else:
                usage_metadata = last_ai_msg.usage_metadata or {}
                usage_count = usage_metadata.get("total_tokens",0)
                if not usage_count:
                    print("_" * 60 + "\n Token 计数获取失败！\n" + "_" * 60)
                if usage_count >= FLUSH_HISTORY_TOKENWISE:
                    print(f"会话历史的token总数达到{usage_count}")
                    return Command(goto = "final_summerization_prompt")
                
                summerize_thresh_hold = state.get("next_summerize_thresh_hold",SUMERIZE_GAP_TOKENWISE)
                if usage_count >= summerize_thresh_hold:
                    print(f"会话历史的token总数达到{usage_count}")
                    return Command(
                        goto = "period_summerization_prompt", 
                        update = {"next_summerize_thresh_hold" : summerize_thresh_hold + SUMERIZE_GAP_TOKENWISE}
                        ) 
                else:
                    return Command(goto = "merge_human_message_with_memory")
                
        async def period_summerization_prompt(state:ExtendedMessagesState):
            return {"messages" : [    HumanMessage(
                content = "请对上一次阶段性总结以来所发生的所有新的对话内容进行一次新的阶段性总结。\n"
                + "回答中请用<对话内容阶段性总结>\n为开始（标志着总结开始），以\n</对话内容阶段性总结>为结束（标志总结结束）\n"
                + "为未来的阶段性总结给出明确分割点" + "\n##重要## 在本次回答中你不应当调用任何工具"
                )    ]    }

        async def final_summerization_prompt(state : ExtendedMessagesState):
            return {"messages" : [   HumanMessage(content= summery_promt)   ]}
        
        async def final_history_flush (state: ExtendedMessagesState):
            reserve_msg_rounds = RESERVE_MESSAGE_ROUND
            msg_list = state["messages"]
            len_msg_list = len(msg_list)
            beginning_human_iter = 0
            print(f"到目前会话记录已经有{len_msg_list}条，开始执行替换")
            for msg_iter in range(len_msg_list -1 , -1 , -1):
                if isinstance(msg_list[msg_iter] , HumanMessage):
                    reserve_msg_rounds -= 1
                    if not reserve_msg_rounds:
                        beginning_human_iter = msg_iter
                        break
            if beginning_human_iter <= 0:
                return {}
            return {"messages" : [RemoveMessage(id = msg.id) for msg in msg_list[0 : beginning_human_iter]]}

        async def should_continue_main_summery_period(state:ExtendedMessagesState):
            if state["messages"][-1].tool_calls:
                return "kill_tools_period"
            else:
                return "merge_human_message_with_memory"
        async def should_continue_main_summery_final(state:ExtendedMessagesState):
            if state["messages"][-1].tool_calls:
                return "kill_tools_final"
            else:
                return "final_history_flush"
        async def kill_tool(state: ExtendedMessagesState):
            result = []
            for tool_call in state["messages"][-1].tool_calls:
                tool_name = tool_call["name"]
                observation = "Tool call is not allowed during the stage of making summerization."
                result.append(ToolMessage(
                    content=observation,
                    tool_call_id=tool_call["id"],
                    name = tool_name
                    ))
            return {"messages": result}

#______________________________________ main_graph _______________________________________________________________________________________________________________
        async def call_main_llm (state: ExtendedMessagesState ):
            existing = state.get("messages", [])
            concate_sys_messages = (
                [SystemMessage(content= main_system_prompt + ReAct_system_prompt)]
                + existing
                )

            response = await main_model_with_tools.ainvoke(concate_sys_messages )
            return {"messages" : [response] }
        
        (
            main_agent_builder
            .add_node(extract_human_message)
            .add_node(call_main_llm)
            .add_node("kill_tools_period",kill_tool)
            .add_node("kill_tools_final",kill_tool)
            .add_node(period_summerize_evaluate)
            .add_node(period_summerization_prompt)
            .add_node("period_summerization",call_main_llm)
            .add_node(final_summerization_prompt)
            .add_node("final_summerization",call_main_llm)
            .add_node(final_history_flush)
            .add_node(merge_human_message_with_memory)
            .add_conditional_edges(START , is_human_msg_or_not)
            .add_edge("extract_human_message","period_summerize_evaluate")

#______________________________________ period_summerization _______________________________________________________________________________________________________________
            .add_edge("period_summerization_prompt","period_summerization")
            .add_conditional_edges("period_summerization" , should_continue_main_summery_period,["kill_tools_period","merge_human_message_with_memory"])
            .add_edge("kill_tools_period","period_summerization")

#______________________________________ final_summerization _______________________________________________________________________________________________________________
            .add_edge("final_summerization_prompt","final_summerization")
            .add_conditional_edges("final_summerization" , should_continue_main_summery_final,["kill_tools_final","final_history_flush"])
            .add_edge("kill_tools_final","final_summerization")
            .add_edge("final_history_flush","merge_human_message_with_memory")

            .add_edge("merge_human_message_with_memory" , "call_main_llm")

        )
        
        async def delegate_instructions( state : ExtendedMessagesState):
            instructions_for_subagents = {}
            instructions_ids = {}
            for agent_call in state["messages"][-1].tool_calls:
                agent_name = agent_call["name"]
                if agent_name in main_nonagent_tools_by_name:
                    continue
                instruction = agent_call["args"]
                instruction_id = agent_call["id"]

                instructions_for_subagents[agent_name] = instruction
                instructions_ids[agent_name] = instruction_id

            return {
                "instructions_for_subagents" : instructions_for_subagents,
                "instructions_ids" : instructions_ids,
            }
        
        async def route_to_func( state : ExtendedMessagesState):
            node_list = []
            tool_node_bool = False
            for agent_call in state["messages"][-1].tool_calls:
                agent_name = agent_call["name"]
                if agent_name in main_nonagent_tools_by_name:
                    tool_node_bool = True
                    continue
                node_list.append(agent_name)
            if tool_node_bool:
                node_list.append("tool_node_front")
            if not node_list:
                return "query_to_produce_html"
            else:
                return node_list

        async def consume_submitted_reports(state : ExtendedMessagesState):
            tool_message_list_to_return = []
            reports_dict = state.get("subagents_reports_submit", {})
            for agent_name , report in reports_dict.items():
                if report:
                    tool_message_list_to_return.append(
                        ToolMessage(
                            tool_call_id = state["instructions_ids"][agent_name],
                            status = "success",
                            content = report,
                            name = agent_name,
                        )
                    )
            initialized_reports_dict = { agent_name : None for agent_name in reports_dict}
            return {"messages" : tool_message_list_to_return,
                    "subagents_reports_submit" : initialized_reports_dict}
        
        async def query_to_produce_html( state : ExtendedMessagesState):
            user_opinion = interrupt("\n\n" + "_" * 90 + "\n你需要对所给内容输出一份html文件吗？（回答yes或者no）")
            if user_opinion == "yes":
                return Command(
                    update= {"messages" : [HumanMessage(
                        content= "不错，请把你的回答输出为一份html文件，使用你所拥有的FileTools，自拟文件名。"
                        )]},
                    goto = "produce_html_call_llm",
                )
            else:
                return Command(goto = END)
            
        async def produce_html_call_llm( state : ExtendedMessagesState):
            existing = state.get("messages", [])
            concate_sys_messages = (
                [SystemMessage(content= main_system_prompt + ReAct_system_prompt)]
                + existing
                )
            response = await main_model_with_tools.ainvoke(concate_sys_messages )
            return {"messages" : [response] }
        
        async def tool_node(state: ExtendedMessagesState):
            result = []
            for tool_call in state["messages"][-1].tool_calls:
                tool_name = tool_call["name"]
                if tool_name not in main_nonagent_tools_by_name:
                    continue
                tool = main_nonagent_tools_by_name[tool_name]
                observation = await tool.ainvoke(tool_call["args"])
                result.append(ToolMessage(
                    content=observation,
                    tool_call_id=tool_call["id"],
                    name = tool_name
                    ))
            return {"messages": result}

        async def should_continue_main(state:ExtendedMessagesState):
            if state["messages"][-1].tool_calls:
                return "tool_node"
            else:
                return END
        
        list_of_str_subgraphs = [tool.name for tool in sub_agent_tools]

        main_agent_builder.add_node(query_to_produce_html)
        main_agent_builder.add_node(produce_html_call_llm)
        main_agent_builder.add_node(tool_node)

        main_agent_builder.add_node(delegate_instructions)
        main_agent_builder.add_node(consume_submitted_reports)
        main_agent_builder.add_node("tool_node_front" , tool_node)
        for name,subgraph in sub_agent_dict.items():
            main_agent_builder.add_node(name,subgraph)
        main_agent_builder.add_edge("call_main_llm" , "delegate_instructions")
        main_agent_builder.add_conditional_edges("delegate_instructions" , route_to_func )
        for node in list_of_str_subgraphs:
            main_agent_builder.add_edge(node , "consume_submitted_reports")
        main_agent_builder.add_edge("tool_node_front","consume_submitted_reports")
        main_agent_builder.add_edge("consume_submitted_reports","call_main_llm")

        main_agent_builder.add_conditional_edges("produce_html_call_llm" , should_continue_main )
        main_agent_builder.add_edge("tool_node","produce_html_call_llm")

        main_agent = main_agent_builder.compile(checkpointer= thread_checkpoint , store = store)

        while True:

            stream = await main_agent.astream_events(input = user_input , config = thread_id_config , version="v3")
            await asyncio.gather(consume_all(stream), consume_values(stream),consume_subgraphs(stream))
            
            if not await stream.interrupted():
                final_state = await stream.output()
                return str(final_state)
            interrupt_info = (   await stream.interrupts()  )[0].value
            user_response = input(interrupt_info)
            user_input = Command(resume = user_response)

#type in your message to send to the agent here
#change the thread_id to change the chat history you use
#_______________________________________________________________________________________________________________________________
#_________________________________________ config ______________________________________________________________________________
thread_id_config = {"configurable" : {"thread_id" : "your chat thread name"}}
user_input = {
    "messages" : [HumanMessage(content = """
    
Type in your message here.

""")],
    "instructions_for_subagents": {},
    "instructions_ids": {},
    "subagents_reports_submit": {},
}
store_namespace = ("Your user name here", "Your memory subject here")
#_________________________________________ config ________________________________________________________
#_________________________________________________________________________________________________________

agent_response = asyncio.run(
    TheWorld(
        user_input= user_input,
        thread_id_config= thread_id_config,
        store_namespace=store_namespace,
    ),
    loop_factory=lambda: asyncio.SelectorEventLoop(selectors.SelectSelector())
)
