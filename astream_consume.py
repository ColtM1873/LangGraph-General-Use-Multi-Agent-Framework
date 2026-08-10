async def consume_all(stream):
    """主图（主 agent）的文本流"""
    async for message in stream.messages:
        async for token in message.text:
            print(token, end="", flush=True)

async def consume_subgraphs(stream):
    """子图（子 agent）的文本流"""
    async for subgraph in stream.subgraphs:
        print(f"\n\n── 🧩 子agent [{subgraph.graph_name}] 开始 ──")
        async for message in subgraph.messages:
            async for token in message.text:
                print(token, end="", flush=True)

async def consume_values(stream):
    """除了 tool 结果，也在这里打印完整的 tool call"""
    seen_tool_ids = set()  # 防止同一条 message 打印多次
    async for snapshot in stream.values:
        msgs = snapshot.get("weather_messages", []) or snapshot.get("messages", [])
        if not msgs:
            continue
        last = msgs[-1]
        if hasattr(last, "type"):
            if last.type == "tool":
                print(f"\n✅ Tool 结果: {str(last.content)[:300]}")
            elif last.type == "ai" and hasattr(last, "tool_calls") and last.tool_calls:
                for tc in last.tool_calls:
                    tid = tc.get("id", "")
                    if tid and tid not in seen_tool_ids:
                        seen_tool_ids.add(tid)
                        print(f"\n🔧 Tool: {tc['name']}")
                        print(f"   参数: {tc['args']}")