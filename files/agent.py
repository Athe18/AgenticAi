"""
Tool-calling AI agent with LangGraph + Groq (ReAct-style loop).

Setup:
    pip install langgraph langchain-groq langchain-core
    export GROQ_API_KEY="your_key_here"
"""

import ast
import operator
from typing import Annotated, TypedDict

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_core.tools import tool
from langchain_groq import ChatGroq
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

# ---------------------------------------------------------------------------
# 1. Tool: a calculator (safe AST evaluation instead of eval())
# ---------------------------------------------------------------------------
_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
    ast.USub: operator.neg,
}


def _eval(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.left), _eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.operand))
    raise ValueError("Unsupported expression")


@tool
def calculator(expression: str) -> str:
    """Evaluate a math expression such as '12 * (3 + 4) / 2'.
    Supports + - * / ** % and parentheses."""
    try:
        return str(_eval(ast.parse(expression, mode="eval").body))
    except Exception as e:
        return f"Error: {e}"


tools = [calculator]

# ---------------------------------------------------------------------------
# 2. Model: Groq-hosted Llama, with the tool bound to it
# ---------------------------------------------------------------------------
llm = ChatGroq(model="openai/gpt-oss-20b", temperature=0)
llm_with_tools = llm.bind_tools(tools)


# ---------------------------------------------------------------------------
# 3. State: message history (add_messages appends rather than overwrites)
# ---------------------------------------------------------------------------
class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


# ---------------------------------------------------------------------------
# 4. Nodes
# ---------------------------------------------------------------------------
SYSTEM_PROMPT = SystemMessage(
    content=(
        "You are a helpful assistant. Use the calculator tool for any arithmetic. "
        "Reply in plain text only: no LaTeX, no markdown, no special formatting."
    )
)


def chatbot(state: AgentState) -> dict:
    response = llm_with_tools.invoke([SYSTEM_PROMPT] + state["messages"])
    return {"messages": [response]}


tool_node = ToolNode(tools)


# ---------------------------------------------------------------------------
# 5. Conditional edge: loop to tools if the model requested a tool call
# ---------------------------------------------------------------------------
def should_continue(state: AgentState) -> str:
    last = state["messages"][-1]
    return "tools" if getattr(last, "tool_calls", None) else END


# ---------------------------------------------------------------------------
# 6. Build the graph
# ---------------------------------------------------------------------------
graph = StateGraph(AgentState)
graph.add_node("chatbot", chatbot)
graph.add_node("tools", tool_node)

graph.set_entry_point("chatbot")
graph.add_conditional_edges("chatbot", should_continue, {"tools": "tools", END: END})
graph.add_edge("tools", "chatbot")  # after running a tool, return to the model

app = graph.compile()

# ---------------------------------------------------------------------------
# 7. Run
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    query = "What is (245 * 18) + 3**4, and then divided by 7?"
    result = app.invoke({"messages": [HumanMessage(content=query)]})

    for m in result["messages"]:
        m.pretty_print()
