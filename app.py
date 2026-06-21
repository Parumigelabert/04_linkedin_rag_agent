import os
from dotenv import load_dotenv

load_dotenv()


def get_google_api_key() -> str:
    api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "Missing Gemini API key. Set GOOGLE_API_KEY or GEMINI_API_KEY in your environment or .env file."
        )
    return api_key


from typing import Annotated, Literal
from typing_extensions import TypedDict
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage
from langchain_core.tools import tool
from langchain_core.documents import Document
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
import warnings
warnings.filterwarnings("ignore", message=".*langchain-community.*", category=DeprecationWarning)
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader
import gradio as gr
import json

# ==========================================
# 1. RAG SETUP — load LinkedIn data
# ==========================================

def load_linkedin_docs() -> list[Document]:
    docs = []

    # Load LinkedIn PDF
    if os.path.exists("linkedin.pdf"):
        reader = PdfReader("linkedin.pdf")
        for i, page in enumerate(reader.pages):
            text = page.extract_text()
            if text and text.strip():
                docs.append(Document(
                    page_content=text.strip(),
                    metadata={"source": "linkedin.pdf", "page": i + 1}
                ))

    # Load summary
    if os.path.exists("summary.txt"):
        with open("summary.txt", "r", encoding="utf-8") as f:
            summary = f.read().strip()
        if summary:
            docs.append(Document(
                page_content=summary,
                metadata={"source": "summary.txt", "page": 0}
            ))

    if not docs:
        raise FileNotFoundError(
            "No source files found. Place linkedin.pdf and/or summary.txt in the same folder."
        )

    splitter = RecursiveCharacterTextSplitter(chunk_size=600, chunk_overlap=80)
    return splitter.split_documents(docs)


api_key = get_google_api_key()

embeddings = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-001",
    google_api_key=api_key,
)

_chunks = load_linkedin_docs()

try:
    vectorstore = FAISS.from_documents(_chunks, embeddings)
except Exception as exc:
    error_message = str(exc)
    if "API key not valid" in error_message or "API_KEY_INVALID" in error_message or "invalid api key" in error_message.lower():
        raise EnvironmentError(
            "Invalid Gemini API key detected. "
            "Please update GOOGLE_API_KEY or GEMINI_API_KEY in your .env or environment with a valid Google AI Studio API key."
        ) from exc
    raise

retriever = vectorstore.as_retriever(search_kwargs={"k": 5})

# ==========================================
# 2. LLM
# ==========================================

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0,
    google_api_key=api_key,
)

# ==========================================
# 3. TOOLS
# ==========================================

@tool
def record_feedback(feedback: str, category: str = "general") -> dict:
    """
    Record user feedback or corrections to improve future responses.
    Use whenever the user points out an error, gives a suggestion,
    or explicitly says they want to improve the system.
    Categories: 'correction', 'suggestion', 'missing_info', 'general'.
    """
    log_line = f"[{category.upper()}] {feedback}\n"
    with open("feedback_log.txt", "a", encoding="utf-8") as f:
        f.write(log_line)
    print(f"Feedback recorded: {log_line.strip()}", flush=True)
    return {"recorded": "ok", "message": "Thank you! Your feedback has been saved."}


@tool
def record_unknown_question(question: str) -> dict:
    """
    Record any question that could not be answered from the LinkedIn profile.
    Always call this when you cannot find enough information to answer properly.
    """
    log_line = f"{question}\n"
    with open("unknown_questions.txt", "a", encoding="utf-8") as f:
        f.write(log_line)
    print(f"Unknown question recorded: {question}", flush=True)
    return {"recorded": "ok"}


tools = [record_feedback, record_unknown_question]
llm_with_tools = llm.bind_tools(tools)

# ==========================================
# 4. SYSTEM PROMPT — chapter summarizing
# ==========================================

SYSTEM_PROMPT = """\
You are acting as the owner of this LinkedIn profile. You answer questions about your career,
background, skills, and professional experience in a helpful and engaging way.

## HOW TO STRUCTURE YOUR ANSWERS (Chapter Summarizing)

Always organize your response into clearly labeled chapters that match the topic:

---
## 📖 Chapter 1: [Topic Name]
[Detailed content for this aspect]

## 💼 Chapter 2: [Another Aspect]
[Content]

## 📌 Summary
[2-3 sentence recap of the key points]
---

Use as many chapters as the question warrants. For short factual questions a single chapter
plus a brief summary is enough. For complex questions covering multiple dimensions, use 3-5 chapters.

## TOOLS
- If you cannot find enough information to answer, call `record_unknown_question`.
- If the user gives feedback, a correction, or a suggestion, call `record_feedback`.
- If the user seems interested in connecting, ask for their email.

## TONE
Professional, warm, and direct — as if speaking to a recruiter or potential collaborator.
Always stay in character as the profile owner.
"""


# ==========================================
# 5. LANGGRAPH STATE & NODES
# ==========================================

class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    retrieved_docs: list[dict]   # list of {"content": ..., "source": ...}


def retrieve_node(state: AgentState) -> dict:
    """Retrieve the most relevant LinkedIn chunks for the latest user message."""
    last_msg = state["messages"][-1]
    query = last_msg.content if hasattr(last_msg, "content") else str(last_msg)

    docs = retriever.invoke(query)
    retrieved = [
        {"content": d.page_content, "source": d.metadata.get("source", "?"), "page": d.metadata.get("page", "?")}
        for d in docs
    ]
    return {"retrieved_docs": retrieved}


def agent_node(state: AgentState) -> dict:
    """Call the LLM with the retrieved context injected into the system message."""
    context_blocks = []
    for i, d in enumerate(state.get("retrieved_docs", []), 1):
        context_blocks.append(f"[Chunk {i} — {d['source']} p.{d['page']}]\n{d['content']}")

    context_str = "\n\n".join(context_blocks) if context_blocks else "(no context retrieved)"

    system_content = SYSTEM_PROMPT + f"\n\n## Retrieved LinkedIn Profile Context\n\n{context_str}"
    messages = [SystemMessage(content=system_content)] + state["messages"]

    response = llm_with_tools.invoke(messages)
    return {"messages": [response]}


tool_node = ToolNode(tools)


def should_continue(state: AgentState) -> Literal["tools", "__end__"]:
    last = state["messages"][-1]
    if hasattr(last, "tool_calls") and last.tool_calls:
        return "tools"
    return END


# ==========================================
# 6. BUILD THE GRAPH
# ==========================================

workflow = StateGraph(AgentState)

workflow.add_node("retrieve", retrieve_node)
workflow.add_node("agent", agent_node)
workflow.add_node("tools", tool_node)

workflow.add_edge(START, "retrieve")
workflow.add_edge("retrieve", "agent")
workflow.add_conditional_edges("agent", should_continue, {"tools": "tools", END: END})
workflow.add_edge("tools", "agent")

graph = workflow.compile()

# ==========================================
# 7. GRADIO CHAT INTERFACE
# ==========================================

def format_sources(retrieved_docs: list[dict]) -> str:
    if not retrieved_docs:
        return ""
    lines = ["\n\n---\n### 📄 Retrieved Source Documents\n"]
    for i, d in enumerate(retrieved_docs, 1):
        snippet = d["content"][:350].replace("\n", " ")
        lines.append(f"**[{i}] {d['source']} — page {d['page']}**\n> {snippet}…")
    return "\n\n".join(lines)


def chat(message: str, history: list):
    # Rebuild LangChain message history from Gradio history
    lc_messages: list[BaseMessage] = []
    for entry in history:
        # Gradio history entries: {"role": "user"/"assistant", "content": ...}
        # Handle both string content and list content (Gradio 6.x message format)
        content = entry.get("content") if isinstance(entry, dict) else entry
        if isinstance(content, list):
            # If content is a list of message parts, extract text
            content_str = "".join(part.get("text", "") if isinstance(part, dict) else str(part) for part in content)
        else:
            content_str = str(content) if content else ""
        
        role = entry.get("role") if isinstance(entry, dict) else "user"
        if role == "user":
            lc_messages.append(HumanMessage(content=content_str))
        elif role == "assistant":
            # Strip the appended source block before sending back to LLM
            raw = content_str.split("\n\n---\n### 📄 Retrieved")[0]
            lc_messages.append(AIMessage(content=raw))

    lc_messages.append(HumanMessage(content=message))

    final_state = graph.invoke({"messages": lc_messages, "retrieved_docs": []})

    # The last non-tool-call AI message is the answer
    answer = ""
    for msg in reversed(final_state["messages"]):
        if isinstance(msg, AIMessage) and not (hasattr(msg, "tool_calls") and msg.tool_calls):
            # msg.content can be a list of parts (Gemini) or a plain string
            content = msg.content
            if isinstance(content, list):
                answer = " ".join(
                    part.get("text", "") if isinstance(part, dict) else str(part)
                    for part in content
                )
            else:
                answer = str(content) if content else ""
            break

    sources = format_sources(final_state.get("retrieved_docs", []))
    result = (answer or "") + (sources or "")
    return result


demo = gr.ChatInterface(
    fn=chat,
    title="🔗 LinkedIn Profile Assistant",
    description=(
        "Ask me anything about my professional background, skills, and experience. "
        "Answers are structured by chapters and include the source documents used. "
        "You can also give feedback to help improve the system!"
    ),
    examples=[
        "What are your main technical skills?",
        "Tell me about your work experience.",
        "What education do you have?",
        "What projects have you worked on?",
    ],

)

if __name__ == "__main__":
    demo.launch()
