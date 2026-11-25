# LangChain

Runnable examples for building LLM applications with LangChain 1.x and LangGraph: chat models, prompts, chains, structured output, tools, agents, memory, document processing, RAG, and graph workflows.

## Setup

```bash
python -m pip install langchain langchain-ollama langchain-chroma langchain-text-splitters langgraph pydantic
```

**Choosing a model.** Every script reads the model from an environment variable, so one setting switches all examples:

| Provider | Setup | Setting |
|---|---|---|
| Ollama (default, local, free) | Install [Ollama](https://ollama.com), run `ollama serve`, then `ollama pull llama3.1:8b` and `ollama pull nomic-embed-text` | nothing to set |
| OpenAI | `pip install langchain-openai`, set `OPENAI_API_KEY` | `LLM_MODEL=openai:gpt-4o-mini` and `EMBED_MODEL=openai:text-embedding-3-small` |

Tool calling and agents need a model that supports tools (llama3.1, qwen2.5, gpt-4o-mini, ...). Tested with LangChain 1.5, LangGraph 1.2, and `llama3.1:8b` on Ollama.

## Learning path

### 1. Talking to models

- `SimpleLLMCall/simplellm.py` — the smallest possible call.
- `ChatModelsAndMessages/chat_models.py` — message roles, invoke / stream / batch, token usage, temperature.
- `PromptTemplate/promttemplate.py` — a first template.
- `PromptTemplate/chat_prompts.py` — system messages, `partial`, chat history placeholders, few-shot examples.

### 2. Building pipelines

- `LCELChains/lcel_chains.py` — `prompt | model | parser`, chaining chains, parallel steps, Python functions, `assign`, batch and stream.
- `StructuredOutput/structured_output.py` — get Pydantic objects back: extraction, classification with fixed labels, lists.

### 3. Tools and agents

- `ToolCalling/tool_calling.py` — the tool-calling loop by hand: `bind_tools`, `tool_calls`, `ToolMessage`.
- `SimpleAgent/simpleAgent.py` — `create_agent` runs that loop automatically.
- `Memory/conversation_memory.py` — message history, trimming long chats, per-user memory with a checkpointer.

### 4. Working with documents (RAG)

- `DocumentLoadersAndSplitters/loaders_and_splitters.py` — Documents and metadata, recursive splitting, chunk size, Markdown-aware splitting.
- `RAGWithChroma/rabwithchroma.py` — embed, store in Chroma, retrieve, answer with sources, say "I don't know" when the answer isn't there.

### 5. Workflows

- `LangGraphBasics/langgraph_workflow.py` — state, nodes, conditional edges, and a review-and-retry loop.

## Changes in LangChain 1.0 to know

Older tutorials (and the first versions of these scripts) use APIs that no longer exist or are being retired:

| Old | Now |
|---|---|
| `RetrievalQA`, `LLMChain` (`langchain.chains`) | LCEL chains (`prompt \| llm \| parser`), see `RAGWithChroma/` |
| `create_react_agent` + `AgentExecutor` + `hub.pull` | `langchain.agents.create_agent`, see `SimpleAgent/` |
| `langchain.text_splitter` | `langchain_text_splitters` |
| `langchain_community.vectorstores.Chroma` | `langchain_chroma.Chroma` |
| `langchain-community` loaders | being sunset; use standalone integration packages or build `Document` objects yourself |
| `ConversationBufferMemory` | message lists, `trim_messages`, LangGraph checkpointers |

Old code can still run with the `langchain-classic` package while you migrate.

## Debugging

Set `LANGSMITH_TRACING=true` and `LANGSMITH_API_KEY` to see every step, prompt, and token count of a chain or agent in LangSmith.
