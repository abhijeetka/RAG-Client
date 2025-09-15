import json
import os
import pickle
from collections import defaultdict

from dotenv import load_dotenv
from langchain_ollama import ChatOllama
from fastapi import FastAPI, Request, Depends, HTTPException
from langchain_core.messages import AnyMessage, BaseMessage, HumanMessage, AIMessage
from ollama import Client
from pydantic import BaseModel
import sqlite3
import ollama
import math
import uvicorn
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import InMemorySaver  # for production use postgresMemeory Saver
from langgraph.store.memory import InMemoryStore
from typing import Annotated, List, Literal, Optional, Dict, Any, Union
from pymilvus import (
    connections, utility, Collection, CollectionSchema, FieldSchema, DataType
)
from fastapi.middleware.cors import CORSMiddleware
import requests
from langgraph.prebuilt import create_react_agent

DIM = 1024  # bge-m3

load_dotenv()

DB_PATH = os.getenv("CHECKPOINT_DB", "checkpoints.sqlite")
OLLAMA_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
MILVUS_HOST = os.getenv("MILVUS_DB_HOST", "127.0.0.1")
MILVUS_PORT = os.getenv("MILVUS_DB_PORT", "19530")
MILVUS_CHILD_COLLECTION = os.getenv("MILVUS_CHILD_COLLECTION", "")
MILVUS_PARENT_COLLECTION = os.getenv("MILVUS_PARENT_COLLECTION", "")
MODEL_NAME = os.getenv("MODEL_NAME", "gpt-4o-mini")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "bge-m3")
DEFAULT_OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2")
DEFAULT_OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
USE_OPENAI = bool(os.getenv("OPENAI_API_KEY"))
MAX_QUERY_LENGTH: int = int(os.getenv("MAX_QUERY_LENGTH", 100))

# ollama_client = ollama.Client(host=OLLAMA_URL)
ollama_client = Client(
    host=OLLAMA_URL
)

# Checkpointer (SQLite persistence)
try:
    from langgraph.checkpoint.sqlite import SqliteSaver  # provided by langgraph-checkpoint-sqlite
except Exception as e:  # pragma: no cover
    raise RuntimeError(
        "Missing sqlite checkpoint saver. Please install: `pip install langgraph-checkpoint-sqlite`"
    ) from e

DOC_RESPONSE_SCHEMA = {
    "type": "json_schema",
    "json_schema": {
        "name": "DocResponse",
        "strict": True,  # OpenAI strict mode
        "schema": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "markdown": {
                    "type": "string",
                    "description": "Markdown only. Do not use HTML."
                },
                # "images": {
                #     "type": "array",
                #     "items": {
                #         "type": "object",
                #         "additionalProperties": False,
                #         "properties": {
                #             "url": {"type": "string"},
                #             "alt": {"type": "string"}
                #         },
                #         "required": ["url", "alt"]
                #     }
                # },
                "metadata": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "additionalProperties": False,
                        "properties": {
                            "title": {"type": "string"},
                            "url": {"type": "string"}
                        },
                        "required": ["title", "url"]
                    }
                }
            },
            # IMPORTANT: strict mode expects that required includes EVERY property
            "required": ["markdown", "metadata"]
        }
    }
}

IMG_RESPONSE_SCHEMA = {
    "type": "json_schema",
    "json_schema": {
        "name": "ImgResponse",
        "strict": True,  # OpenAI strict mode
        "schema": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "images": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "additionalProperties": False,
                        "properties": {
                            "url": {"type": "string"},
                            "alt": {"type": "string"}
                        },
                        "required": ["url", "alt"]
                    }
                }
            },
            # IMPORTANT: strict mode expects that required includes EVERY property
            "required": ["images"]
        }
    }
}


def make_chat_model(
        model_name: Optional[str] = None,
        *,
        temperature: float = 0.0,
        max_tokens: Optional[int] = None,
):
    """Return ChatOpenAI if OPENAI_API_KEY exists, else ChatOllama."""
    if os.getenv("OPENAI_API_KEY"):
        # For your langchain-openai version, `max_tokens` maps to completion tokens
        return ChatOpenAI(
            model=model_name or DEFAULT_OPENAI_MODEL,
            temperature=temperature,
            max_tokens=max_tokens,
        )
    else:
        # Ollama ignores max_tokens; use num_predict if your build supports it
        return ChatOllama(
            model=model_name or DEFAULT_OLLAMA_MODEL,
            base_url=OLLAMA_URL,
            temperature=temperature,
            # num_predict=max_tokens if max_tokens is not None else None,
        )


# -------------------------------
# State definition
# -------------------------------
class ChatState(dict):  # TypedDict-like, but friendlier in FastAPI reloads
    query: Annotated[List[BaseMessage], add_messages]  # conversation history
    meta: Dict
    source: List[Dict[str, str]]  # list of {title,url}
    images: List[Dict[str, str]]  # list of {url,alt}
    response: str  # running summary


# LLM Response class
class DocResponse(BaseModel):
    markdown: str
    #images: List[Dict[str, str]]
    metadata: List[Dict[str, str]]


class ComResponse(BaseModel):
    markdown: str
    images: List[Dict[str, str]]
    metadata: List[Dict[str, str]]


# Image Response class
class ImgResponse(BaseModel):
    images: List[Dict[str, str]]


class ChatRequest(BaseModel):
    thread_id: str
    user_id: str
    message: str
    force_workflow: Optional[bool] = False


class ChatResponse(BaseModel):
    thread_id: str
    route: Literal["chat", "workflow"]
    summary: str
    query: str


def db_connection():
    # connecting to pymilvus client
    connection = connections.connect(alias="default", host=MILVUS_HOST, port=MILVUS_PORT)

    if not utility.has_collection(MILVUS_CHILD_COLLECTION):
        raise RuntimeError(f"Collection {MILVUS_CHILD_COLLECTION!r} does not exist.")

    if not utility.has_collection(MILVUS_PARENT_COLLECTION):
        raise RuntimeError(f"Collection {MILVUS_PARENT_COLLECTION!r} does not exist.")

    parent_collection = Collection(MILVUS_PARENT_COLLECTION)
    child_collection = Collection(MILVUS_CHILD_COLLECTION)

    # load data
    parent_collection.load()
    child_collection.load()

    # Wait until fully loaded (especially useful for large data)
    utility.wait_for_loading_complete(MILVUS_PARENT_COLLECTION)
    utility.wait_for_loading_complete(MILVUS_CHILD_COLLECTION)

    return parent_collection, child_collection


def l2_norm(v: List[float]) -> List[float]:
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


def embed_query_bge_m3(q: str) -> List[float]:
    vec = ollama_client.embeddings(model=EMBEDDING_MODEL, prompt=q)["embedding"]
    if not isinstance(vec, list) or len(vec) != DIM:
        raise ValueError(
            f"Query embedding dim mismatch. Expected {DIM}, got {len(vec) if isinstance(vec, list) else 'N/A'}")
    return l2_norm(vec)


def _escape_milvus_str(v: str) -> str:
    return v.replace('\\', '\\\\').replace('"', '\\"')


def build_in_expr(field: str, values: List[str]) -> str:
    if not values:
        raise ValueError("values must be non-empty")
    if len(values) == 1:
        return f'{field} == "{_escape_milvus_str(values[0])}"'
    inner = ", ".join(f'"{_escape_milvus_str(x)}"' for x in values)
    return f'{field} in [{inner}]'


# Optional helper if you ever pass >500 IDs
def query_in_batches(col, field: str, ids: List[str], output_fields: List[str], batch: int = 500) -> List[
    Dict[str, Any]]:
    out = []
    for i in range(0, len(ids), batch):
        expr = build_in_expr(field, ids[i:i + batch])
        out.extend(col.query(expr=expr, output_fields=output_fields))
    return out


def _extract_images(obj: Any) -> List[Dict[str, str]]:
    """
    Best-effort image extraction from a metadata dict.
    Looks for common keys and nested structures.
    """
    imgs: List[Dict[str, str]] = []
    if not isinstance(obj, dict):
        return imgs

    # 1) Direct keys (single image)
    for key_url, key_alt in [
        ("image_url", "image_alt"),
        ("thumbnail_url", "thumbnail_alt"),
        ("cover_image", "cover_alt"),
        ("og:image", "og:image:alt"),
    ]:
        url = obj.get(key_url)
        if url:
            imgs.append({"url": url, "alt": obj.get(key_alt, "")})

    # 2) Generic fallbacks
    for key in ["image", "img", "thumbnail", "cover", "preview"]:
        url = obj.get(key)
        if isinstance(url, str):
            imgs.append({"url": url, "alt": obj.get("alt", "")})

    # 3) List of images (common: "images": [{"url","alt"}...])
    images_list = obj.get("images")
    if isinstance(images_list, list):
        for im in images_list:
            if isinstance(im, dict):
                url = im.get("url") or im.get("src")
                if url:
                    alt = im.get("alt") or im.get("title") or ""
                    imgs.append({"url": url, "alt": alt})

    # 4) OpenGraph-like nested dicts
    for og_key in ["og", "open_graph", "opengraph"]:
        og = obj.get(og_key)
        if isinstance(og, dict):
            url = og.get("image") or og.get("og:image")
            if url:
                alt = og.get("image:alt") or og.get("og:image:alt") or ""
                imgs.append({"url": url, "alt": alt})

    return imgs


def build_context_and_assets(search_output: Dict[str, Any]) -> Dict[str, Any]:
    """
    search_output:
      {
        "query": ...,
        "top_parent_ids": [...],
        "parents": [
          {
            "parent_id": ...,
            "parent_title": ...,
            "parent_url": ...,
            "parent_text": ...,
            "parent_metadata": {...},
            "children": [ {"metadata": {...}, ...}, ...]
          },
          ...
        ],
        "debug": {...}
      }
    """
    parents = search_output.get("parents", []) or []
    order_map = {pid: i for i, pid in enumerate(search_output.get("top_parent_ids", []) or [])}

    # Keep given order if no top_parent_ids; otherwise sort by top list
    def _rank(p):
        return order_map.get(p.get("parent_id"), 10 ** 9)

    parents_sorted = sorted(parents, key=_rank) if order_map else parents

    context_sections: List[str] = []
    metadata_out: List[Dict[str, str]] = []
    images_all: List[Dict[str, str]] = []

    for p in parents_sorted:
        pid = p.get("parent_id")
        title = (p.get("parent_title") or "").strip()
        url = (p.get("parent_url") or "").strip()
        text = (p.get("parent_text") or "").strip()
        meta = p.get("parent_metadata") or {}

        # Build a Markdown section for this parent (title + source + text)
        section_lines: List[str] = []
        if title:
            section_lines.append(f"### {title}")
        if url:
            section_lines.append(f"_Source_: {url}")
        if text:
            section_lines.append(text)

        # Only add non-empty sections
        if section_lines:
            context_sections.append("\n\n".join(section_lines))

        # Lightweight metadata row
        metadata_out.append({"id": str(pid) if pid is not None else "",
                             "title": title,
                             "url": url})

        # Images from parent metadata
        images_all.extend(_extract_images(meta))

        # Images from children metadata (if any)
        for c in p.get("children") or []:
            cmeta = c.get("metadata") or c.get("child_metadata") or {}
            images_all.extend(_extract_images(cmeta))

    # Deduplicate images by URL and normalize alt
    deduped_images: List[Dict[str, str]] = []
    seen_urls = set()
    for im in images_all:
        url = im.get("url")
        if not url or url in seen_urls:
            continue
        seen_urls.add(url)
        alt = im.get("alt") or im.get("title") or ""
        deduped_images.append({"url": url, "alt": alt})

    # Join sections with a clear delimiter your prompt can preserve
    context_md = "\n\n---\n\n".join(context_sections)

    return {
        "context": context_md,
        "metadata": metadata_out,
        "images": deduped_images,
    }


def search_rerank_expand(
        query: str,
        *,
        child_col,  # pymilvus.Collection (child has FLOAT_VECTOR 'embedding')
        parent_col,  # pymilvus.Collection (parent has FLOAT_VECTOR 'embedding')
        initial_limit: int = 64,  # first-stage ANN hits from child
        top_k_parents: int = 2,  # keep N parents after reranking
        index_kind: str = "IVF_FLAT",  # or "HNSW"
) -> Dict[str, Any]:
    """
    1) Embed query
    2) ANN search on child -> (parent_id, text, metadata)
    3) Rerank parents by parent embedding dot(query), fallback to best child score
    4) Expand: fetch all children for the top parents
    Returns grouped results.
    """

    # 1) embed
    qvec = embed_query_bge_m3(query)

    # 2) ANN search on child (load before search)
    child_col.load()
    search_params = (
        {"metric_type": "IP", "params": {"nprobe": 16}}
        if index_kind.upper().startswith("IVF") else
        {"metric_type": "IP", "params": {"ef": 128}}
    )
    res = child_col.search(
        data=[qvec],
        anns_field="embedding",
        param=search_params,
        limit=initial_limit,
        output_fields=["parent_id", "text", "metadata"],
    )
    hits = res[0] if res else []
    if not hits:
        return {"query": query, "top_parent_ids": [], "parents": [], "children": [], "reason": "no child hits"}

    # collect child candidates
    cand = []
    for h in hits:
        cand.append({
            "parent_id": h.entity.get("parent_id"),
            "text": h.entity.get("text"),
            "metadata": h.entity.get("metadata"),
            "score": float(h.distance),  # IP + L2 -> cosine-like; higher is better
        })

    # 3) group by parent
    by_parent: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in cand:
        by_parent[r["parent_id"]].append(r)

    parent_ids = list(by_parent.keys())

    # fetch parents (include vector)
    parent_col.load()
    # small lists can go in a single expr; helper handles batching if ever needed
    parents = query_in_batches(
        parent_col, "parent_id", parent_ids,
        output_fields=["parent_id", "title", "url", "text", "embedding", "metadata"],
        batch=500,
    )
    pmap = {p["parent_id"]: p for p in parents}

    def dot(a: List[float], b: List[float]) -> float:
        return float(sum(x * y for x, y in zip(a, b)))

    # 4) rerank parents by dot(q, parent.embedding) else fallback to best child score
    scored = []
    for pid, childs in by_parent.items():
        p = pmap.get(pid)
        if p and isinstance(p.get("embedding"), list) and len(p["embedding"]) == DIM:
            pscore = dot(qvec, p["embedding"])
        else:
            pscore = max(c["score"] for c in childs)
        scored.append((pid, pscore))

    scored.sort(key=lambda x: x[1], reverse=True)
    top_pids = [pid for pid, _ in scored[:top_k_parents]]
    if not top_pids:
        return {"query": query, "top_parent_ids": [], "parents": [], "children": [], "reason": "no top parents"}

    # 5) expand: fetch ALL children for the top parents
    expr_children = build_in_expr("parent_id", top_pids)
    all_children = child_col.query(expr=expr_children, output_fields=["parent_id", "text", "metadata"])

    # sort each parent's children by whether they were in initial hits (and their ANN score)
    score_lookup = {(r["parent_id"], r["text"]): r["score"] for r in cand}
    grouped = []
    for pid in top_pids:
        p = pmap.get(pid, {})
        kids = [c for c in all_children if c["parent_id"] == pid]
        kids.sort(key=lambda c: score_lookup.get((pid, c["text"]), 0.0), reverse=True)
        grouped.append({
            "parent_id": pid,
            "parent_title": p.get("title"),
            "parent_url": p.get("url"),
            "parent_text": p.get("text"),
            "parent_metadata": p.get("metadata"),
            "children": kids,
        })

    return {
        "query": query,
        "top_parent_ids": top_pids,
        "parents": grouped,
        # handy for debugging:
        "debug": {"initial_child_candidates": cand[:10]},
    }


def combined_response(response) -> str:
    combined = []
    if response.markdown:
        combined.append(response.markdown)
    if response.images:
        combined.append("\n\n### Images:\n")
        for img in response.images:
            alt_name = img.get("alt", "").strip() or ""
            img_url = img.get("url", "").strip()
            combined.append(f"![{alt_name}]({img_url})\n")
    if response.metadata:
        combined.append("\n\n### Sources:\n")
        for src in response.metadata:
            url = src.get("url", "")
            title = src.get("title", "")
            combined.append(f"- [{title}]({url}) \n")
    return "\n".join(combined).strip()


def combined_response_openai(response) -> str:
    combined = []
    if response.get("markdown"):
        combined.append(response.get("markdown"))
    if response.get("images"):
        combined.append("\n\n### Images:\n")
        for img in response.get("images", ):
            alt_name = img.get("alt", "").strip() or ""
            img_url = img.get("url", "").strip()
            combined.append(f"![{alt_name}]({img_url})\n")
    if response.get("metadata"):
        combined.append("\n\n### Sources:\n")
        for src in response.get("metadata"):
            url = src.get("url", "")
            title = src.get("title", "")
            combined.append(f"- [{title}]({url}) \n")
    return "\n".join(combined).strip()


# Load parent titles for query enhancement
def load_parent_titles():
    """Load parent titles from pickle file for query enhancement."""
    try:
        with open("parent_titles.pkl", "rb") as f:
            return pickle.load(f)
    except Exception as e:
        print(f"Warning: Could not load parent_titles.pkl: {e}")
        return []


# Cache the parent titles
PARENT_TITLES = load_parent_titles()


async def enhance_query_with_ai(query: str, titles: list) -> str:
    """Use AI to enhance user query by fixing typos and adding relevant context from page titles."""
    if not query.strip() or not titles:
        return query

    # Create a prompt for the AI to enhance the query
    titles_text = "\n".join([f"- {title}" for title in titles])  # Limit to first 50 titles

    enhancement_prompt = f"""
            You are a query enhancement assistant. Your task is to improve user queries for better search results.

            Available page titles from the knowledge base:
            {titles_text}

            User query: "{query}"

            Please enhance this query by:
            1. Fixing any typos or spelling errors.
            2. REMOVE "Calibo accelerate" from the query.
            3. NOTE: "Product" and "Product Portfolio" are two different things.DO NOT ADD "portfolio" to query if not mentioned.

            Return ONLY the enhanced query, nothing else. If no enhancement is needed, return the original query.

            Enhanced query:
        """

    try:
        # Use the same LLM as the main application
        llm = make_chat_model(temperature=0.1, max_tokens=200)

        # Get the enhanced query from AI
        response = llm.invoke(enhancement_prompt)
        enhanced_query = response.content.strip()

        # Remove any quotes if the AI wrapped the response
        if enhanced_query.startswith('"') and enhanced_query.endswith('"'):
            enhanced_query = enhanced_query[1:-1]

        print(f"AI Query Enhancement:")
        print(f"  Original: '{query}'")
        print(f"  Enhanced: '{enhanced_query}'")

        return enhanced_query

    except Exception as e:
        print(f"Error in AI query enhancement: {e}")
        return query


async def query_from_db(state: ChatState):
    messages = state['query']
    parent_collection, child_collection = db_connection()

    # --------- main llm flow
    query_text = ""
    for msg in messages:
        if msg.type == "human":
            query_text = msg.content

    search_results = search_rerank_expand(
        query=query_text,
        child_col=child_collection,
        parent_col=parent_collection,
        initial_limit=64,
        top_k_parents=1,
        index_kind="IVF_FLAT",
    )
    print(f"Query: {query_text}")
    # extract context and images from search results
    filtered_data = build_context_and_assets(search_results)
    print(f"Context: {filtered_data['context']}")
    print(f"Images: {filtered_data['images']}")
    print(f"Metadata: {filtered_data['metadata']}")
    # embed the quer

    query_vec = embed_query_bge_m3(query_text)  # list of floats
    #llm = ChatOllama(model=MODEL_NAME, base_url=OLLAMA_URL)
    llm = make_chat_model(model_name=MODEL_NAME, temperature=0, max_tokens=32000)

    if messages and getattr(messages[-1], "type", None) == "human":
        chat_history_msgs = messages[:-1]
    else:
        chat_history_msgs = messages

    chat_prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            """
                You are operating in CLOSED-BOOK mode.

                Follow these rules EXACTLY:
                1) Use ONLY the “Retrieved Documentation” and "Metadata and resources". Do not introduce any facts, URLs, steps, labels, or interpretations not explicitly present there.
                2) If the answer cannot be found, reply EXACTLY:
                   I don't know based on the provided documentation.
                3) Output MUST be valid Markdown Format(no HTML). Preserve any Markdown already present in the documentation (headings, lists, tables, code blocks).

                4) Metadata and resources:
                   - URLs must come from the "Metadata and resources".
                   - When citing, use Markdown link syntax: [TITLE](URL) — TITLE must match the provided page title exactly; never invent titles.

                Return ONLY JSON (no prose, no code fences) with this shape:
                {{
                  "markdown": string,   // Markdown Format only
                  "metadata": List[Dict]       // Title and URL from Metadata and resources
                }}

                Prohibited behaviors:
                - NO OUTSIDE KNOWLEDGE, NO ASSUMPTIONS, NO INVENTED NUMBERS OR STEPS, IMAGES AND SOURCES.
                - DO NOT OUTPUT ANY URL THAT IS NOT IN "METADATA AND RESOURCES".
        """
        ),
        MessagesPlaceholder("chat_history"),
        ("system",
         "## Retrieved Documentation (Markdown)\n"
         "---\n"
         "{context}\n"
         "---\n"
         #"## Image Catalog (ALLOWED_IMAGE_URLS)\n"
         #"{images}"
         #"---\n"
         "## Metadata and resources (ALLOWED_PAGE_URLS)\n"
         "{metadata}\n"
         ),
        ("human", "{user_query}")
    ])

    msgs = chat_prompt.format_messages(
        chat_history=chat_history_msgs,  # List[BaseMessage]
        user_query=query_text,  # str
        context=filtered_data['context'],  # str
        #images=filtered_data['images'],
        metadata=filtered_data['metadata']  # str
    )
    if USE_OPENAI:
        structured_llm = ChatOpenAI(
            model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
            temperature=0,
            model_kwargs={"response_format": DOC_RESPONSE_SCHEMA},
        )
    else:
        # fall back to the standard llm; parse JSON manually / with Pydantic
        structured_llm = llm.with_structured_output(DocResponse)

    response = structured_llm.invoke(msgs)
    print(f"Raw response from LLM: {response}")
    if USE_OPENAI:
        d = response.model_dump()
        j_load = json.loads(d['content'])
        print(f"Dump: {j_load}")
        #combined_str = combined_response_openai(j_load)
        combined_res = j_load.get("markdown", "")
        #combined_res = combined_str
        response_source = j_load.get("metadata", [])
        #response_images = j_load.get("images", [])
        response_images = filtered_data['images']
        #combined_res = response.content
    else:
        #combined_res = combined_response(response)
        combined_res = response.markdown
        response_source = response.metadata
        #response_images = response.images
        response_images = filtered_data['images']
        print(f"Output from LLM: {combined_res}")

    return {"response": combined_res, "source": response_source, "images": response_images,
            "query": [HumanMessage(content=query_text), AIMessage(content=combined_res)]}


async def guardrails_node(state: ChatState):
    message = state['query'] if state['query'] else ""
    user_query = ""
    for msg in message:
        if msg.type == "human":
            user_query = msg.content
    user_query_len = len(user_query)
    print(f"Guardrails: user query is {user_query}")
    print(f"Guardrails: user query length is {user_query_len}")
    blocked = False
    reason = ""

    if user_query_len > MAX_QUERY_LENGTH:
        blocked = True
        reason = f"Query too long ({user_query_len} chars). Please limit to {MAX_QUERY_LENGTH} characters."
    meta = dict(state.get("meta", {}))
    meta.update({
        "guard": {
            "blocked": blocked,
            "reason": reason
        }
    })
    print(f"Guardrails result: blocked={blocked}, reason={reason}")
    return {"meta": meta, "response": reason}


def get_status_url(url: str, timeout: float = 5.0) -> bool:
    try:
        response = requests.head(url, timeout=timeout)
        return response.status_code == 200
    except requests.RequestException as e:
        print(f"Error checking URL {url}: {e}")
        return False


async def validate_response_node(state: ChatState):
    # Here you could add validation logic if needed
    # Validate Source
    source_valid, image_valid = True, True
    meta = dict(state.get("meta", {}))
    provided_sources = state['source']
    provided_images = state['images']
    if not provided_sources and not provided_images:
        meta.update({
            "validation": {
                "source_valid": True,
                "image_valid": True,
                "response_valid": True,
                "reason": "No sources or images to validate"
            }
        })
        return {'meta': meta}

    for source in provided_sources:
        url = source.get("url")
        if url:
            is_valid = get_status_url(url)
            print(f"Validating source URL {url}: {'Valid' if is_valid else 'Invalid'}")
            if not is_valid:
                source_valid = False
        else:
            print("Source missing URL")
    for image in provided_images:
        url = image.get("url")
        if url:
            is_valid = get_status_url(url)
            print(f"Validating image URL {url}: {'Valid' if is_valid else 'Invalid'}")
            if not is_valid:
                image_valid = False
        else:
            print("Image missing URL")

    # Validate Images
    # Validate Response against source data
    print(f"source : {state['source']}")
    print(f"images : {state['images']}")
    if not source_valid or not image_valid:
        state['response'] = "I don't know based on the provided documentation."
        # Update meta to track enhancement
        meta.update({
            "validation": {
                "source_valid": source_valid,
                "image_valid": image_valid,
                "response_valid": False,
                "reason": "Hallucination detected"
            }
        })
        return {'response': "I don't know based on the provided documentation.",
                'meta': meta
                }
    else:
        meta.update({
            "validation": {
                "source_valid": source_valid,
                "image_valid": image_valid,
                "response_valid": True,
                "reason": "Response validated successfully"
            }
        })
        # combine the response again to ensure consistency
        if USE_OPENAI:
            combined_str = combined_response_openai({
                "markdown": state['response'],
                "metadata": state['source'],
                "images": state['images']
            })
        else:
            combined_str = combined_response(ComResponse(
                markdown=state['response'],
                metadata=state['source'],
                images=state['images']
            ))
        return {
            'response': combined_str,
            'meta': meta
        }


async def query_enhancer_node(state: ChatState):
    """Use AI to enhance user query by fixing typos and adding relevant context from page titles."""
    messages = state['query'] if state['query'] else ""
    user_query = ""

    # Extract the latest user message
    for msg in messages:
        if msg.type == "human":
            user_query = msg.content

    # Use AI to enhance the query
    enhanced_query = await enhance_query_with_ai(user_query, PARENT_TITLES)

    # If no enhancement was made, return original state
    if enhanced_query == user_query:
        print("No query enhancement needed")
        return state

    # Update the state with the enhanced query
    enhanced_messages = []
    for msg in messages:
        if msg.type == "human" and msg.content == user_query:
            # Replace the original query with enhanced version
            enhanced_messages.append(HumanMessage(content=enhanced_query))
        else:
            enhanced_messages.append(msg)

    # Update meta to track enhancement
    meta = dict(state.get("meta", {}))
    meta.update({
        "query_enhancement": {
            "original_query": user_query,
            "enhanced_query": enhanced_query,
            "enhanced": True,
            "enhancement_method": "ai_powered"
        }
    })

    print(f"Query enhancement completed. Original: '{user_query}' -> Enhanced: '{enhanced_query}'")

    return {
        "query": enhanced_messages,
        "meta": meta
    }


def filter_images_node(state: ChatState):
    images = state['images'] if state['images'] else []
    user_query = state['query'] if state['query'] else ""
    filtered_images = []
    filter_images_prompt = f"""
        You are an image filtering assistant. Your task is to filter out irrelevant or inappropriate images by looking at the alt text from a list based on the user's query.
        
        NOTE:
        - response MUST be in JSON format. key should be 'images' and each Dict has "url" and "alt" keys.
        - If no images are relevant, return an empty list.
        - DO NOT return any images that are not relevant to the user's query.
        
        User query: "{user_query}
        
        Images: // image url and image alt text
        {images}
    """
    llm = make_chat_model(temperature=0)
    if USE_OPENAI:
        structured_llm = ChatOpenAI(
            model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
            temperature=0,
            model_kwargs={"response_format": IMG_RESPONSE_SCHEMA},
        )
        response = structured_llm.invoke(filter_images_prompt)
        img_llm_response = response.model_dump()
        img_load = json.loads(img_llm_response['content'])
        filtered_images = img_load.get("images", [])
    else:
        # fall back to the standard llm; parse JSON manually / with Pydantic
        structured_llm = llm.with_structured_output(ImgResponse)
        response = structured_llm.invoke(filter_images_prompt)
        filtered_images = response.images

    print(f"Raw response from LLM for image filtering: {filtered_images}")

    return {
        "images": filtered_images
    }


@tool
def query_vector_store_tool(query: str) -> tuple[Any,Any,Any]:
    """
    Tool to query the vector store and return relevant information.

    Args:
        query (str): The user query to search in the vector store.

    returns:
        str: The relevant information retrieved from the vector store.
        List[Dict[str, str]]: List of source metadata with title and URL.
        List[Dict[str, str]]: List of relevant images with URL and alt text.
    """
    parent_collection, child_collection = db_connection()
    search_results = search_rerank_expand(
        query=query,
        child_col=child_collection,
        parent_col=parent_collection,
        initial_limit=64,
        top_k_parents=1,
        index_kind="IVF_FLAT",
    )
    print(f"Tool Query: {query}")
    # extract context and images from search results
    filtered_data = build_context_and_assets(search_results)
    print(f"Tool Context: {filtered_data['context']}")
    return filtered_data['context'], filtered_data['metadata'], filtered_data['images']


def router_node(state: ChatState):
    """ This nodes uses LLM to create a response based on user query using tools"""
    messages = state['query'] if state['query'] else ""
    user_query = ""
    system_prompt = ''
    # agent tools
    tools = [query_vector_store_tool]
    # Extract the latest user message
    for msg in messages:
        if msg.type == "human":
            user_query = msg.content

    agent = create_react_agent(
        model=make_chat_model(temperature=0),
        tools=tools,
        prompt="You are a helpful assistant"

    )


def route_after_guardrails(state: ChatState) -> str:
    guard_info = state.get("meta", {}).get("guard", {})
    if guard_info.get("blocked"):
        return "blocked"
    return "query_enhancer"


# -------------------------------
# Build the graph
# -------------------------------
workflow = StateGraph(ChatState)
workflow.add_node("guardrails", guardrails_node)
workflow.add_node("query_enhancer", query_enhancer_node)
workflow.add_node("router", query_from_db)
workflow.add_node("filter_images", filter_images_node)
workflow.add_node("validate_response", validate_response_node)

workflow.add_edge(START, "guardrails")
workflow.add_conditional_edges("guardrails", route_after_guardrails,
                               {"query_enhancer": "query_enhancer", "blocked": END})
workflow.add_edge("query_enhancer", "router")
workflow.add_edge("router", "filter_images")
workflow.add_edge("filter_images", "validate_response")
workflow.add_edge("validate_response", END)
#
# -------------------------------
# Persistence (SQLite checkpointer)
# -------------------------------
# Use check_same_thread=False for FastAPI concurrency
# _sqlite_conn = sqlite3.connect(DB_PATH, check_same_thread=False)
# checkpointer = SqliteSaver(_sqlite_conn)
checkpointer = InMemorySaver()  # for demo only; use SqliteSaver or PostgresSaver in prod

# Compile the graph with persistence enabled
agent_app = workflow.compile(checkpointer=checkpointer)

# -------------------------------
# FastAPI application
# -------------------------------
app = FastAPI(title="Calibo Chatbot")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*", "https://lazsa-dis.calibo.com"],  # set your domains
    allow_credentials=True,  # if you use cookies/auth headers
    allow_methods=["*"],  # or ["GET","POST","PUT","PATCH","DELETE","OPTIONS"]
    allow_headers=["*"],  # or specific: ["Authorization","Content-Type"]
)


@app.get("/health")
async def health() -> dict:
    return {"status": "ok"}


## Paths
@app.post("/chat/completion")  # , dependencies=[Depends(verify_token)])
async def chat_completion(chat_request: ChatRequest, req: Request):
    if not chat_request.message.strip():
        raise HTTPException(status_code=400, detail="message cannot be empty")

    user_query = chat_request.message.strip()
    # Increment turns counter on user messages (we compute here; graph will persist it)
    # We store `turns` by reading the current state first
    config = {"configurable": {}}
    if chat_request.thread_id:
        config["configurable"]["thread_id"] = chat_request.thread_id
    if chat_request.user_id:
        config["configurable"]["user_id"] = chat_request.user_id

    response: ChatState = await agent_app.ainvoke({"query": user_query}, config=config)
    print(f"Response after workflow done: {response}")
    return response


if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=9090, reload=True)
