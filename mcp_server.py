"""JSON-RPC 2.0 Model Context Protocol (MCP) Server for Bilingual Hybrid RAG."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from api_server import DEFAULT_DB_PATH, DocumentIn, SQLiteRAGStore, SearchRequest


MCP_TOOLS: list[dict[str, Any]] = [
    {
        "name": "search_docs",
        "description": "Search bilingual engineering documents using BM25, TF-IDF vector, or Hybrid RRF.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Chinese or English engineering query."},
                "mode": {"type": "string", "enum": ["bm25", "vector", "hybrid_rrf"], "default": "hybrid_rrf"},
                "top_k": {"type": "integer", "minimum": 1, "maximum": 20, "default": 5},
            },
            "required": ["query"],
        },
    },
    {
        "name": "ingest_doc",
        "description": "Upsert a Markdown document into SQLite WAL store and refresh the Hybrid RAG index.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "doc_id": {"type": "string"},
                "title": {"type": "string"},
                "content": {"type": "string"},
            },
            "required": ["doc_id", "title", "content"],
        },
    },
    {
        "name": "delete_doc",
        "description": "Delete a document by doc_id and invalidate query cache.",
        "inputSchema": {
            "type": "object",
            "properties": {"doc_id": {"type": "string"}},
            "required": ["doc_id"],
        },
    },
    {
        "name": "get_service_metrics",
        "description": "Return document count, indexed chunk count, latency, and cache hit ratio.",
        "inputSchema": {"type": "object", "properties": {}},
    },
]


class RAGMCPServer:
    """Zero-dependency MCP JSON-RPC 2.0 server wrapping SQLiteRAGStore."""

    PROTOCOL_VERSION = "2024-11-05"

    def __init__(self, store: SQLiteRAGStore) -> None:
        self.store = store

    def handle_request(self, message: dict[str, Any]) -> dict[str, Any]:
        req_id = message.get("id")
        method = message.get("method", "")
        params = message.get("params") or {}

        try:
            if method == "initialize":
                return self._ok(
                    req_id,
                    {
                        "protocolVersion": self.PROTOCOL_VERSION,
                        "capabilities": {"tools": {}},
                        "serverInfo": {"name": "hybrid-rag-mcp", "version": "1.0.0"},
                    },
                )
            if method == "tools/list":
                return self._ok(req_id, {"tools": MCP_TOOLS})
            if method == "tools/call":
                name = params.get("name")
                arguments = params.get("arguments") or {}
                result = self._call_tool(name, arguments)
                return self._ok(
                    req_id,
                    {
                        "content": [{"type": "text", "text": json.dumps(result, ensure_ascii=False)}],
                        "structuredContent": result,
                        "isError": False,
                    },
                )
            return self._err(req_id, -32601, f"Method not found: {method}")
        except Exception as exc:
            return self._err(req_id, -32000, str(exc))

    def _call_tool(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        if name == "search_docs":
            req = SearchRequest(
                query=str(args["query"]),
                mode=args.get("mode", "hybrid_rrf"),
                top_k=int(args.get("top_k", 5)),
            )
            return self.store.search(req).model_dump()
        if name == "ingest_doc":
            doc = DocumentIn(
                doc_id=str(args["doc_id"]),
                title=str(args["title"]),
                content=str(args["content"]),
            )
            return self.store.upsert_document(doc)
        if name == "delete_doc":
            doc_id = str(args["doc_id"])
            deleted = self.store.delete_document(doc_id)
            return {"doc_id": doc_id, "deleted": deleted}
        if name == "get_service_metrics":
            return self.store.stats()
        raise ValueError(f"Unknown MCP tool: {name}")

    @staticmethod
    def _ok(req_id: Any, result: dict[str, Any]) -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": req_id, "result": result}

    @staticmethod
    def _err(req_id: Any, code: int, message: str) -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}}

    def serve_stdio(self) -> None:
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            resp = self.handle_request(json.loads(line))
            sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    db = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_DB_PATH
    RAGMCPServer(SQLiteRAGStore(db_path=db)).serve_stdio()
