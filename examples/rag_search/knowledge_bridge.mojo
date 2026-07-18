# SPDX-License-Identifier: Apache-2.0
"""Read-only Mojo bridge for the persistent local knowledge base.

Usage:

    IGNIS_RAG_PYTHONPATH=/absolute/path/to/examples/rag_search \
      knowledge-bridge ROOT DB QUERY [TOP_K]

The Python module path is explicit by design: the bridge never derives imports
from its current working directory.
"""

from std.python import Python
from std.sys import argv


def main() raises:
    var args = argv()
    if len(args) != 4 and len(args) != 5:
        raise Error("usage: knowledge-bridge ROOT DB QUERY [TOP_K]")

    var os = Python.import_module("os")
    var sys = Python.import_module("sys")
    var python_path = String(os.getenv("IGNIS_RAG_PYTHONPATH", ""))
    if python_path.byte_length() == 0:
        raise Error("IGNIS_RAG_PYTHONPATH must name the knowledge-base module directory")

    _ = sys.path.insert(0, python_path)
    var knowledge_base = Python.import_module("knowledge_base")
    var top_k = String("5")
    if len(args) == 5:
        top_k = String(args[4])

    print(
        String(
            knowledge_base.compact_search_json(
                String(args[1]), String(args[2]), String(args[3]), top_k
            )
        )
    )
