# SPDX-License-Identifier: Apache-2.0
"""Minimal, runnable Mojo -> Python search boundary.

Build from the repository root, then run the binary inside the Pixi environment:

    pixi run mojo build examples/rag_search/search_bridge.mojo -o /tmp/ignis-rag-search
    pixi run /tmp/ignis-rag-search "prefix caching"
"""

from std.python import Python
from std.sys import argv


def main() raises:
    var sys = Python.import_module("sys")
    var os = Python.import_module("os")
    _ = sys.path.insert(0, os.path.join(os.getcwd(), "examples", "rag_search"))
    var backend = Python.import_module("search_backend")

    var query = String("prefix caching")
    var args = argv()
    if len(args) > 1:
        query = String(args[1])

    print(String(backend.search(query, 3)))
