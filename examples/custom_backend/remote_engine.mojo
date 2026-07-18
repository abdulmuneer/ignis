# SPDX-License-Identifier: Apache-2.0
"""Reusable OpenAI-compatible implementation of Ignis's Engine trait."""

from emberjson import parse
from ignis import Engine, EngineResult
from std.python import Python, PythonObject


struct RemoteBackend(Engine, Copyable, Movable):
    """OpenAI-compatible Engine with an optional server-free response fixture.

    Leave ``fixture_response_json`` empty for real HTTP.  Supplying a response
    selects the same recorded in-memory transport used by the contract tests.
    ``last_request_had_tools`` is fixture-only inspection state.
    """

    var py: PythonObject
    var endpoint: String
    var model: String
    var api_key: String
    var fixture_response_json: String
    var fixture_status: Int
    var last_request_had_tools: Bool

    def __init__(
        out self,
        endpoint: String,
        model: String,
        api_key: String = "EMPTY",
        fixture_response_json: String = "",
        fixture_status: Int = 200,
    ) raises:
        var sys = Python.import_module("sys")
        var os = Python.import_module("os")
        _ = sys.path.insert(
            0, os.path.join(os.getcwd(), "examples", "custom_backend")
        )
        self.py = Python.import_module("remote_backend")
        self.endpoint = endpoint
        self.model = model
        self.api_key = api_key
        self.fixture_response_json = fixture_response_json
        self.fixture_status = fixture_status
        self.last_request_had_tools = False

    def _decode(mut self, response_json: String) raises -> EngineResult:
        var parsed = parse(response_json)
        ref o = parsed.object()

        self.last_request_had_tools = False
        if "fixture_request" in o:
            ref request = o["fixture_request"].object()
            ref payload = request["payload"].object()
            self.last_request_had_tools = "tools" in payload

        return EngineResult(
            String(o["text"].string()),
            Int(o["prompt_tokens"].int()),
            Int(o["cached_tokens"].int()),
            Int(o["generated_tokens"].int()),
            String(o["cache_source"].string()),
            String(o["kv_flush_status"].string()),
            String(o["diagnostic"].string()),
            String(o["metrics_source"].string()),
        )

    def generate(
        mut self,
        messages_json: String,
        tools_json: String,
        max_new_tokens: Int,
        allow_tools: Bool,
    ) raises -> EngineResult:
        if self.fixture_response_json != "":
            return self._decode(
                String(
                    self.py.fixture_call(
                        messages_json,
                        tools_json,
                        max_new_tokens,
                        self.endpoint,
                        self.model,
                        self.api_key,
                        self.fixture_response_json,
                        allow_tools,
                        self.fixture_status,
                    )
                )
            )
        return self._decode(
            String(
                self.py.call(
                    messages_json,
                    tools_json,
                    max_new_tokens,
                    self.endpoint,
                    self.model,
                    self.api_key,
                    allow_tools,
                )
            )
        )
