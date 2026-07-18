# SPDX-License-Identifier: Apache-2.0
"""Harness-owned vector index for in-process RAG.

The division of ownership follows the rest of Ignis: MAX owns the embedding
model (max_engine.EmbedEngine, reached through the same in-process seam as the
LLM); Mojo owns the index — the document store, the SIMD cosine-similarity
kernel, and top-k selection. Vectors crossing the boundary are L2-normalized on
the Python side, so the dot product computed here IS cosine similarity.

`Embedder` is a trait for the same reason `Engine` is: `FixtureEmbedder` gives
the eval suite deterministic vectors with no model, so retrieval behavior is
CI-testable. The real `MaxEmbedder` (a PythonObject bridge) lives in ignis.mojo
next to MaxBackend.

Self-tests run from this file's `main()`:
  mojo build -I third_party/EmberJSON -I . ignis_vec.mojo -o ignis-vec-test && ./ignis-vec-test
"""

from emberjson import parse
from std.math import sqrt


struct EmbeddingBatch(Movable):
    """Embedding rows plus the shape asserted by their producer."""

    var dim: Int
    var count: Int
    var data: List[Float32]

    def __init__(out self, dim: Int, count: Int, var data: List[Float32]):
        self.dim = dim
        self.count = count
        self.data = data^


trait Embedder:
    """Turns text into an L2-normalized embedding vector."""

    def embed(mut self, text: String) raises -> List[Float32]: ...

    def embed_many(mut self, texts: List[String]) raises -> EmbeddingBatch:
        """Return a shaped row-major batch, preserving input order."""
        ...


def parse_embed_response(response_json: String) raises -> EmbeddingBatch:
    """Parse max_engine.embed_raw output ({"dim","count","vectors":[[...]]})
    into a flat row-major Float32 buffer (count x dim)."""
    var parsed = parse(response_json)
    ref o = parsed.object()
    var dim = Int(o["dim"].int())
    var count = Int(o["count"].int())
    if dim <= 0 or count < 0:
        raise Error("invalid embedding batch shape")
    var flat = List[Float32]()
    ref rows = o["vectors"].array()
    if len(rows) != count:
        raise Error("embed vector row count != declared count")
    for r in range(len(rows)):
        ref row = rows[r].array()
        if len(row) != dim:
            raise Error("embed row length != dim")
        for c in range(len(row)):
            # components round-trip as JSON numbers; an exact value like 0 may
            # parse as Int64, so accept both numeric types
            if row[c].is_float():
                flat.append(Float32(row[c].float()))
            else:
                flat.append(Float32(Int(row[c].int())))
    if len(flat) != count * dim:
        raise Error("embed flattened length != count * dim")
    return EmbeddingBatch(dim, count, flat^)


struct ScoredDoc(Copyable, Movable):
    var index: Int
    var score: Float32

    def __init__(out self, index: Int, score: Float32):
        self.index = index
        self.score = score


struct VectorIndex(Movable):
    """A flat-buffer vector store with a SIMD dot-product top-k kernel."""

    var dim: Int
    var ids: List[String]
    var titles: List[String]
    var bodies: List[String]
    var data: List[Float32]  # row-major, len == dim * len(ids)

    def __init__(out self, dim: Int):
        self.dim = dim
        self.ids = List[String]()
        self.titles = List[String]()
        self.bodies = List[String]()
        self.data = List[Float32]()

    def count(self) -> Int:
        return len(self.ids)

    def add(mut self, id: String, title: String, body: String, vec: List[Float32]) raises:
        if len(vec) != self.dim:
            raise Error(
                "vector dim " + String(len(vec)) + " != index dim " + String(self.dim)
            )
        self.ids.append(id)
        self.titles.append(title)
        self.bodies.append(body)
        for i in range(len(vec)):
            self.data.append(vec[i])

    def similarity(self, row: Int, query: List[Float32]) raises -> Float32:
        """SIMD dot product of stored row `row` against `query`.

        Both sides are unit vectors (normalized at the Python boundary / in the
        fixture), so this is cosine similarity.
        """
        if len(query) != self.dim:
            raise Error("query dim mismatch")
        comptime W = 8
        var p = self.data.unsafe_ptr() + row * self.dim
        var q = query.unsafe_ptr()
        var acc = SIMD[DType.float32, W](0)
        var j = 0
        while j + W <= self.dim:
            acc = p.load[width=W](j).fma(q.load[width=W](j), acc)
            j += W
        var s = acc.reduce_add()
        while j < self.dim:
            s += p[j] * q[j]
            j += 1
        return s

    def top_k(self, query: List[Float32], k: Int) raises -> List[ScoredDoc]:
        """Indices+scores of the k most similar documents, best first."""
        var scores = List[Float32]()
        for row in range(self.count()):
            scores.append(self.similarity(row, query))
        var taken = List[Bool]()
        for _ in range(len(scores)):
            taken.append(False)
        var out = List[ScoredDoc]()
        var limit = k
        if self.count() < limit:
            limit = self.count()
        for _ in range(limit):
            var best = -1
            var best_score = Float32(-2.0)  # cosine is in [-1, 1]
            for row in range(len(scores)):
                if (not taken[row]) and scores[row] > best_score:
                    best = row
                    best_score = scores[row]
            taken[best] = True
            out.append(ScoredDoc(best, best_score))
        return out^


struct FixtureEmbedder(Embedder, Copyable, Movable):
    """Deterministic test double: keyword-count feature vectors, L2-normalized.

    Same role as FixtureBackend — exercises the exact VectorIndex/search code
    paths in CI with no model. The vectors are explicitly synthetic.
    """

    var features: List[String]

    def __init__(out self):
        self.features = List[String]()
        self.features.append("refund")
        self.features.append("order")
        self.features.append("cache")
        self.features.append("kv")
        self.features.append("tool")
        self.features.append("policy")
        self.features.append("banana")
        self.features.append("mojo")

    def embed(mut self, text: String) raises -> List[Float32]:
        var lower = text.lower()
        var vec = List[Float32]()
        var norm_sq = Float32(0)
        for i in range(len(self.features)):
            var hits = len(lower.split(self.features[i])) - 1
            var v = Float32(hits)
            vec.append(v)
            norm_sq += v * v
        if norm_sq == 0:
            vec[0] = 1.0  # featureless text -> arbitrary fixed unit vector
            norm_sq = 1.0
        var inv = Float32(1.0) / sqrt(norm_sq)
        for i in range(len(vec)):
            vec[i] *= inv
        return vec^

    def embed_many(mut self, texts: List[String]) raises -> EmbeddingBatch:
        var flat = List[Float32]()
        for i in range(len(texts)):
            var row = self.embed(texts[i])
            for j in range(len(row)):
                flat.append(row[j])
        return EmbeddingBatch(len(self.features), len(texts), flat^)


def format_results(index: VectorIndex, results: List[ScoredDoc]) -> String:
    """Render top-k hits as the tool-result text the model sees."""
    if len(results) == 0:
        return "No documents indexed."
    var s = String("")
    for i in range(len(results)):
        var r = results[i].index
        if i > 0:
            s += "\n"
        s += (
            "[" + index.ids[r] + "] " + index.titles[r]
            + " (score " + String(results[i].score) + "): " + index.bodies[r]
        )
    return s


# --- self-tests ---------------------------------------------------------------


def _unit2(x: Float32, y: Float32) -> List[Float32]:
    var v = List[Float32]()
    var inv = Float32(1.0) / sqrt(x * x + y * y)
    v.append(x * inv)
    v.append(y * inv)
    # pad to dim 8 so the SIMD path (W=8) is exercised, not just the tail loop
    for _ in range(6):
        v.append(0.0)
    return v^


def test_simd_matches_scalar() raises:
    var idx = VectorIndex(19)  # odd dim: SIMD body + scalar tail
    var doc = List[Float32]()
    var query = List[Float32]()
    for i in range(19):
        doc.append(Float32(i) * 0.25 - 1.0)
        query.append(Float32(19 - i) * 0.125)
    idx.add("d1", "t", "b", doc)
    var expect = Float32(0)
    for i in range(19):
        expect += doc[i] * query[i]
    var got = idx.similarity(0, query)
    if got != expect:
        raise Error("simd dot != scalar dot")
    print("PASS simd_matches_scalar")


def test_top_k_ordering() raises:
    var idx = VectorIndex(8)
    idx.add("a", "exact", "matches query direction", _unit2(1.0, 0.0))
    idx.add("b", "orthogonal", "no overlap", _unit2(0.0, 1.0))
    idx.add("c", "diagonal", "partial overlap", _unit2(1.0, 1.0))
    var hits = idx.top_k(_unit2(1.0, 0.0), 2)
    if not (len(hits) == 2 and hits[0].index == 0 and hits[1].index == 2):
        raise Error("top_k ordering wrong")
    if not (hits[0].score > 0.999 and hits[1].score > 0.70 and hits[1].score < 0.72):
        raise Error("top_k scores wrong")
    var all_hits = idx.top_k(_unit2(1.0, 0.0), 99)  # k > count clamps
    if len(all_hits) != 3:
        raise Error("k clamp failed")
    print("PASS top_k_ordering")


def test_parse_embed_response() raises:
    var batch = parse_embed_response(
        '{"dim":3,"count":2,"vectors":[[0.5,-0.25,0],[1,0.125,-1]]}'
    )
    if batch.dim != 3 or batch.count != 2 or len(batch.data) != 6:
        raise Error("flat length wrong")
    if not (
        batch.data[0] == 0.5 and batch.data[2] == 0.0
        and batch.data[3] == 1.0 and batch.data[5] == -1.0
    ):
        raise Error("parsed values wrong (incl. int-typed 0/1/-1 components)")
    var count_rejected = False
    try:
        _ = parse_embed_response('{"dim":2,"count":2,"vectors":[[1,0]]}')
    except:
        count_rejected = True
    if not count_rejected:
        raise Error("declared embedding count mismatch accepted")
    print("PASS parse_embed_response")


def test_fixture_embedder_ranking() raises:
    var emb = FixtureEmbedder()
    var idx = VectorIndex(8)
    idx.add("refund", "Refund policy", "refund requires order confirmation",
            emb.embed("refund requires order confirmation"))
    idx.add("kv", "KV cache", "kv cache pages and cache reuse",
            emb.embed("kv cache pages and cache reuse"))
    idx.add("fruit", "Bananas", "banana banana banana",
            emb.embed("banana banana banana"))
    var hits = idx.top_k(emb.embed("how do refunds and orders work"), 1)
    if hits[0].index != 0:
        raise Error("fixture ranking wrong")
    var same = emb.embed("kv cache")
    var again = emb.embed("kv cache")
    for i in range(len(same)):
        if same[i] != again[i]:
            raise Error("fixture not deterministic")
    print("PASS fixture_embedder_ranking")


def test_fixture_embedder_batch() raises:
    var emb = FixtureEmbedder()
    var texts = List[String]()
    texts.append("refund policy")
    texts.append("kv cache")
    var batch = emb.embed_many(texts^)
    var first = emb.embed("refund policy")
    var second = emb.embed("kv cache")
    if (
        batch.count != 2 or batch.dim != len(first)
        or len(batch.data) != len(first) + len(second)
    ):
        raise Error("fixture batch shape wrong")
    for i in range(len(first)):
        if (
            batch.data[i] != first[i]
            or batch.data[len(first) + i] != second[i]
        ):
            raise Error("fixture batch order/value mismatch")
    print("PASS fixture_embedder_batch")


def main() raises:
    test_simd_matches_scalar()
    test_top_k_ordering()
    test_parse_embed_response()
    test_fixture_embedder_ranking()
    test_fixture_embedder_batch()
    print("ignis_vec self-tests: all passed")
