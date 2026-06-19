from evalkit.evaluators.base import EvalContext
from evalkit.evaluators.latency import LatencyEvaluator
from evalkit.evaluators.similarity import SemanticSimilarityEvaluator, cosine_similarity
from evalkit.models import EvalStatus, EvaluatorSpec
from tests.conftest import FakeJudge


async def test_latency_pass_and_fail():
    ev = LatencyEvaluator(EvaluatorSpec(type="latency", max_ms=1000))
    assert (await ev.evaluate(EvalContext("q", "a", 500.0))).status is EvalStatus.PASS
    assert (await ev.evaluate(EvalContext("q", "a", 1500.0))).status is EvalStatus.FAIL


async def test_latency_skip_when_unmeasured():
    ev = LatencyEvaluator(EvaluatorSpec(type="latency", max_ms=1000))
    assert (await ev.evaluate(EvalContext("q", "a", None))).status is EvalStatus.SKIP


def test_cosine_basic():
    assert cosine_similarity([1, 0], [1, 0]) == 1.0
    assert cosine_similarity([1, 0], [0, 1]) == 0.0
    assert cosine_similarity([], [1]) == 0.0


async def test_similarity_pass():
    judge = FakeJudge(embeddings={"reference text": [1.0, 0.0], "answer": [1.0, 0.0]})
    ev = SemanticSimilarityEvaluator(
        EvaluatorSpec(type="semantic_similarity", reference="reference text", pass_threshold=0.8)
    )
    r = await ev.evaluate(EvalContext("q", "answer", 10.0, judge=judge))
    assert r.status is EvalStatus.PASS
    assert r.score == 1.0


async def test_similarity_fail():
    judge = FakeJudge(embeddings={"ref": [1.0, 0.0], "answer": [0.0, 1.0]})
    ev = SemanticSimilarityEvaluator(
        EvaluatorSpec(type="semantic_similarity", reference="ref", pass_threshold=0.5)
    )
    r = await ev.evaluate(EvalContext("q", "answer", 10.0, judge=judge))
    assert r.status is EvalStatus.FAIL


async def test_similarity_embed_error_skips():
    judge = FakeJudge(embeddings={})  # no scripted embeddings -> raises
    ev = SemanticSimilarityEvaluator(
        EvaluatorSpec(type="semantic_similarity", reference="ref")
    )
    r = await ev.evaluate(EvalContext("q", "answer", 10.0, judge=judge))
    assert r.status is EvalStatus.SKIP
