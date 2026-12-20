"""Pydantic models: suite config (input) and run results (output).

Suite config is loaded from YAML and validated at load time so malformed suites
fail with a clear message before any LLM call is made. Result models are what the
run engine produces and the reporter renders.
"""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, ConfigDict, Field


class ConfigError(Exception):
    """Raised when a suite file is missing, malformed, or semantically invalid."""


# --- Suite configuration (input) -------------------------------------------


class TargetConfig(BaseModel):
    """How to call the app under test.

    type=http  -> POST/GET an endpoint, extract response_path from JSON.
    type=fn    -> import "module:callable", call with the test input string.
    type=cli   -> run a shell command, feed input on stdin, read stdout.
    """

    model_config = ConfigDict(extra="forbid")

    type: str = "http"
    # http
    url: str | None = None
    method: str = "POST"
    body_template: str | None = None
    headers: dict[str, str] = Field(default_factory=dict)
    response_path: str | None = None  # dotted path into JSON, e.g. "answer" or "data.text"
    timeout: float = 30.0
    # optional metadata for target cost accounting
    model: str | None = None
    # fn
    function: str | None = None  # "module:callable"
    # cli
    command: str | None = None  # shell command; input piped to stdin


class JudgeConfig(BaseModel):
    """LLM-as-judge provider settings. Defaults to OpenRouter with a free model.

    Supports provider=openrouter, ollama, openai, or anthropic. base_url
    overrides the provider's default URL.
    """

    model_config = ConfigDict(extra="forbid")

    provider: str = "openrouter"
    model: str = "google/gemma-4-31b-it:free"
    api_key_env: str | None = None  # derived from provider when omitted
    base_url: str | None = None  # default derived from provider when omitted
    embed_model: str = "text-embedding-3-small"  # used by semantic_similarity
    temperature: float = 0.1

    def resolved_api_key_env(self) -> str:
        if self.api_key_env is not None:
            return self.api_key_env
        p = self.provider.lower()
        if p == "openai":
            return "OPENAI_API_KEY"
        if p == "anthropic":
            return "ANTHROPIC_API_KEY"
        if p == "gemini":
            return "GEMINI_API_KEY"
        if p == "ollama":
            return ""
        return "OPENROUTER_API_KEY"

    def resolved_base_url(self) -> str:
        if self.base_url:
            return self.base_url
        p = self.provider.lower()
        if p == "ollama":
            return "http://localhost:11434/v1"
        if p == "openai":
            return "https://api.openai.com/v1"
        if p == "anthropic":
            return "https://api.anthropic.com/v1"
        if p == "gemini":
            return "https://generativelanguage.googleapis.com/v1beta/openai"
        return "https://openrouter.ai/api/v1"


class EvaluatorSpec(BaseModel):
    """One evaluator attached to a test case.

    Common params for every evaluator type live here; the registry validates that
    the params an evaluator needs are present when it is built (per-type checks).
    """

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    type: str
    name: str | None = None  # optional human label shown in the report
    # shared / per-type params
    value: str | None = None  # exact_match, substring_contains, substring_not_contains
    pattern: str | None = None  # regex_match
    rubric: str | None = None  # llm_judge
    pass_threshold: float = 0.7  # llm_judge, semantic_similarity
    max_ms: float | None = None  # latency
    reference: str | None = None  # semantic_similarity
    json_schema_def: dict | None = Field(default=None, alias="schema")  # json_schema
    case_sensitive: bool = True  # substring / exact match / decision_model
    # decision_model params
    expected_label: str | None = None
    label_path: str | None = None
    confidence_path: str | None = None
    min_confidence: float | None = None
    # cascade (fast verifier -> LLM judge escalation) params
    verifier_fn: str | None = None  # "module:callable"
    verifier_url: str | None = None  # HTTP POST endpoint returning {"score", "reasoning"}
    verifier_decision_model: str | None = None  # e.g. "gemini-decision-2" (0 output tokens)
    escalate_low: float = 0.4
    escalate_high: float = 0.7
    # gemini_decision (Google Gemini Decisions API /v1beta/decisions) params
    decision_model: str = "gemini-decision-2"
    question_type: str = "noul"  # "noul" | "choice" | "score"
    instructions: str | None = None  # defaults to rubric when omitted
    criteria: dict[str, str] | list[str] | None = None
    api_key_env: str | None = None  # defaults to GEMINI_API_KEY
    decision_url: str | None = None  # optional override for local testing


class GateVerdict(str, Enum):
    SHIP = "ship"
    WARN = "warn"
    BLOCK = "block"


class GatePolicy(BaseModel):
    """Declarative release-decision gate attached to a suite or CLI check."""

    model_config = ConfigDict(extra="forbid")

    min_pass_rate: float = 1.0
    warn_pass_rate: float | None = None
    use_ci_lower_bound: bool = False
    min_mean_score: float | None = None
    hard_tags: list[str] = Field(default_factory=list)
    max_latency_p95_ms: float | None = None
    max_cost_usd: float | None = None
    max_error_rate: float = 0.0
    max_skip_rate: float = 0.10  # block release if too many evaluator checks SKIP (e.g. judge outage)


class GateCheck(BaseModel):
    name: str
    status: str  # "pass" | "warn" | "fail"
    actual: str
    threshold: str
    detail: str | None = None


class GateDecision(BaseModel):
    verdict: GateVerdict
    checks: list[GateCheck] = Field(default_factory=list)


class ConversationTurn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    role: str = "user"
    content: str


class TestCase(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    input: str | list[str | ConversationTurn]
    session_id: str | None = None
    response: str | None = None  # optional pre-recorded response/transcript (skips live target call)
    tags: list[str] = Field(default_factory=list)
    evaluators: list[EvaluatorSpec] = Field(min_length=1)

    def normalized_turns(self) -> list[ConversationTurn]:
        if isinstance(self.input, str):
            return [ConversationTurn(role="user", content=self.input)]
        turns: list[ConversationTurn] = []
        for item in self.input:
            if isinstance(item, str):
                turns.append(ConversationTurn(role="user", content=item))
            else:
                turns.append(item)
        return turns

    def display_input(self) -> str:
        if isinstance(self.input, str):
            return self.input
        return "\n".join(f"{t.role}: {t.content}" for t in self.normalized_turns())


class Suite(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    target: TargetConfig | None = None  # may be supplied/overridden via CLI --target
    llm_judge: JudgeConfig = Field(default_factory=JudgeConfig)
    concurrency: int = 5  # default max test cases in flight at once
    target_concurrency: int | None = None  # overrides concurrency for target calls
    judge_concurrency: int | None = None  # bounds in-flight judge/embedding calls
    judge_rps: float | None = None  # optional max judge requests per second
    trials: int = Field(default=1, ge=1)  # repeated trials per case for pass@k / pass^k
    min_trial_pass_rate: float = Field(default=1.0, ge=0.0, le=1.0)
    gate: GatePolicy | None = None
    cost_matrix: dict[str, dict[str, float]] | None = None  # expected -> predicted -> cost
    tests: list[TestCase] = Field(min_length=1)


# --- Run results (output) ---------------------------------------------------


class EvalStatus(str, Enum):
    PASS = "pass"
    FAIL = "fail"
    SKIP = "skip"  # evaluator could not produce a verdict (non-fatal)
    ERROR = "error"  # evaluator raised unexpectedly


class EvalResult(BaseModel):
    """Verdict from a single evaluator on a single case."""

    evaluator_type: str
    name: str | None = None
    status: EvalStatus
    score: float | None = None  # 0..1 where meaningful
    reasoning: str | None = None  # judge reasoning or rule detail
    judge_tokens: int = 0  # prompt+completion tokens spent (llm_judge / cascade)
    judge_prompt_tokens: int = 0
    judge_completion_tokens: int = 0
    metadata: dict = Field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return self.status is EvalStatus.PASS


class TrialResult(BaseModel):
    """Single trial outcome when a suite runs with trials > 1."""

    trial_index: int
    passed: bool
    response_text: str | None = None
    latency_ms: float | None = None
    target_error: str | None = None
    results: list[EvalResult] = Field(default_factory=list)


class CaseResult(BaseModel):
    """Everything that happened for one test case."""

    id: str
    input: str
    session_id: str | None = None
    transcript: list[ConversationTurn] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)
    response_text: str | None = None
    latency_ms: float | None = None
    target_error: str | None = None
    target_prompt_tokens: int = 0
    target_completion_tokens: int = 0
    target_tokens: int = 0
    target_cost_usd: float = 0.0
    results: list[EvalResult] = Field(default_factory=list)
    # Multi-trial reliability metrics (populated when Suite.trials > 1)
    trials: list[TrialResult] = Field(default_factory=list)
    trial_pass_rate: float | None = None
    pass_at_k: float | None = None  # 1.0 if at least 1 trial passed
    pass_all_k: float | None = None  # 1.0 if every trial passed (pass^k)
    min_trial_pass_rate: float = 1.0

    @property
    def passed(self) -> bool:
        """A case passes when no evaluator FAILs or ERRORs (or clears min_trial_pass_rate)."""
        if self.trials:
            rate = self.trial_pass_rate if self.trial_pass_rate is not None else 0.0
            return rate >= self.min_trial_pass_rate - 1e-9
        if self.target_error:
            return False
        if not self.results:
            return False
        return all(r.status in (EvalStatus.PASS, EvalStatus.SKIP) for r in self.results)


class ClassMetrics(BaseModel):
    precision: float
    recall: float
    f1: float
    support: int


class ClassificationMetrics(BaseModel):
    """Aggregated decision-model / classifier performance & calibration."""

    total: int
    accuracy: float
    macro_precision: float
    macro_recall: float
    macro_f1: float
    ece: float | None = None
    brier_score: float | None = None
    total_misclassification_cost: float | None = None
    mean_misclassification_cost: float | None = None
    per_class: dict[str, ClassMetrics] = Field(default_factory=dict)
    confusion_matrix: dict[str, dict[str, int]] = Field(default_factory=dict)


class RunStats(BaseModel):
    total: int = 0
    passed: int = 0
    failed: int = 0
    pass_rate: float = 0.0
    pass_rate_ci_low: float | None = None
    pass_rate_ci_high: float | None = None
    mean_score: float | None = None
    trials: int = 1
    pass_at_k_rate: float | None = None
    pass_all_k_rate: float | None = None
    latency_p50: float | None = None
    latency_p95: float | None = None
    latency_max: float | None = None
    judge_tokens: int = 0
    judge_prompt_tokens: int = 0
    judge_completion_tokens: int = 0
    judge_cost_usd: float = 0.0
    target_tokens: int = 0
    target_cost_usd: float = 0.0
    cost_usd: float = 0.0
    cascade_total: int = 0
    cascade_escalated: int = 0
    cascade_escalation_rate: float | None = None
    total_evaluators: int = 0
    skipped_evaluators: int = 0
    skip_rate: float = 0.0
    classification: ClassificationMetrics | None = None


class RunResult(BaseModel):
    suite_name: str
    judge_model: str
    cases: list[CaseResult] = Field(default_factory=list)
    stats: RunStats = Field(default_factory=RunStats)
    gate_decision: GateDecision | None = None
