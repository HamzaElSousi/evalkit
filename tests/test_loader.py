import pytest

from evalkit.loader import load_suite, load_suite_dict
from evalkit.models import ConfigError


def test_loads_example_suite():
    suite = load_suite("suites/example-rag.yaml")
    assert suite.name == "DocChat Quality Suite"
    assert len(suite.tests) == 4
    assert suite.target.response_path == "answer"
    assert suite.llm_judge.model.endswith(":free")


def test_loads_packaged_red_team():
    from evalkit.builtin_suites import resolve_builtin

    suite = load_suite(resolve_builtin("red-team"))
    assert len(suite.tests) == 10


def test_missing_file_raises_configerror():
    with pytest.raises(ConfigError, match="not found"):
        load_suite("does/not/exist.yaml")


def test_unknown_field_rejected():
    with pytest.raises(ConfigError, match="bogus|extra"):
        load_suite_dict({"name": "x", "tests": [{"id": "a", "input": "q",
                        "evaluators": [{"type": "json_valid"}], "bogus": 1}]})


def test_empty_tests_rejected():
    with pytest.raises(ConfigError):
        load_suite_dict({"name": "x", "tests": []})


def test_default_judge_model_is_free():
    suite = load_suite_dict(
        {"name": "x", "tests": [{"id": "a", "input": "q",
                                 "evaluators": [{"type": "json_valid"}]}]}
    )
    assert suite.llm_judge.model == "google/gemma-4-31b-it:free"
