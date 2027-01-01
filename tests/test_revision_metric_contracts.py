"""A metric must not silently score out-of-contract or duplicate cases."""

from types import SimpleNamespace

import pytest

from petro_alarm_agent.evaluation.ranking import (
    _arguments_correct,
    eval_sop_retrieval_50,
    eval_tool_selection_80,
)


def case(key="q1"):
    return {"query_id": key, "query": "sample", "target_doc_id": "target", "query_type": "sample"}


class Repository:
    def __init__(self, ids):
        self.ids = ids

    def search_sops(self, query, **kwargs):
        return [SimpleNamespace(doc_id=x) for x in self.ids]


def test_result_beyond_top_k_is_not_counted():
    with pytest.raises(ValueError, match="top_k"):
        eval_sop_retrieval_50(repo=Repository(["first", "target"]), queries_data=[case()], top_k=1)


def test_duplicate_retrieval_ids_not_counted():
    with pytest.raises(ValueError, match="duplicate"):
        eval_sop_retrieval_50(repo=Repository(["target", "target"]), queries_data=[case()])


@pytest.mark.parametrize("k", [0, -1, True, 1.5, 21])
def test_invalid_metric_cutoff_rejected(k):
    with pytest.raises(ValueError, match="top_k"):
        eval_sop_retrieval_50(repo=Repository([]), queries_data=[case()], top_k=k)


def test_duplicate_query_ids_rejected():
    with pytest.raises(ValueError, match="query_id"):
        eval_sop_retrieval_50(repo=Repository(["target"]), queries_data=[case(), case()])


def test_empty_tool_cases_rejected_before_model_setup():
    with pytest.raises(ValueError, match="cases"):
        eval_tool_selection_80(settings=None, llm_client=None, cases_data=[])


def test_duplicate_tool_case_ids_rejected_before_model_setup():
    data = {"case_id": "same", "user_message": "sample", "expected_tool": "ask_clarification"}
    with pytest.raises(ValueError, match="case_id"):
        eval_tool_selection_80(settings=None, llm_client=None, cases_data=[data, data])


def test_boolean_does_not_equal_expected_integer_argument():
    assert not _arguments_correct("get_recent_alarms", {"hours": True}, {"hours": 1})
