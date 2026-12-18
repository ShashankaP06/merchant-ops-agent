"""Grounding: order IDs and ₹ amounts in model prose must come from the tools (ticket #22)."""
import json

import pytest

from merchant_ops import grounding as g


def test_order_ids_in_reads_every_spelling_normalize_order_id_accepts():
    assert g.order_ids_in("ORD-1001, ord_1002, Ord-1003 and XORD-3, word_4") == \
        {"ORD-1001", "ORD-1002", "ORD-1003"}


@pytest.mark.parametrize("text, value, paise", [
    ("₹2,097 at risk", 2097.0, False),
    ("Rs. 2097.00 at risk", 2097.0, True),
    ("Rs.2097", 2097.0, False),
    ("INR 499", 499.0, False),
    ("2097 INR", 2097.0, False),
    ("2,097 rupees", 2097.0, False),
    ("₹ 1,00,000 lost", 100000.0, False),
    ("worth ₹3,396.00.", 3396.0, True),  # the full stop ends the sentence, not the number
])
def test_amounts_are_read_with_the_same_rules_as_the_data(text, value, paise):
    [(_, got, with_paise)] = g.amounts_in(text)
    assert (got, with_paise) == (value, paise)


def test_a_currency_marker_with_a_malformed_number_is_unreadable():
    assert g.amounts_in("₹1,2345") == [("₹1,2345", None, False)]


def test_bare_numbers_are_counts_not_amounts():
    assert g.amounts_in("4 failed orders in the last 7 days, 2 of them retried") == []
    assert g.amounts_in("3 hrs 5 mins") == []


ORDERS = {"ORD-1120": {"order_id": "ORD-1120", "amount_inr": 499.0,
                       "failure_reason": "INSUFFICIENT_FUNDS"},
          "ORD-1010": {"order_id": "ORD-1010", "amount_inr": 299.0,
                       "failure_reason": "BANK_TIMEOUT"},
          "ORD-1074": {"order_id": "ORD-1074", "amount_inr": 1299.0,
                       "failure_reason": "UPI_PIN_INCORRECT"}}
TRACE = [{"name": "get_failed_payments",
          "result": json.dumps({"total": 3, "items": list(ORDERS.values())})}]


def check(summary, items=None):
    items = list(ORDERS.values()) if items is None else items
    return g.summary_problems(summary, orders=ORDERS, items=items, trace=TRACE)


CLEAN = {"order_ids": [], "amounts": []}


@pytest.mark.parametrize("summary", [
    "3 failed orders worth ₹2,097.00 need a recovery step.",
    "3 failed orders worth ₹2,097 need a recovery step.",
    "Rs. 2097.00 is at risk across 3 orders.",
    "₹2097 at risk; the largest is ord_1074 (₹1,299), a wrong UPI PIN.",
    "ORD-1120 (₹499) and ORD-1010 (₹299.00) can be recovered soon.",
    "Three payments failed; most need a new payment link.",  # no numbers at all
])
def test_grounded_summaries_pass(summary):
    assert check(summary) == CLEAN


def test_per_reason_and_all_fetched_totals_are_allowed():
    shown = [ORDERS["ORD-1120"], ORDERS["ORD-1010"]]
    assert check("₹798 shown, ₹2,097 fetched in all.", items=shown) == CLEAN
    assert check("₹1,299 of it is from a wrong UPI PIN.") == CLEAN


@pytest.mark.parametrize("summary, bad", [
    ("ORD-1999 failed 4 times.", {"order_ids": ["ORD-1999"], "amounts": []}),
    ("ord_1999 failed.", {"order_ids": ["ORD-1999"], "amounts": []}),
    ("₹52,000 at risk.", {"order_ids": [], "amounts": ["₹52,000"]}),
    ("₹2,098 at risk.", {"order_ids": [], "amounts": ["₹2,098"]}),          # off by a rupee
    ("about ₹2,100 at risk.", {"order_ids": [], "amounts": ["₹2,100"]}),    # loose rounding
    ("₹2,097.50 at risk.", {"order_ids": [], "amounts": ["₹2,097.50"]}),    # paise must be exact
    ("₹2.1k at risk.", {"order_ids": [], "amounts": ["₹2.1"]}),             # unsupported form
    ("₹1,2345 at risk.", {"order_ids": [], "amounts": ["₹1,2345"]}),        # unreadable
])
def test_ungrounded_summaries_are_caught(summary, bad):
    assert check(summary) == bad


def test_whole_rupee_rounding_allows_half_a_rupee_either_side():
    orders = {"ORD-1": {"order_id": "ORD-1", "amount_inr": 1299.5, "failure_reason": "OTHER"}}
    trace = [{"name": "get_failed_payments",
              "result": json.dumps({"items": list(orders.values())})}]
    run = lambda s: g.summary_problems(s, orders=orders, items=list(orders.values()), trace=trace)
    assert run("₹1,299 at risk.") == CLEAN and run("₹1,300 at risk.") == CLEAN
    assert run("₹1,301 at risk.")["amounts"] == ["₹1,301"]
    assert run("₹1,299.00 at risk.")["amounts"] == ["₹1,299.00"]


def test_describe_names_what_was_wrong():
    assert g.describe({"order_ids": ["ORD-1999"], "amounts": ["₹52,000"]}) == \
        "order ID ORD-1999 and amount ₹52,000 not returned by any tool"
