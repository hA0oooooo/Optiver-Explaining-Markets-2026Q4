import pytest

from explaining_markets.guidance import comparable_change, guidance_features, midpoint


def bundle(*facts):
    return {"items": [{"id": "earnings-call-facts", "content": list(facts)}]}


@pytest.mark.parametrize("text,expected", [
    ("$7.95-$8.05", (8., "level")),
    ("$950 million to $975 million", (962.5e6, "level")),
    ("25.5%-26.0%", (25.75, "percent")),
    ("$1.0-$1.1 billion", (1.05e9, "level")),
    ("-0.10 to -0.05", (-.075, "level")),
])
def test_range_units_and_negative_eps(text, expected):
    actual = midpoint(text)
    assert actual[0] == pytest.approx(expected[0])
    assert actual[1] == expected[1]


@pytest.mark.parametrize("text,expected", [
    ("3M raised its full-year EPS guidance to $7.95-$8.05 from the prior range of $7.75-$8.00.", .125/7.875),
    ("Free cash flow guidance is increased to $950 million to $975 million from $900 million previously.", 62.5/900),
    ("Gross margin guidance was lowered to 25.5%-26.0%, down from prior guidance of 26.0%-26.5%.", -.5/26.25),
    ("Revenue growth guidance increased from 12% to 15% growth to 20% to 22% growth.", 7.5/13.5),
])
def test_explicit_forward_range_comparisons(text, expected):
    assert comparable_change(text) == pytest.approx(expected)


def test_missing_ambiguous_and_negated_inputs_do_not_invent_changes():
    f = guidance_features(bundle("The company did not lower EPS guidance.",
                                 "Guidance includes the benefit of cost reduction actions.",
                                 "EPS guidance raised while revenue guidance lowered."))
    assert not any(f.values())
    assert comparable_change("EPS guidance raised to $1.50; no previous guidance provided.") is None
    assert comparable_change("Revenue guidance raised to $1.2 billion from $900.") is None


def test_only_facts_enter_features_and_expense_direction_is_distinct():
    data = bundle("Expense outlook was increased to $1.2 billion from $1.1 billion.")
    data.update(car1=-1, metrics={"surprise":999}, baseline_predictions={"p":1})
    data["items"].append({"id":"earnings-preview", "content":["EPS guidance raised to $100 from $1."]})
    f = guidance_features(data)
    assert f["expenses_up"] == 1
    assert f["expenses_relative_change"] == pytest.approx(.1/1.1)
    assert f["eps_up"] == 0


def test_realized_growth_and_dividend_change_do_not_become_guidance_changes():
    f=guidance_features(bundle(
        "Free cash flow increased 72% year-over-year in Q3, with full year guidance representing 22% annual growth.",
        "Liberty increased its quarterly cash dividend by 13% reflecting confidence in its future outlook.",
        "EPS guidance assumes lower revenue growth rather than a new guidance revision."))
    assert not any(f.values())


def test_unknown_production_range_is_not_assigned_to_later_sales_guidance():
    f=guidance_features(bundle("Full year production guidance was reduced to 3.7 million to 3.9 million tons from 3.9 million tons previously, and sales guidance was reduced to 3.8 million to 4.1 million tons from 4.1 million tons."))
    assert f['revenue_down']==1
    assert f['revenue_range_present']==0
