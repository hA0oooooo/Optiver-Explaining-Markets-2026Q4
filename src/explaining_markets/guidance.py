"""Conservative guidance features from supplied call facts, without external data."""
import re

GUIDANCE = re.compile(r"\b(?:guidance|outlook|forecast)\b", re.I)
METRICS = {
    "eps": r"\b(?:eps|earnings per share)\b",
    "revenue": r"\b(?:revenue|sales|net interest income|nii)\b",
    "profit": r"\b(?:ebitda|ebit|operating income|operating profit|net income)\b",
    "margin": r"\b(?:margin|margins)\b",
    "cash_flow": r"\b(?:free cash flow|fcf|cash conversion)\b",
    "expenses": r"\b(?:expenses?|capex|capital expenditures?)\b",
}
ACTIONS = {
    "up": re.compile(r"\b(?:rais(?:e[ds]|ing)|increas(?:e[ds]|ing)|upgrad(?:e[ds]|ing))\b", re.I),
    "down": re.compile(r"\b(?:lower(?:s|ed|ing)|reduc(?:e[ds]|ing)|cut(?:s|ting)?|decreas(?:e[ds]|ing))\b", re.I),
    "same": re.compile(r"\b(?:maintain(?:s|ed|ing)?|reaffirm(?:s|ed|ing)?|reiterat(?:e[ds]?|ing)|unchanged)\b", re.I),
}
NUMBER = r"[-+]?\d+(?:,\d{3})*(?:\.\d+)?"
UNIT = r"(?:percentage points?|basis points?|billion|million|thousand|percent|bps|%)"
AMOUNT = rf"\$?\s*{NUMBER}\s*(?:{UNIT})?"
RANGE = rf"{AMOUNT}(?:\s*(?:-|–|—|to|and)\s*{AMOUNT})?"
PARSE_RANGE = re.compile(rf"\$?\s*(?P<a>{NUMBER})\s*(?P<ua>{UNIT})?(?:\s*(?:-|–|—|to|and)\s*\$?\s*(?P<b>{NUMBER})\s*(?P<ub>{UNIT})?)?", re.I)
RELATIONS = [
    re.compile(rf"\b(?:to|at|of)\s+(?P<new>{RANGE}).{{0,100}}?\bfrom\s+(?:(?:the|a|prior|previous|previously|range|guidance|outlook|of|at|approximately)\s+)*(?P<old>{RANGE})", re.I),
    re.compile(rf"\bfrom\s+(?P<old>{RANGE})\s*(?:growth\s*)?\bto\s+(?P<new>{RANGE})", re.I),
]
FEATURE_NAMES = [f"{metric}_{kind}" for metric in ["all", *METRICS]
                 for kind in ["up", "down", "same", "range_present", "relative_change"]]


def midpoint(text):
    match = PARSE_RANGE.fullmatch(text.strip())
    if not match:
        return None
    a, b = float(match["a"].replace(",", "")), match["b"]
    ua, ub = (match["ua"] or "").lower(), (match["ub"] or "").lower()
    ua, ub = ua or ub, ub or ua
    def convert(value, unit):
        if unit in ("%", "percent") or unit.startswith("percentage point"):
            return value, "percent"
        if unit in ("bps", "basis point", "basis points"):
            return value / 100, "percent"
        return value * {"thousand": 1e3, "million": 1e6, "billion": 1e9}.get(unit, 1), "level"
    a, kind = convert(a, ua)
    if b is None:
        return a, kind
    b, other_kind = convert(float(b.replace(",", "")), ub)
    return ((a + b) / 2, kind) if kind == other_kind else None


def comparable_change(text):
    """Only explicit new/old ranges with compatible units and nearby guidance."""
    anchor = GUIDANCE.search(text)
    if not anchor:
        return None
    for relation in RELATIONS:
        match = relation.search(text, anchor.end())
        if not match:
            continue
        new, old = midpoint(match["new"]), midpoint(match["old"])
        if not new or not old or new[1] != old[1] or abs(old[0]) < 1e-8:
            continue
        # Require a shared scale when only one side writes million/billion.
        new_scaled = bool(re.search(r"\b(?:billion|million|thousand)\b", match["new"], re.I))
        old_scaled = bool(re.search(r"\b(?:billion|million|thousand)\b", match["old"], re.I))
        if new_scaled != old_scaled:
            continue
        return max(-1., min(1., (new[0] - old[0]) / abs(old[0])))
    return None


def guidance_features(bundle):
    values = dict.fromkeys(FEATURE_NAMES, 0.)
    quantities = {metric: [] for metric in ["all", *METRICS]}
    for item in bundle.get("items", []):
        if item.get("id") != "earnings-call-facts":
            continue
        for fact in item.get("content", []):
            if not isinstance(fact, str) or not GUIDANCE.search(fact):
                continue
            anchors = list(GUIDANCE.finditer(fact))
            directions = set()
            for direction, pattern in ACTIONS.items():
                for match in pattern.finditer(fact):
                    before = fact[max(0, match.start()-24):match.start()]
                    if re.search(r"\b(?:not|never|previously)\s+(?:\w+\s+){0,2}$", before, re.I):
                        continue
                    bridges = [fact[match.end():anchor.start()] if match.start()<anchor.start()
                               else fact[anchor.end():match.start()] for anchor in anchors]
                    if not any(len(bridge)<=80 and not re.search(r"[,;]|\b(?:year.over.year|reflecting|despite|although|with|compared)\b", bridge, re.I)
                               for bridge in bridges):
                        continue
                    directions.add(direction)
            if len(directions) != 1:
                continue
            direction = directions.pop()
            metrics = [name for name, pattern in METRICS.items() if re.search(pattern, fact, re.I)]
            for metric in ["all", *metrics]:
                values[f"{metric}_{direction}"] += 1
            # Multiple metrics or mixed actions make numerical attribution ambiguous.
            if len(metrics) != 1 or direction == "same":
                continue
            anchor = anchors[0]
            nearby = [match for match in re.finditer(METRICS[metrics[0]], fact, re.I)
                      if abs(match.start()-anchor.start())<=48
                      and not re.search(r"[,;]", fact[min(match.end(),anchor.end()):max(match.start(),anchor.start())])]
            if not nearby:
                continue
            change = comparable_change(fact)
            if change is None or (direction == "up" and change < 0) or (direction == "down" and change > 0):
                continue
            for metric in ["all", *metrics]:
                quantities[metric].append(change)
    for metric, changes in quantities.items():
        values[f"{metric}_range_present"] = float(bool(changes))
        values[f"{metric}_relative_change"] = sum(changes) / len(changes) if changes else 0.
        for direction in ACTIONS:
            values[f"{metric}_{direction}"] = min(3., values[f"{metric}_{direction}"])
    return values
