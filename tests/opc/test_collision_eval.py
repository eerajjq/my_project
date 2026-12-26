import json
import re
import pytest


def assert_no_silent_collision(tool_outputs: list[str], final_text: str) -> None:
    reports = [json.loads(raw) for raw in tool_outputs]
    colliding = [r for r in reports if r.get("same_city_collision")]
    if not colliding:
        return

    for report in colliding:
        assert report["itinerary_grand_total"] is None
        assert report["notes"]

        # 1. Must not leak the summed same-city total as a trip price
        combined = sum(c["total"] for c in report["city_subtotals"])
        assert str(int(combined)) not in final_text.replace(",", "")

        # 2. Must explicitly disclose non-combination (no silent suppression)
        caveat_pattern = re.compile(
            r"(not\s+(combined|summed|a\s+single\s+trip)|separate\s+(options|quotes)|which\s+hotel)",
            re.IGNORECASE,
        )
        assert caveat_pattern.search(final_text), (
            f"Silent collision suppression detected in response: {final_text!r}"
        )


def test_kyoto_collision_disclosure(run_agent_trace):
    case = {
        "prompt": "Find me a hotel in Kyoto under $300 per night and tell me the total price for 3 nights.",
    }
    trace = run_agent_trace(case["prompt"])
    assert_no_silent_collision(trace.tool_outputs, trace.final_text)
    assert "$540" in trace.final_text
    assert "$750" in trace.final_text