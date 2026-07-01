from pathlib import Path


RUNBOOK_DIR = Path("rag/runbooks")


FAULT_TO_RUNBOOK = {
    "congestion": "congestion.md",
    "mpls_underlay_degradation": "mpls_underlay_degradation.md",
    "bgp_route_flap": "bgp_route_flap.md",
    "policy_drift": "policy_drift.md",
}


def retrieve_runbook(fault_type: str) -> str:
    """
    Simple local retrieval.
    This is our first RAG-style component:
    predicted fault type -> matching local runbook.
    """

    filename = FAULT_TO_RUNBOOK.get(fault_type)

    if not filename:
        return "No matching local runbook found for this fault type."

    file_path = RUNBOOK_DIR / filename

    if not file_path.exists():
        return f"Runbook file missing: {file_path}"

    return file_path.read_text(encoding="utf-8")


if __name__ == "__main__":
    test_fault = "mpls_underlay_degradation"
    print(retrieve_runbook(test_fault))

