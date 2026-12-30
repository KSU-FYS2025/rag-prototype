from google.genai import types


def plan_after_tool_responses(
    plan: list[dict], tool_responses: list[types.FunctionResponse]
) -> list[dict]:
    """Applies the live agent's tool responses to the plan the way the voice websocket does.

    navigate replaces the whole plan and resolve_clarification replaces one action.
    Returns the same list object when nothing changed the plan.
    """
    for tool_response in tool_responses:
        result = tool_response.response or {}
        if tool_response.name == "navigate" and "actions" in result:
            plan = sorted(result["actions"], key=lambda action: action["order"])
        elif tool_response.name == "resolve_clarification" and "action" in result:
            resolved = result["action"]
            plan = [
                resolved if action["order"] == resolved["order"] else action
                for action in plan
            ]
    return plan
