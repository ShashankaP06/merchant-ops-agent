"""Scripted stand-ins for an LLM client, shared by the agent and triage tests."""
import copy
import json


class FakeLLM:
    """Returns scripted OpenAI-style responses in order and records every request.

    A scripted response that is an exception is raised instead, e.g.
    AllProvidersFailed to simulate every provider being down.

    It only needs `chat()`: run_agent accepts anything with that method (duck typing),
    the same idea as the fake `transport` in test_providers.py.
    """

    def __init__(self, *responses, provider="fake"):
        self.responses = list(responses)
        self.provider = provider
        self.requests: list[dict] = []

    def chat(self, messages, tools=None):
        # Deep copy: the loop keeps appending to the same list, and we want to
        # see exactly what the model was sent at each step.
        self.requests.append({"messages": copy.deepcopy(messages), "tools": tools})
        if not self.responses:
            raise AssertionError("FakeLLM ran out of scripted responses")
        response = self.responses.pop(0)
        if isinstance(response, Exception):  # script a provider outage
            raise response
        return {**response, "_provider": self.provider}


def answer(text):
    return {"choices": [{"message": {"role": "assistant", "content": text}}]}


def tool_call(id_, name, args):
    """args is a dict for readability; the wire format is a JSON string."""
    return {"id": id_, "type": "function",
            "function": {"name": name, "arguments": json.dumps(args)}}


def calls(*tcs, content=None):
    return {"choices": [{"message": {"role": "assistant", "content": content,
                                     "tool_calls": list(tcs)}}]}
