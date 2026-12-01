"""Malformed tool calls: told to the agent and retried, the same way on every provider.

A model sometimes means to call a tool but sends output that cannot be read as one:
reasoning text before the JSON arguments, broken JSON, an unclosed XML tag. Providers
report this in different ways:

    Route                          What reaches the agent loop
    -----------------------------  ---------------------------------------------------
    Ollama, parsed by the server   ``ResponseError`` (``error parsing tool call``,
                                   ``XML syntax error``, ``expected element type``)
    Ollama, parsed by the client   ``OutputParserException``
    OpenAI, Azure, Anthropic       an ``AIMessage`` with ``invalid_tool_calls``

Left alone, the first ends the whole run as an error, and the last silently ends the
agent's turn: LangGraph routes on ``tool_calls`` only, so a worker hands back to the
Supervisor and the Supervisor or single agent stops. ``call_with_feedback`` treats all
three as one event: it sends the model the parser's error and asks for the call again.
This extends the rule the feature tools already follow (their docstring: model
mistakes are answered with a message telling the model what to do instead). Wrong tool
names and arguments that fail a tool's schema are already answered by LangGraph's tool
node, on every provider.

- A retry is a model call: it spends one call of the run's budget (``call_budget.py``),
  so a team that needs retries pays for them like any other call.
- After ``MAX_MALFORMED_IN_A_ROW`` malformed calls in a row in one turn, the run stops
  with ``MalformedToolCalls`` (an error the team caused, scored 0, never retried).
- A recovered turn is one ``AIMessage``: the successful reply, carrying the token usage
  of the failed attempts too (so they are priced) and, under
  ``response_metadata[MALFORMED_KEY]``, each attempt's error (so they are counted). The
  retry's feedback is not saved in the state: once the call is fixed, the next turn
  has no use for it.

Only tool-call parse failures are caught. Every other error, including Ollama's
``token repeat limit reached`` (a model stuck repeating itself, which feedback does not
fix), passes through unchanged.

- ``ToolCallFeedback`` applies this to a worker, as middleware.
- ``bind_with_feedback`` applies it to the Supervisor and the single agent. They are
  built by ``create_supervisor``, which takes no middleware, so their model is bound to
  its tools here and wrapped; ``create_supervisor`` sees the tools already bound and
  uses the model as given.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from langchain.agents.middleware import AgentMiddleware, ModelRequest, ModelResponse
from langchain_core.exceptions import OutputParserException
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, convert_to_messages
from langchain_core.messages.ai import add_usage
from langchain_core.prompt_values import PromptValue
from langchain_core.runnables import RunnableBinding, RunnableConfig
from langchain_core.tools import BaseTool
from langgraph_supervisor.supervisor import _supports_disable_parallel_tool_calls

from .call_budget import ModelCallBudget

# Malformed calls in a row, within one turn, that stop the run.
MAX_MALFORMED_IN_A_ROW = 5

# Key in a recovered reply's response_metadata: the errors of the attempts before it.
MALFORMED_KEY = "malformed_tool_calls"

# Name stamped on the feedback message.
FEEDBACK_MESSAGE_NAME = "tool_call_feedback"

# Ollama's own tool-call parser failing (gpt-oss's harmony format, the qwen XML format).
# Matched on text because Ollama raises one ``ResponseError`` class for everything.
_OLLAMA_PARSE_ERRORS = ("error parsing tool call", "XML syntax error",
                        "expected element type")

# Longest error text echoed back to the model; a runaway reply can be very long.
_MAX_ERROR_CHARS = 2000


class MalformedToolCalls(Exception):
    """An agent sent ``MAX_MALFORMED_IN_A_ROW`` malformed tool calls in a row. The
    team's result, not the provider failing, so it is never retried."""


def malformed_call_error(exc: BaseException) -> Optional[str]:
    """The parser's error if ``exc`` is a tool call that could not be parsed, else None.

    Ollama's ``ResponseError`` is matched by class name, so this module imports no
    provider package.
    """
    if isinstance(exc, OutputParserException):
        return str(exc)
    if (any(k.__name__ == "ResponseError" for k in type(exc).__mro__)
            and any(text in str(exc) for text in _OLLAMA_PARSE_ERRORS)):
        return str(exc)
    return None


def invalid_calls_error(reply: AIMessage) -> Optional[str]:
    """The parser's error for a reply carrying ``invalid_tool_calls``, else None."""
    if not reply.invalid_tool_calls:
        return None
    return "; ".join(f"tool '{c.get('name')}' with arguments {c.get('args')!r}: "
                     f"{c.get('error') or 'arguments are not valid JSON'}"
                     for c in reply.invalid_tool_calls)


def feedback_message(error: str) -> HumanMessage:
    """What the model is told after a malformed tool call. The same for every model."""
    if len(error) > _MAX_ERROR_CHARS:
        error = error[:_MAX_ERROR_CHARS] + " ...[truncated]"
    return HumanMessage(
        content=("Your last reply could not be read as a tool call. The parser "
                 f"reported: {error}\n\nCall exactly one tool. Its arguments must be a "
                 "single JSON object that matches the tool's schema, with no other text "
                 "inside the tool call. Put any reasoning in your message, not in the "
                 "tool call's arguments."),
        name=FEEDBACK_MESSAGE_NAME)


def call_with_feedback(call: Callable[[List[BaseMessage]], AIMessage],
                       budget: ModelCallBudget, agent: str) -> AIMessage:
    """``call([])``, retried with feedback while its tool call cannot be parsed.

    Args:
        call: one model call; its argument is the messages to add after the agent's
            own (the feedback and budget count of each retry so far).
        budget: the run's budget; every retry spends one call of it.
        agent: the agent's name, for the budget and the errors.

    Raises ``MalformedToolCalls`` after ``MAX_MALFORMED_IN_A_ROW`` malformed calls, and
    ``ModelCallLimit`` when a retry would go past the budget.
    """
    errors: List[str] = []
    usage: Optional[Dict[str, Any]] = None
    extra: List[BaseMessage] = []
    while True:
        try:
            reply = call(extra)
        except Exception as exc:
            error = malformed_call_error(exc)
            if error is None:
                raise
            cause: Optional[BaseException] = exc
        else:
            error = invalid_calls_error(reply)
            if error is None:
                if errors:
                    reply.usage_metadata = add_usage(usage, reply.usage_metadata)
                    reply.response_metadata = {**reply.response_metadata,
                                               MALFORMED_KEY: errors}
                return reply
            usage = add_usage(usage, reply.usage_metadata)
            cause = None
        errors.append(error)
        if len(errors) >= MAX_MALFORMED_IN_A_ROW:
            raise MalformedToolCalls(
                f"{agent} sent {len(errors)} malformed tool calls in a row; last: "
                f"{error[:300]}") from cause
        extra = [*extra, feedback_message(error), budget.spend(agent)]


def recovered_malformed_calls(messages: Sequence[Any]) -> List[Tuple[str, str]]:
    """``(agent, error)`` of every malformed tool call a later attempt fixed, read from
    the recovered replies among ``messages``."""
    return [(str(m.name), error) for m in messages
            for error in (getattr(m, "response_metadata", None) or {}).get(MALFORMED_KEY, [])]


def malformed_count(messages: Sequence[Any], error_type: Optional[str]) -> int:
    """Malformed tool calls in a run: the recovered ones on its ``messages``, plus the
    ``MAX_MALFORMED_IN_A_ROW`` that stopped it if its ``error_type`` says so."""
    stopped = MAX_MALFORMED_IN_A_ROW if error_type == MalformedToolCalls.__name__ else 0
    return len(recovered_malformed_calls(messages)) + stopped


class ToolCallFeedback(AgentMiddleware):
    """``call_with_feedback`` for a worker. Goes last in the middleware list, so a retry
    adds its feedback to exactly the messages the worker's model was shown."""

    def __init__(self, budget: ModelCallBudget, agent_name: str) -> None:
        super().__init__()
        self.budget = budget
        self.agent_name = agent_name

    def wrap_model_call(self, request: ModelRequest,
                        handler: Callable[[ModelRequest], ModelResponse]) -> ModelResponse:
        def call(extra: List[BaseMessage]) -> AIMessage:
            response = handler(request.override(messages=[*request.messages, *extra])
                               if extra else request)
            assert response.structured_response is None and len(response.result) == 1, \
                "workers have no structured output, so a reply is one message"
            reply = response.result[0]
            assert isinstance(reply, AIMessage), f"a model replied {type(reply).__name__}"
            return reply

        return ModelResponse(result=[call_with_feedback(call, self.budget, self.agent_name)])


class _FeedbackBinding(RunnableBinding):
    """A model bound to its tools whose ``invoke`` is ``call_with_feedback``. Still a
    ``RunnableBinding`` with ``tools`` in its kwargs, so LangGraph sees the tools as
    already bound and does not bind them again (which would drop this wrapper)."""

    budget: Any = None
    agent: str = ""

    def invoke(self, input: Any, config: Optional[RunnableConfig] = None,
               **kwargs: Any) -> AIMessage:
        messages = (input.to_messages() if isinstance(input, PromptValue)
                    else convert_to_messages(input))

        def call(extra: List[BaseMessage]) -> AIMessage:
            return RunnableBinding.invoke(self, [*messages, *extra], config, **kwargs)

        return call_with_feedback(call, self.budget, self.agent)

    async def ainvoke(self, input: Any, config: Optional[RunnableConfig] = None,
                      **kwargs: Any) -> AIMessage:
        raise NotImplementedError("teams run synchronously; add an async retry if needed")


def bind_with_feedback(model: BaseChatModel, tools: Sequence[BaseTool],
                       budget: ModelCallBudget, agent: str) -> RunnableBinding:
    """``model`` bound to ``tools`` the way ``create_supervisor`` binds them (no parallel
    tool calls where the model supports turning them off), with feedback on malformed
    tool calls. Pass it to ``create_supervisor`` with exactly these ``tools``."""
    bound = (model.bind_tools(tools, parallel_tool_calls=False)
             if _supports_disable_parallel_tool_calls(model) else model.bind_tools(tools))
    assert isinstance(bound, RunnableBinding) and "tools" in bound.kwargs, \
        f"{type(model).__name__}.bind_tools returned {type(bound).__name__}"
    return _FeedbackBinding(bound=bound.bound, kwargs=bound.kwargs, config=bound.config,
                            config_factories=bound.config_factories,
                            custom_input_type=bound.custom_input_type,
                            custom_output_type=bound.custom_output_type,
                            budget=budget, agent=agent)
