"""Multi-turn evaluators: LLM judges over a whole simulated conversation's transcript."""

from langchain.chat_models import init_chat_model
from openevals.llm import create_llm_as_judge

GOAL_PROMPT = """You grade a conversation between a user and a research assistant.

<conversation>
{outputs}
</conversation>

The user's goal and the success criteria:
{inputs}

By the end of the conversation, did the assistant meet the goal and every success criterion?"""

MEMORY_PROMPT = """You grade whether a research assistant kept track of a conversation.

<conversation>
{outputs}
</conversation>

Memory requirement: {reference_outputs}

Did the assistant's later answers correctly use what was said earlier? Fail if it lost the
earlier topic, asked again for something already given, or answered about something else.
Pass if the requirement never came up because the user didn't ask a follow-up."""


def transcript(trajectory: list[dict]) -> str:
    return "\n\n".join(f"{m['role'].upper()}: {m['content']}" for m in trajectory)


def make_multiturn_evaluators(judge_model: str) -> list:
    judge = init_chat_model(judge_model, max_retries=8)  # SDK backoff honours 429s
    goal = create_llm_as_judge(prompt=GOAL_PROMPT, judge=judge, feedback_key="goal_completion")
    memory = create_llm_as_judge(prompt=MEMORY_PROMPT, judge=judge, feedback_key="memory_recall")

    def goal_completion(inputs: dict, outputs: dict, reference_outputs: dict) -> dict:
        criteria = "\n".join(f"- {c}" for c in reference_outputs["success_criteria"])
        return goal(inputs=f"{inputs['goal']}\n{criteria}", outputs=outputs["transcript"])

    def memory_recall(outputs: dict, reference_outputs: dict) -> dict:
        return memory(
            outputs=outputs["transcript"], reference_outputs=reference_outputs["memory_check"]
        )

    return [goal_completion, memory_recall]
