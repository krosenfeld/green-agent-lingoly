from typing import Any
from pydantic import BaseModel, HttpUrl, ValidationError
from a2a.server.tasks import TaskUpdater
from a2a.types import Message, TaskState, Part, TextPart, DataPart
from a2a.utils import get_message_text, new_agent_text_message

from messenger import Messenger

import datasets
import dotenv
import evaluate
import logging
import pandas as pd

from load_questions import load_all_questions
from response import parse_response
from score import score_responses, unify_responses

dotenv.load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("administrator")

class EvalRequest(BaseModel):
    """Request format sent by the AgentBeats platform to green agents."""

    participants: dict[str, HttpUrl]  # role -> agent URL
    config: dict[str, Any]


class Agent:
    # Fill in: list of required participant roles, e.g. ["pro_debater", "con_debater"]
    required_roles: list[str] = ["test_taker"]
    # Fill in: list of required config keys, e.g. ["topic", "num_rounds"]
    required_config_keys: list[str] = ["questions_limit"]

    def __init__(self):
        logger.info("Administrator initializing")

        self.messenger = Messenger()

        # Initialize empty lists for prompts, answers, and indices
        self.prompts = []
        self.answers = []
        self.indices = []

        self.evaluation_modules: dict[str, evaluate.Metric] = {
            # loading these is the slowest part of scoring, so passing them in avoids loading every time
            "bleu": evaluate.load("bleu"),
            "rouge": evaluate.load("rouge"),
            "chrf": evaluate.load("chrf"),
        }

    def validate_request(self, request: EvalRequest) -> tuple[bool, str]:
        missing_roles = set(self.required_roles) - set(request.participants.keys())
        if missing_roles:
            return False, f"Missing roles: {missing_roles}"

        missing_config_keys = set(self.required_config_keys) - set(
            request.config.keys()
        )
        if missing_config_keys:
            return False, f"Missing config keys: {missing_config_keys}"

        # Add additional request validation here

        return True, "ok"

    async def run(self, message: Message, updater: TaskUpdater) -> None:
        """Implement your agent logic here.

        Args:
            message: The incoming message
            updater: Report progress (update_status) and results (add_artifact)

        Use self.messenger.talk_to_agent(message, url) to call other agents.
        """
        input_text = get_message_text(message)

        try:
            request: EvalRequest = EvalRequest.model_validate_json(input_text)
            ok, msg = self.validate_request(request)
            if not ok:
                await updater.reject(new_agent_text_message(msg))
                return
        except ValidationError as e:
            await updater.reject(new_agent_text_message(f"Invalid request: {e}"))
            return

        # Replace example code below with your agent logic
        # Use request.participants to get participant agent URLs by role
        # Use request.config for assessment parameters

        await updater.update_status(
            TaskState.working,
            new_agent_text_message(
                f"Starting assessment.\n{request.model_dump_json()}"
            ),
        )

        try:

            # Load the data
            dataset = datasets.load_dataset("ambean/lingOly", split="test")
            self.prompts, self.answers, self.indices = load_all_questions(dataset)

            # Limit the number of questions to the questions_limit
            max_ind = min(request.config["questions_limit"], len(self.prompts))
            self.prompts = self.prompts[:max_ind]
            self.answers = self.answers[:max_ind]
            self.indices = self.indices[:max_ind]

            results = None
            for i, (prompt, answer, index) in enumerate(zip(self.prompts, self.answers, self.indices)):
                await updater.update_status(
                    TaskState.working,
                    new_agent_text_message(
                        f"Getting responses for question {i}."
                    ),
                )
                responses = await self.get_responses(
                    request.participants, prompt, answer, updater=updater
                )
                rs = {
                    "questions": prompt,
                    # "overall_question_n": batch["overall_question_n"][0],
                    "overall_question_n": index,
                    "model_answers": responses,
                    # "raw_response": raw_response,
                }
                await updater.update_status(
                    TaskState.working,
                    new_agent_text_message(
                        f"Scoring responses for question overall question number {index}."
                    ),
                )
                scored_responses = await score_responses(self, [rs])
                if results is None:
                    results = scored_responses
                else:
                    results = pd.concat([results, scored_responses])

            responses = results

            responses.to_csv("responses.csv")

            await updater.update_status(
                TaskState.working,
                new_agent_text_message(
                    "Unifying responses."
                ),
            )

            result = await unify_responses(self, responses, updater)


            await updater.add_artifact(
                parts=[
                    Part(root=TextPart(text="I have finished scoring the responses.")),
                    Part(
                        root=DataPart(
                            data=result
                        )
                    ),
                ],
                name="Result",
            )

        finally:
            self.messenger.reset()

    async def get_responses(self, participants, question, answer, updater = None):
        """Adapted from https://github.com/am-bean/lingOly/blob/main/testing/code/prompt_models.py"""

        if updater is not None:
            await updater.update_status(
                TaskState.working,
                new_agent_text_message(
                    f"Getting responses for question {question}."
                ),
            )

        prediction = await self.messenger.talk_to_agent(
            question, str(participants["test_taker"]), new_conversation=True
        )

        if updater is not None:
            await updater.update_status(
                TaskState.working,
                new_agent_text_message(
                    f"Received response: {prediction}."
                ),
            )

        responses, _ = parse_response(prediction, answer)
        return responses
