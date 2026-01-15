"""
Adapted from https://github.com/am-bean/lingOly/blob/main/testing/code/scoring.py
"""

import ast
import pandas as pd
import numpy as np

from a2a.types import TaskState
from a2a.utils import new_agent_text_message

import scoring_methods
import paths


def listtostr(l):
    if isinstance(l, list):
        s = ""
        for i in l:
            s += i + ", "
        s = s[:-2]
        return s
    else:
        return l


async def score_responses(agent, response, answers):
    responses = pd.DataFrame(response)

    # responses.set_index("overall_question_n", inplace=True, drop=False)

    responses["correct_answers"] = answers

    responses["model_answers"] = responses["model_answers"].apply(
        lambda x: {k: listtostr(v) for k, v in x.items()}
    )

    responses["exact_match_score"] = responses.apply(
        lambda x: scoring_methods.compute_scores(
            x, scoring_methods.safe_exact, helper=None
        ),
        axis=1,
    )

    responses["bleu_score"] = responses.apply(
        lambda x: scoring_methods.compute_scores(
            x, scoring_methods.safe_bleu, agent.evaluation_modules["bleu"]
        ),
        axis=1,
    )

    responses["rouge_score"] = responses.apply(
        lambda x: scoring_methods.compute_scores(
            x, scoring_methods.safe_rouge, agent.evaluation_modules["rouge"]
        ),
        axis=1,
    )

    responses["chrf_score"] = responses.apply(
        lambda x: scoring_methods.compute_scores(
            x, scoring_methods.safe_chrf, agent.evaluation_modules["chrf"]
        ),
        axis=1,
    )

    return responses


async def unify_responses(agent, responses, updater=None):
    """
    Adapted from https://github.com/am-bean/lingOly/blob/main/testing/code/scoring.ipynb
    """
    if updater is not None:
        await updater.update_status(
            TaskState.working,
            new_agent_text_message("Columns: " + str(responses.columns)),
        )

    responses.set_index("overall_question_n", inplace=True, drop=False)
    # responses["exact_match_score"] = responses["exact_match_score"].apply(
    #     lambda x: ast.literal_eval(x)
    # )
    # responses["model_answers"] = responses["model_answers"].apply(
    #     lambda x: ast.literal_eval(x)
    # )

    responses["correct_answers"] = agent.answers[: len(responses)]

    # responses["bleu_score"] = responses["bleu_score"].apply(
    #     lambda x: ast.literal_eval(x)
    # )
    # responses["rouge_score"] = responses["rouge_score"].apply(
    #     lambda x: ast.literal_eval(x)
    # )
    # responses["chrf_score"] = responses["chrf_score"].apply(
    #     lambda x: ast.literal_eval(x)
    # )

    # Remove questions where there is no correct answer provided
    responses = responses[
        ~responses["correct_answers"].apply(lambda x: "" in x.values())
    ]

    if len(responses) == 0:
        raise RuntimeError("No responses to unify.")

    subquestions_df = pd.DataFrame(
        columns=[
            "overall_question_n",
            "question",
            "subquestion",
            "correct_answer",
            "model_answer",
            "exact_match_score",
            "bleu_score",
            "rouge_score",
            "chrf_score",
        ],
        data=responses.apply(
            lambda x: [
                (
                    x.name,
                    x["questions"],
                    list(x["correct_answers"].keys())[i],
                    list(x["correct_answers"].values())[i],
                    list(x["model_answers"].values())[i],
                    float(x["exact_match_score"][i]),
                    float(x["bleu_score"][i]),
                    float(x["rouge_score"][i]),
                    float(x["chrf_score"][i]),
                )
                for i, j in enumerate(x["correct_answers"])
            ],
            axis=1,
        ).values.sum(),
    )

    if updater is not None:
        await updater.update_status(
            TaskState.working,
            new_agent_text_message(
                "Subquestions: " + str(subquestions_df.head().to_string())
            ),
        )

    # Now unify with metadata
    metadata = pd.read_csv(paths.data / "past-exam-papers.csv")
    metadata.set_index("Overall Question Number", inplace=True)

    subjects_map = {
        "Co": "Compounding",
        "Mo": "Morphology",
        "Nu": "Numbers",
        "Ph": "Phonology",
        "Pho": "Phonology",
        "Se": "Semantics",
        "Sy": "Syntax",
    }

    unified = metadata.merge(
        subquestions_df, left_index=True, right_on="overall_question_n"
    )

    unified["Digital Support"] = unified["Digital Support"].apply(
        lambda x: ast.literal_eval(x)
    )
    unified["Digital Support"] = unified["Digital Support"].apply(
        lambda x: np.mean([float(i) for i in x])
    )

    unified["Speakers"] = unified["Speakers"].apply(lambda x: ast.literal_eval(x))
    unified["Speakers"] = unified["Speakers"].apply(
        lambda x: np.mean([float(i) for i in x])
    )
    unified["log10_Speakers"] = unified["Speakers"].apply(
        lambda x: np.log10(x) if x > 0 else 0
    )

    unified["Level and Score"] = unified["Level and Score"].apply(
        lambda x: ast.literal_eval(x)
    )
    unified["Level and Score"] = unified["Level and Score"].apply(lambda x: x[-1][0])

    unified["Question Format"] = unified["Question Format"].apply(
        lambda x: ast.literal_eval(x)
    )
    unified["Question Format"] = unified["Question Format"].apply(lambda x: x[0])

    unified["Subjects"] = unified["Subjects"].apply(lambda x: ast.literal_eval(x))
    unified["Subjects"] = unified["Subjects"].apply(lambda x: x[0])
    unified["Subjects"] = unified["Subjects"].map(subjects_map)

    eval_names = [k+'_score' for k in list(agent.evaluation_modules.keys())] + ["exact_match_score"]

    result = unified.agg({eval_name: "mean" for eval_name in eval_names})
    result_dict = {
        str(k): value 
        for k, value in result.items()
    }

    # Alsocore by "level and score" and "subjects"

    result = unified.groupby(["Level and Score", "Subjects"]).agg(
        {eval_name: "mean" for eval_name in eval_names}
    )

    if updater is not None:
        await updater.update_status(
            TaskState.working,
            new_agent_text_message(
                "Result: " + str(result.head().to_string())
            ),
        )


    # Stack to create a single Series with a 3-level MultiIndex
    stacked = result.stack()

    # Join the index levels with underscores
    result_dict.update({
        '_'.join(map(str, idx)): value 
            for idx, value in stacked.items()
        }
    )

    return result_dict
