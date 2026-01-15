"""
Adapted from https://github.com/am-bean/lingOly/blob/main/testing/code/scoring.py
"""

import ast
import pandas as pd
import numpy as np

import scoring_methods

def listtostr(l):
    if isinstance(l, list):
        s = ""
        for i in l:
            s += i + ", "
        s = s[:-2]
        return s
    else:
        return l

def score_responses(agent, response_dict):

    responses = pd.DataFrame(response_dict)
    responses.set_index("overall_question_n", inplace=True)

    responses["correct_answers"] = agent.answers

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
        lambda x: scoring_methods.compute_scores(x, scoring_methods.safe_bleu, agent.evaluation_modules["bleu"]), axis=1
    )

    responses["rouge_score"] = responses.apply(
        lambda x: scoring_methods.compute_scores(x, scoring_methods.safe_rouge, agent.evaluation_modules["rouge"]),
        axis=1,
    )

    responses["chrf_score"] = responses.apply(
        lambda x: scoring_methods.compute_scores(x, scoring_methods.safe_chrf, agent.evaluation_modules["chrf"]),
        axis=1,
    )

    return responses

def unify_responses(agent, responses):
    """ 
    Adapted from https://github.com/am-bean/lingOly/blob/main/testing/code/scoring.ipynb
    """
    
    responses.set_index("overall_question_n", inplace=True)
    responses["exact_match_score"] = responses["exact_match_score"].apply(
        lambda x: ast.literal_eval(x)
    )
    responses["model_answers"] = responses["model_answers"].apply(
        lambda x: ast.literal_eval(x)
    )
    responses["correct_answers"] = agent.answers[:len(responses)]

    responses["bleu_score"] = responses["bleu_score"].apply(
        lambda x: ast.literal_eval(x)
    )
    responses["rouge_score"] = responses["rouge_score"].apply(
        lambda x: ast.literal_eval(x)
    )
    responses["chrf_score"] = responses["chrf_score"].apply(
        lambda x: ast.literal_eval(x)
    )

    # Remove questions where there is no correct answer provided
    responses = responses[
        ~responses["correct_answers"].apply(lambda x: "" in x.values())
    ]

    # Now unify with metadata
    metadata = pd.read_csv("../data/past-exam-papers.csv")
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

    unified = metadata.merge(responses, left_index=True, right_on="overall_question_n")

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