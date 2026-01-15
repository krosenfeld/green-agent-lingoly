import ast
import re

def parse_response(predictions, answers):

    raw_response = predictions
    pred_dict = {}
    try:
        assert "{" in predictions
        if predictions[-1] == "}":
            pred_dict = ast.literal_eval(predictions[predictions.index("{") :])
        elif "}" in predictions:
            pred_dict = ast.literal_eval(
                predictions[predictions.index("{") : predictions.index("}") + 1]
            )
        else:
            pred_dict = ast.literal_eval(
                predictions[predictions.index("{") :] + "}"
            )
    except (SyntaxError, ValueError, AssertionError):
        for k in answers.keys():
            m = re.search(re.escape(str(k)) + """': ([^']+)'[,\\}]""", predictions)
            n = re.search(re.escape(str(k)) + """": ([^"]+)"[,\\}]""", predictions)
            if m:
                pred_dict[k] = m.group()[:-1]
            elif n:
                pred_dict[k] = n.group()[:-1]
            else:
                pred_dict[k] = ""
    if len(pred_dict) == 0:
        responses = {"improper_parsing": predictions}
    else:
        responses = {
            k: pred_dict[k] if k in pred_dict else "" for k in answers.keys()
        }

    return responses, raw_response
