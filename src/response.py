"""
Response parsing module for extracting structured predictions from model outputs.

This module provides functionality to parse dictionary-like responses from model
predictions, handling various formats and edge cases where the output may not
be perfectly formatted JSON or Python dictionary syntax.
"""

import ast
import re


def parse_response(predictions, answers):
    """
    Parse a predictions string to extract a dictionary of key-value pairs.

    This function attempts to extract a dictionary from the predictions string
    using multiple parsing strategies:
    1. Primary: Uses ast.literal_eval() to safely parse Python dictionary syntax
    2. Fallback: Uses regex patterns to extract key-value pairs when literal_eval fails

    Input Parsing Logic:
    --------------------
    The function first checks if the predictions string contains a "{" character.
    If found, it attempts to extract a complete dictionary using ast.literal_eval():
    
    - If the string ends with "}": Extracts from first "{" to end of string
    - If "}" appears in the middle: Extracts from first "{" to first "}"
    - If no "}" is found: Appends "}" to the substring starting from first "{"
    
    If literal_eval fails (SyntaxError, ValueError, or no "{" found), the function
    falls back to regex-based parsing:
    - Searches for each expected key from the answers dictionary
    - Uses two regex patterns: one for single-quoted values, one for double-quoted
    - Extracts the value following the key until a quote and comma/brace is found
    
    If all parsing fails and no dictionary is extracted, returns a special
    "improper_parsing" response containing the raw predictions string.

    Args:
        predictions (str): Raw string output from the model that should contain
                          a dictionary-like structure with key-value pairs.
        answers (dict): Dictionary containing the expected keys. Used to:
                       - Determine which keys to extract during regex fallback
                       - Structure the final output dictionary

    Returns:
        tuple: A tuple containing:
            - responses (dict): Parsed dictionary with keys from `answers` and
                               values from parsed predictions. If parsing fails
                               completely, contains {"improper_parsing": predictions}.
            - raw_response (str): The original predictions string unchanged.

    Example:
        >>> predictions = "Here is my answer: {'key1': 'value1', 'key2': 'value2'}"
        >>> answers = {'key1': '', 'key2': ''}
        >>> responses, raw = parse_response(predictions, answers)
        >>> responses
        {'key1': 'value1', 'key2': 'value2'}
    """
    raw_response = predictions
    pred_dict = {}
    
    # Primary parsing strategy: Use ast.literal_eval() to parse Python dictionary syntax
    try:
        assert "{" in predictions
        
        # Case 1: Dictionary ends at the end of the string
        if predictions[-1] == "}":
            pred_dict = ast.literal_eval(predictions[predictions.index("{") :])
        # Case 2: Dictionary is in the middle of the string
        elif "}" in predictions:
            pred_dict = ast.literal_eval(
                predictions[predictions.index("{") : predictions.index("}") + 1]
            )
        # Case 3: Dictionary starts but closing brace is missing - append it
        else:
            pred_dict = ast.literal_eval(
                predictions[predictions.index("{") :] + "}"
            )
    except (SyntaxError, ValueError, AssertionError):
        # Fallback parsing strategy: Use regex to extract key-value pairs
        # This handles cases where the dictionary syntax is malformed or mixed
        # with other text that prevents literal_eval from working
        for k in answers.keys():
            # Pattern 1: Match single-quoted values (e.g., 'key': 'value')
            m = re.search(re.escape(str(k)) + """': ([^']+)'[,\\}]""", predictions)
            # Pattern 2: Match double-quoted values (e.g., "key": "value")
            n = re.search(re.escape(str(k)) + """": ([^"]+)"[,\\}]""", predictions)
            
            if m:
                pred_dict[k] = m.group()[:-1]
            elif n:
                pred_dict[k] = n.group()[:-1]
            else:
                # Key not found in predictions - set empty string
                pred_dict[k] = ""
    
    # Build final response dictionary
    if len(pred_dict) == 0:
        # Complete parsing failure - return special marker
        responses = {"improper_parsing": predictions}
    else:
        # Map parsed values to expected keys, filling missing keys with empty strings
        responses = {
            k: pred_dict[k] if k in pred_dict else "" for k in answers.keys()
        }

    return responses, raw_response
