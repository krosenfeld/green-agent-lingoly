import pytest
import datasets
import os
from src.load_questions import load_all_questions

import dotenv
dotenv.load_dotenv()

@pytest.fixture(scope="module")
def dataset():
    """Load the dataset once for all tests in this module."""
    return datasets.load_dataset("ambean/lingOly", split="test")

def test_hf_token():
    assert os.environ.get("HF_TOKEN") is not None

def test_load_dataset(dataset):
    assert len(dataset) > 0

def test_load_all_questions(dataset):
    questions, answers, indices = load_all_questions(dataset)
    assert len(questions) == len(answers) == len(indices)
    assert len(questions) == 204

