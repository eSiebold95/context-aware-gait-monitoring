'''
Shared project and model-output paths.
'''

import json
from pathlib import Path


PACKAGE_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_ROOT.parent

MODEL_ROOT = PROJECT_ROOT / 'trained_models'
CV_ROOT = PACKAGE_ROOT / 'cv_results'
PRIVATE_RESULTS_ROOT = PROJECT_ROOT / 'private_results'

with open(PROJECT_ROOT / 'mapping' / 'base_path.txt', 'r') as f:
    BASE_PATH = f.read().strip()


def output_root(path=None):
    '''
    Create and return a directory for confidential fitted models.
    '''

    root = MODEL_ROOT if path is None else Path(path).expanduser().resolve()

    if root != MODEL_ROOT and MODEL_ROOT not in root.parents:
        raise ValueError(f'Output path must be inside {MODEL_ROOT}, got {root}')

    root.mkdir(parents=True, exist_ok=True)
    return root


def cv_output_root(filename):
    '''
    Create and return a directory for aggregate cross-validation summaries.
    '''

    root = CV_ROOT / filename
    root.mkdir(parents=True, exist_ok=True)
    return root


def load_march_ids():
    '''
    Load the private mapping from actual march dates to publication identifiers.
    '''

    with open(PROJECT_ROOT / 'mapping' / 'march_ids.json', 'r', encoding='utf-8') as f:
        return json.load(f)