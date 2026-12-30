import json
from pathlib import Path


# --------------------------------------------------
# Military-group assignments
# --------------------------------------------------

def load_military_groups():
    '''
    Load military-group assignments and check for duplicate marches.
    '''

    path = 'mapping/military_groups.json'

    with open(path, 'r') as f:
        groups = json.load(f)

    groups = {int(group): [str(march) for march in marches] for group, marches in groups.items()}

    return groups


# --------------------------------------------------
# Outer and inner cross-validation
# --------------------------------------------------

def get_outer_folds(military_groups: dict):
    '''
    Create outer folds, holding out one entire military group at a time.
    '''

    folds = []

    for test_group in sorted(military_groups):
        development_groups = [g for g in sorted(military_groups) if g != test_group]

        folds.append({
            'test_group': test_group,
            'test_marches': military_groups[test_group],
            'development_groups': development_groups,
            'development_marches': [m for g in development_groups for m in military_groups[g]]
        })

    return folds


def get_inner_folds(military_groups: dict, development_groups: list, n_inner_folds: int = 1):
    '''
    Create inner folds using only the available development military groups.
    '''

    if not 1 <= n_inner_folds <= len(development_groups):
        raise ValueError('Invalid number of inner folds.')

    folds = []

    # deterministic order, identical across modelling stages
    validation_groups = sorted(development_groups, reverse=True)[:n_inner_folds]

    for validation_group in validation_groups:
        train_groups = [g for g in sorted(development_groups) if g != validation_group]

        folds.append({
            'train_groups': train_groups,
            'train_marches': [m for g in train_groups for m in military_groups[g]],
            'validation_group': validation_group,
            'validation_marches': military_groups[validation_group]
        })

    return folds
