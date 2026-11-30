"""The reference split is the foundation of every reported number.

These tests encode the guarantees the README makes about it: the three sets
are disjoint at the level of chemical groups (so structurally related
molecules cannot leak from train into test) and the sizes match the
published partition.
"""
import os

import pandas as pd
import pytest

from s0_config import GROUP_COL, SMILES_COL, TARGET_COLS

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SPLIT = os.path.join(ROOT, 'split')


@pytest.fixture(scope='module')
def sets():
    names = ('train', 'val', 'test')
    return {n: pd.read_csv(os.path.join(SPLIT, f'{n}_set_multitarget.csv')) for n in names}


def test_published_sizes(sets):
    assert {k: len(v) for k, v in sets.items()} == {'train': 6063, 'val': 794, 'test': 660}


def test_total_molecules_match_dataset(sets):
    assert sum(len(v) for v in sets.values()) == 7517


def test_group_count(sets):
    groups = set().union(*[set(v[GROUP_COL]) for v in sets.values()])
    assert len(groups) == 1242


@pytest.mark.parametrize('a,b', [('train', 'val'), ('train', 'test'), ('val', 'test')])
def test_no_group_shared_between_sets(sets, a, b):
    shared = set(sets[a][GROUP_COL]) & set(sets[b][GROUP_COL])
    assert not shared, f'{len(shared)} chemical groups appear in both {a} and {b}'


@pytest.mark.parametrize('a,b', [('train', 'val'), ('train', 'test'), ('val', 'test')])
def test_no_identical_smiles_shared_between_sets(sets, a, b):
    shared = set(sets[a][SMILES_COL]) & set(sets[b][SMILES_COL])
    assert not shared, f'{len(shared)} identical SMILES appear in both {a} and {b}'


def test_expected_columns(sets):
    for df in sets.values():
        assert set(TARGET_COLS + [SMILES_COL, GROUP_COL]) <= set(df.columns)


def test_every_molecule_has_at_least_one_label(sets):
    for name, df in sets.items():
        assert df[TARGET_COLS].notna().any(axis=1).all(), f'unlabelled molecule in {name}'
