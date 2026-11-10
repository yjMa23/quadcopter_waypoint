"""Behavioral observation and semantic checkpoint compatibility tests without Kit."""
import copy
import pytest
import torch
from quadcopter_waypoint.utils.reference_loop_contract import TASK_ID, CONTRACT, check_contract, build_observation


def test_schema_preserves_legacy_and_publishes_si_state():
    """The append-only schema exposes signed deck errors, histories and lifecycle."""
    base=torch.arange(22.).reshape(1,22)
    obs=build_observation(base,torch.tensor([[.1,-.2,.25]]),torch.tensor([[1.,2.,3.]]),
                          torch.tensor([[4.,5.,6.]]),torch.tensor([[2.,0.,0.,0.]]),
                          torch.tensor([2]),torch.tensor([.12]),torch.tensor([0.]),torch.tensor([.5]))
    assert obs.shape==(1,42) and torch.isfinite(obs).all()
    torch.testing.assert_close(obs[:,:22],base)
    torch.testing.assert_close(obs[:,22:25],torch.tensor([[.1,-.2,.25]]))
    torch.testing.assert_close(obs[:,31:35],torch.tensor([[1.,0.,0.,0.]]))
    assert obs[0,35:39].tolist()==[0,0,1,0]
    assert obs[0,39:].tolist()==pytest.approx([.12,0,.5])


@pytest.mark.parametrize('field',list(['task','observation','action','physics','evaluator','control']))
def test_same_dimensions_do_not_imply_semantic_compatibility(field):
    """Every version tag is mandatory, including equal-sized interface changes."""
    wrong=copy.deepcopy(CONTRACT); wrong[field]='old'
    with pytest.raises(ValueError,match='incompatible'): check_contract(wrong)
    with pytest.raises(ValueError,match='incompatible'): check_contract({})
    check_contract(copy.deepcopy(CONTRACT))
    assert TASK_ID.endswith('ReferenceLoop-Direct-v1')
