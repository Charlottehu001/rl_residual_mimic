"""Read-only integration checks of the released frozen engineering suites."""
import pytest
from perception.replay_rgb_baseline import validate

@pytest.mark.parametrize('suite,expected',[('nominal',3),('placement',6),('load-friction',3)])
def test_released_suite_retains_all_cases_sources_and_controller(suite,expected):
    plan,cases=validate(suite)
    assert plan.is_dir()
    assert len(cases)==expected
    assert all(len(c['case_sha256'])==64 for c in cases)

def test_unknown_suite_rejected():
    with pytest.raises(ValueError,match='Unknown frozen suite'):validate('best_only')
