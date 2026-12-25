import pytest

from bruhos.schemas import Episode, Step
from bruhos.trace.lerobot import to_lerobot_frames


def _make_ep(obs_before=None, t: float = 1.0) -> Episode:
    step = Step(
        index=0,
        t=t,
        call={"skill": "stand", "args": {}},
        outcome={"status": "ok"},
        obs_before={"imu": None, "line": None, "objects": None} if obs_before is None else obs_before,
        kind="skill",
        hash="b" * 64,
    )
    return Episode(episode_id="ep1", instruction="Stand.", brain="rules", body="sim", started_at=0.0, steps=[step], success=True)


@pytest.mark.parametrize("bad_idx", [True, False, -1])
def test_to_lerobot_frames_rejects_bool_or_negative_indices(bad_idx):
    ep = _make_ep()
    with pytest.raises(ValueError):
        to_lerobot_frames(ep, episode_index=bad_idx)
    with pytest.raises(ValueError):
        to_lerobot_frames(ep, start_index=bad_idx)


def test_to_lerobot_frames_handles_null_sections_and_rejects_nan():
    frames = to_lerobot_frames(_make_ep())
    assert len(frames) == 1
    assert frames[0]["observation.state"] == [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]

    bad_ep = _make_ep(obs_before={"imu": {"roll_deg": float("nan")}})
    with pytest.raises(ValueError, match="imu.roll_deg"):
        to_lerobot_frames(bad_ep)
