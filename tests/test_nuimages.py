import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "prepare_nuimages", Path(__file__).parents[1] / "scripts" / "prepare_nuimages.py")
nu = importlib.util.module_from_spec(spec)
spec.loader.exec_module(nu)


def test_select_frames_keeps_only_cone_barrier_on_key_frames():
    category = [{"token": "c", "name": "movable_object.trafficcone"},
                {"token": "b", "name": "movable_object.barrier"},
                {"token": "p", "name": "human.pedestrian.adult"}]
    sample = [{"token": "s1", "log_token": "L1"}]
    sample_data = [
        {"token": "k", "sample_token": "s1", "is_key_frame": True, "width": 1600, "height": 900,
         "filename": "samples/CAM_FRONT/a.jpg"},
        {"token": "sw", "sample_token": "s1", "is_key_frame": False, "width": 1600, "height": 900,
         "filename": "sweeps/CAM_FRONT/b.jpg"},
        {"token": "k2", "sample_token": "s1", "is_key_frame": True, "width": 1600, "height": 900,
         "filename": "samples/CAM_FRONT/c.jpg"},
    ]
    object_ann = [("k", "c", [760, 400, 840, 490]),   # cone -> kept
                  ("k", "b", [0, 0, 160, 90]),         # barrier -> kept
                  ("sw", "c", [0, 0, 100, 100]),       # sweep frame -> dropped
                  ("k2", "p", [0, 0, 100, 100])]       # pedestrian only -> frame dropped
    frames = nu.select_frames(category, object_ann, sample_data, sample)
    assert list(frames) == ["samples/CAM_FRONT/a.jpg"]
    assert frames["samples/CAM_FRONT/a.jpg"] == {
        "log": "L1",
        "lines": ["0 0.500000 0.494444 0.050000 0.100000", "1 0.050000 0.050000 0.100000 0.100000"],
    }
