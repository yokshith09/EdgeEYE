import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "build_dataset", Path(__file__).parents[1] / "scripts" / "build_dataset.py")
bd = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bd)


def test_split_logs_never_shares_a_log():
    stems = {f"f{i}": f"log{i % 10}" for i in range(100)}  # 10 logs, 10 frames each
    a, b = bd.split_logs(stems, 0.5, seed=0)
    assert len(a) + len(b) == 100
    assert not {stems[s] for s in a} & {stems[s] for s in b}
    assert len({stems[s] for s in a}) == 5
