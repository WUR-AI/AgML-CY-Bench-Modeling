"""Dashboard map series converted to paired-bootstrap frames."""

from cybench.config import KEY_LOC, KEY_TARGET, KEY_YEAR
from cybench.runs.analysis.temporal_paired_from_dashboard import (
    extract_js_assignment,
    frames_from_map_dataset,
)


def test_extract_js_assignment_reads_object_and_array():
    html = 'const DATA = [{"metric": "r"}];\nconst MAP_DATA = {"years": [2018]};\n'
    assert extract_js_assignment(html, "DATA") == [{"metric": "r"}]
    assert extract_js_assignment(html, "MAP_DATA") == {"years": [2018]}


def test_frames_keep_region_years_present_for_both_yield_and_prediction():
    dataset = {
        "actual_by_year": {
            "2018": {"A": 1.0, "B": 2.0},
            "2019": {"A": 3.0},
        },
        "models_by_year": {
            "trend": {
                "2018": {"A": 1.5, "C": 9.0},
                "2019": {"A": 2.5, "B": 8.0},
            }
        },
    }
    frames = frames_from_map_dataset(dataset, ["trend", "missing"])
    assert list(frames) == ["trend"]
    got = frames["trend"].sort_values([KEY_LOC, KEY_YEAR])
    assert got[KEY_LOC].tolist() == ["A", "A"]
    assert got[KEY_YEAR].tolist() == [2018, 2019]
    assert got[KEY_TARGET].tolist() == [1.0, 3.0]
    assert got["preds"].tolist() == [1.5, 2.5]
