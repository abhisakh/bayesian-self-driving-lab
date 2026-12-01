"""Tests for reading real-lab experiment logs."""

import numpy as np
import pytest

from bsdl.bo import KNOWN_NOISE_SD, to_unit
from bsdl.lab_data import load_experiments, repeat_groups, to_training_data

HEAD = "sample_id,V_F,frequency,duty_cycle,score"


def write(tmp_path, text):
    path = tmp_path / "log.csv"
    path.write_text(text)
    return path


def test_reads_basic_log_and_maps_to_unit_cube(tmp_path):
    df = load_experiments(write(tmp_path, f"{HEAD}\nS1,-0.85,33,0.2,90\nS2,-0.5,100,0.3,0\n"))
    data = to_training_data(df)
    assert data.X[0] == pytest.approx(to_unit(-0.85, 33, 0.2))
    assert list(data.scores) == [90, 0]


def test_comment_lines_and_quoted_notes_are_fine(tmp_path):
    text = f"# made up\n{HEAD},notes\nS1,-0.85,33,0.2,90,\"repeat, reference\"\n"
    assert len(load_experiments(write(tmp_path, text))) == 1


def test_failed_rows_are_kept_in_table_but_not_used(tmp_path):
    text = f"{HEAD},status\nS1,-0.85,33,0.2,90,ok\nS2,-0.6,120,0.3,,failed\n"
    data = to_training_data(load_experiments(write(tmp_path, text)))
    assert len(data.scores) == 1


@pytest.mark.parametrize(
    "row, message",
    [
        ("S1,-1.5,33,0.2,90", "V_F outside"),
        ("S1,-0.85,33,0.2,120", "score must be within"),
        ("S1,-0.85,33,0.2,", "missing/non-numeric"),
    ],
)
def test_bad_rows_give_clear_errors(tmp_path, row, message):
    with pytest.raises(ValueError, match=message):
        load_experiments(write(tmp_path, f"{HEAD}\n{row}\n"))


def test_missing_column_is_reported(tmp_path):
    with pytest.raises(ValueError, match="missing required"):
        load_experiments(write(tmp_path, "V_F,frequency,score\n-0.8,33,90\n"))


def test_scenario_1_noise_from_repeats(tmp_path):
    text = f"{HEAD}\nS1,-0.85,33,0.2,90\nS2,-0.85,33,0.2,94\nS3,-0.5,100,0.3,0\n"
    df = load_experiments(write(tmp_path, text))
    assert repeat_groups(df) == [[90.0, 94.0]]
    data = to_training_data(df)
    assert data.noise_sd == pytest.approx(np.std([90, 94], ddof=1))
    assert data.point_sd is None and "pooled" in data.noise_source


def test_user_noise_overrides_repeats(tmp_path):
    text = f"{HEAD}\nS1,-0.85,33,0.2,90\nS2,-0.85,33,0.2,94\n"
    data = to_training_data(load_experiments(write(tmp_path, text)), noise_sd=5.0)
    assert data.noise_sd == 5.0


def test_scenario_3_score_sd_column(tmp_path):
    text = f"{HEAD},score_sd\nS1,-0.85,33,0.2,90,2.0\nS2,-0.70,33,0.2,40,12.0\n"
    data = to_training_data(load_experiments(write(tmp_path, text)))
    assert list(data.point_sd) == [2.0, 12.0]


def test_no_noise_information_falls_back_with_warning(tmp_path):
    data = to_training_data(load_experiments(write(tmp_path, f"{HEAD}\nS1,-0.85,33,0.2,90\n")))
    assert data.noise_sd == KNOWN_NOISE_SD and "DEFAULT" in data.noise_source


def test_partial_score_sd_is_filled_with_median_and_warned(tmp_path):
    text = (f"{HEAD},score_sd\nS1,-0.85,33,0.2,90,2.0\nS2,-0.70,33,0.2,40,6.0\n"
            "S3,-0.60,33,0.2,5,\n")
    data = to_training_data(load_experiments(write(tmp_path, text)))
    assert list(data.point_sd) == [2.0, 6.0, 4.0]
    assert "WARNING: 1 of 3 rows" in data.noise_source
