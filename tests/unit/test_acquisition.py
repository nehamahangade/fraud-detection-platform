import pandas as pd

from fraud_detection.data.acquisition import check_raw_data


def test_empty_directory_is_setup_required(tmp_path):
    status = check_raw_data(tmp_path)
    assert status.state == "setup_required"
    assert not status.ready_for_training
    assert all(not f.present for f in status.files)


def test_complete_layout_is_ready(raw_dir):
    status = check_raw_data(raw_dir)
    assert status.state == "ready", status.to_dict()
    # test_identity uses hyphenated headers on disk and must still validate
    test_ident = next(f for f in status.files if f.key == "test_identity")
    assert test_ident.header_ok


def test_optional_files_do_not_block_training(raw_dir):
    (raw_dir / "test_transaction.csv").unlink()
    (raw_dir / "sample_submission.csv").unlink()
    assert check_raw_data(raw_dir).ready_for_training


def test_wrong_header_is_reported_not_ignored(raw_dir):
    pd.DataFrame({"TransactionID": [1], "foo": [2]}).to_csv(raw_dir / "train_transaction.csv", index=False)
    status = check_raw_data(raw_dir)
    f = next(f for f in status.files if f.key == "train_transaction")
    assert f.present and f.header_ok is False
    assert "isFraud" in f.missing_columns
    assert status.state == "setup_required"


def test_empty_file_is_reported_with_error(raw_dir):
    (raw_dir / "train_identity.csv").write_text("")
    f = next(f for f in check_raw_data(raw_dir).files if f.key == "train_identity")
    assert f.header_ok is False and "empty" in f.error
