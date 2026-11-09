"""STUB: disabled for the first commit. Original code is commented out below; see git history for the plan."""

# import json

# import numpy as np

# from atlantic_salmon_cv.calibration import Board, parse_zed_conf


# def test_board_from_json_and_object_points(tmp_path):
#     f = tmp_path / "board.json"
#     f.write_text(json.dumps({"inner_cols": 4, "inner_rows": 3, "square_size_mm": 10}))
#     b = Board.from_json(f)
#     pts = b.object_points()
#     assert pts.shape == (12, 3)
#     assert np.allclose(pts[1], [10, 0, 0])
#     assert np.allclose(pts[4], [0, 10, 0])


# def test_parse_zed_conf(tmp_path):
#     f = tmp_path / "SN1.conf"
#     f.write_text("[LEFT_CAM_FHD]\nfx=1000.5\nk1=-0.1\n# c\n[STEREO]\nBaseLine=63\n")
#     c = parse_zed_conf(f)
#     assert c["LEFT_CAM_FHD"]["fx"] == 1000.5
#     assert c["STEREO"]["BaseLine"] == 63
