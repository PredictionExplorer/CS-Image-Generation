"""Camera tests use synthetic light readings, with no earlier film plans."""

import copy
import os
import unittest
from unittest.mock import patch

import photography as photo


def proposal(kind, index):
    def disc(y):
        return {"light": y, "contrast": 0.09, "rim": 0.79}

    step = kind * 109000 + index * 7300
    return {
        "camera": f"{kind} {step} 1 0 2 30 12 4 3.5 2 1 1 0 .02",
        "arc": step / 19000,
        "event": 0.9,
        "cover": 0.51,
        "flow": 0.82,
        "pairCover": [0.31, 0.54],
        "geometry": 92.0,
        "marginPx": 75,
        "heads": [[0, 0, 0.2, 1.1], [1.5, 0, 0.18, 0.9], [0.24, 0.18, 0.19, 1.0]],
        "light": {
            "discs": [disc(0.16), None if kind == 1 else disc(0.64), disc(0.76)],
            "white": 0.0001,
            "hot": 0.01,
            "quiet": 0.54,
            "field": 0.17,
            "balance": [0.16, 0.081],
            "extent": [0.43, 0.39],
            "occupancy": 0.71,
            "marginLight": 0.007,
            "wires": 0.048,
            "chroma": 0.181,
            "glints": 0.022,
            "bright": 0.045,
        },
    }


def study():
    return {
        name: {"tested": 200, "accepted": 60, "shortlist": [proposal(i, j) for j in range(4)]}
        for i, name in enumerate(photo.ROLES, 1)
    }


class SelectionTests(unittest.TestCase):
    def test_order_cannot_decide_a_tie(self):
        data = study()
        original = copy.deepcopy(data)
        first = photo.select(data)
        self.assertEqual(original, data)
        for group in data.values():
            group["shortlist"].reverse()
        self.assertEqual(first, photo.select(dict(reversed(data.items()))))

    def test_rejects_covered_partner(self):
        data = study()
        row = data["Eclipse"]["shortlist"][0]
        row["geometry"] = 100
        row["light"]["discs"][2] = None
        self.assertIsNone(photo.grade(row, row["light"]))
        result = photo.select(data)["selection"]["Eclipse"]
        self.assertEqual(result["unresolved"], 1)
        self.assertNotEqual(row["camera"], result["camera"])

    def test_rejects_unexposed_subject(self):
        data = study()
        for row in data["Orbit"]["shortlist"]:
            row["light"]["discs"][0] = None
        with self.assertRaises(ValueError):
            photo.select(data)

    def test_preserves_highlight_detail(self):
        view = proposal(5, 1)
        pixels = view["light"]
        ref = photo.grade(view, pixels)["score"]
        for change in (
            {"white": 0.022},
            {"marginLight": 0.05},
            {"balance": [0.86, 0.72]},
            {"quiet": 0.024},
        ):
            self.assertLess(photo.grade(view, {**pixels, **change})["score"], ref)

    def test_bounded_input(self):
        for bad in (
            "1 3 4 0 1 0 0 0 0 1 1 1 1 1",
            "1 3 1 0 0 0 0 0 0 1 1 1 1 1",
            "1 3 1 0 1 0 0 nan 0 1 1 1 1 1",
            "1 2",
        ):
            with self.assertRaises(ValueError):
                photo.camera({"camera": bad})
        with self.assertRaises(ValueError):
            photo.directory("../old")

    def test_independent_look(self):
        with patch.dict(
            os.environ,
            GRAVITY_TAKE="42",
            GRAVITY_HOLD="1",
            GRAVITY_MOVEMENT="Transit",
            GRAVITY_SHUTTER="motion",
            GRAVITY_PLATE="other",
            GRAVITY_ANGLE="2",
        ):
            env = photo.environment([proposal(2, 0)], "Atlas")
        self.assertEqual(
            {key for key in env if key.startswith("GRAVITY_")},
            {
                "GRAVITY_PHOTOS",
                "GRAVITY_BODIES",
                "GRAVITY_INK",
                "GRAVITY_SURFACE",
                "GRAVITY_FINISH",
                "GRAVITY_LOOK",
                "GRAVITY_16BIT",
            },
        )

    def test_one_cast_for_all_photographs(self):
        data = {"id": 0, "steps": 1_000_000, "roles": study()}
        photo.require_search(data, 0)
        shot = data["roles"]["Horizon"]["shortlist"][3]
        shot["camera"] = shot["camera"].replace("1 0 2 30", "1 1 2 30")
        with self.assertRaises(ValueError):
            photo.require_search(data, 0)


if __name__ == "__main__":
    unittest.main()
