"""Expose and verify standalone Transit films. A plan selects only the encounter and the lens."""

from screen import environment


def optics(row):
    return {
        **environment({**row, "brush": "Cadence"}),
        "GRAVITY_MOVEMENT": "Transit",
        "GRAVITY_HALO": "2",
        "GRAVITY_ANGLE": str(row["angle"]),
        "GRAVITY_HOLD": str(row.get("hold", 0)),
        "GRAVITY_PASS_RATE": str(row.get("rate", 100)),
        "GRAVITY_END_TRIM": str(row.get("trim", 0)),
        **(
            {"GRAVITY_SYZYGY": row["negative"], "GRAVITY_TRACKING": str(row.get("tracking", 0))}
            if "negative" in row
            else {}
        ),
    }
