from random import Random
import math


def seed(conn):
    conn.execute(
        "INSERT INTO exhibit_doors(code,label,travel_family,resting_band_deg) "
        "VALUES ('G-DELTA','旧木旋门半幅道具','short',0.6) ON CONFLICT DO NOTHING"
    )
    base = {
        "normal": [28, 18, 9, 2.8, 0.6, 0.23, 0.08],
        "drag": [28, 25, 22, 18, 14, 8, 4],
        "bounce": [28, 13, 2, -6, 3.2, -1.5, 0.8],
    }
    rnd = Random(39)
    for label, curve in base.items():
        for sample in range(14):
            elapsed = [0, 330+sample*3, 680+sample*7, 1030+sample*10, 1450+sample*5, 1860+sample*7, 2250+sample*8]
            positions = [round(value+rnd.uniform(-0.15, 0.15), 4) for value in curve]
            conn.execute(
                "INSERT INTO return_exemplars(code,travel_family,observed_class,elapsed_ms,angle_deg) "
                "VALUES (%s,'short',%s,%s,%s) ON CONFLICT DO NOTHING",
                (f"REF-{label.upper()}-{sample:02d}", label, elapsed, positions),
            )

    # Light-axle refit archive clips: the same three morphologies re-read with
    # visible protractor hand tremor (sub-degree jitter plus a slow shake).  They
    # teach the family model that tremor wiggles are not 返跳/拖滞.
    tremor_rnd = Random(20261208)
    for label, curve in base.items():
        for sample in range(12):
            elapsed = [0, 320+sample*4, 660+sample*8, 1010+sample*11,
                       1440+sample*6, 1850+sample*8, 2240+sample*9]
            sigma = 0.35 + 0.04 * sample
            positions = []
            for index, value in enumerate(curve):
                jitter = tremor_rnd.uniform(-sigma, sigma)
                shake = 0.35 * math.sin(2 * math.pi * 5.0 * elapsed[index] / 1000.0
                                        + tremor_rnd.uniform(0, 6.28))
                positions.append(round(value + jitter + shake, 4))
            conn.execute(
                "INSERT INTO return_exemplars(code,travel_family,observed_class,elapsed_ms,angle_deg) "
                "VALUES (%s,'short',%s,%s,%s) ON CONFLICT DO NOTHING",
                (f"REF-{label.upper()}-T{sample:02d}", label, elapsed, positions),
            )
