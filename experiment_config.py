"""Self-contained 50-seed experiment presets; no recorded data are loaded."""

SEEDS = (
    271828, 314159, 424242, 820619, 913447,
    1047291, 1299709, 1548583, 1794241, 2097593,
    2230927, 2999623, 32452843, 49979687, 67867967,
    86028121, 104395301, 122949823, 141650939, 160481183,
    1090145580, 1066737259, 1772624021, 679865674, 272795144,
    1839327880, 1872839516, 452024435, 439369699, 1677995699,
    263431374, 533205346, 1179037490, 1635680879, 238472015,
    1525861157, 303854128, 1867009067, 1962528136, 1373836776,
    1377233320, 1241095566, 1505829939, 222463167, 1574094739,
    443120243, 220486751, 1882478164, 715477313, 1545329552,
)

PERFECT_K = tuple(range(190, 211))
M_VALUES = (10, 100, 200)
PERFECT_MODES = ("none", "qrcp-maxvol-shear")
ABLATION_MODES = ("none", "qrcp", "qrcp-maxvol", "qrcp-maxvol-shear")
HARD_POINTS = ((184, 200), (186, 100))
HARD_MODES = ("qrcp", "qrcp-maxvol", "qrcp-maxvol-shear")
DIAGNOSTIC_K = (190, 195, 200, 205, 210)
MIXED_POINTS = (
    ("PA", 0, 195, 5), ("PA", 0, 195, 10), ("PA", 0, 195, 15),
    ("PA", 0, 195, 20), ("PA", 0, 195, 25),
    ("MP", 5, 195, 0), ("MP", 10, 195, 0), ("MP", 15, 195, 0),
    ("MP", 20, 195, 0), ("MP", 25, 195, 0),
    ("MPA", 2, 195, 3), ("MPA", 5, 195, 5), ("MPA", 7, 195, 8),
    ("MPA", 10, 195, 10), ("MPA", 12, 195, 13),
)
MIXED_MODES = ("none", "qrcp-maxvol-shear")
MIXED_M = 100
ETA_MV = 1e-6
ETA_SH = 1e-4
MAXVOL_CAP = 0  # Zero means no cap, not disabling the stage.
SHEAR_CAP = 0
SHEAR_COEFFS = (-2, -1, 1, 2)
PERFECT_MAX_BETA = 40
HARD_MAX_BETA = 50
MIXED_MAX_BETA = 50
RANDOM_POINT = (195, 100)
RANDOM_OPERATIONS = 512

SUITES = ("perfect", "mixed", "hard", "random", "diagnostics")
EXPECTED_JOBS = {"perfect": 8400, "mixed": 1500, "hard": 300, "random": 50, "diagnostics": 250}
