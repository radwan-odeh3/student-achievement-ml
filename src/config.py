"""Shared configuration. EVERYONE imports from here - do not redefine these in notebooks."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TRAIN_PATH = ROOT / "data" / "achievement_train_data.csv"
TEST_PATH = ROOT / "data" / "achievement_test_data.csv"   # FINAL EVALUATION ONLY
FIG_DIR = ROOT / "figures"
OUT_DIR = ROOT / "outputs"

RANDOM_STATE = 42          # use this seed everywhere
TARGET = "Achievement_Level"
TARGET_ORDER = ["Low", "Medium", "High"]

# ---- column groups -------------------------------------------------------
NUMERIC = ["Hours_Studied", "Attendance", "Sleep_Hours", "Previous_Scores",
           "Tutoring_Sessions", "Physical_Activity"]

# ordinal columns -> ordered categories (low -> high)
ORDINAL = {
    "Parental_Involvement":     ["Low", "Medium", "High"],
    "Access_to_Resources":      ["Low", "Medium", "High"],
    "Motivation_Level":         ["Low", "Medium", "High"],
    "Family_Income":            ["Low", "Medium", "High"],
    "Teacher_Quality":          ["Low", "Medium", "High"],
    "Peer_Influence":           ["Negative", "Neutral", "Positive"],
    "Parental_Education_Level": ["High School", "College", "Postgraduate"],
    "Distance_from_Home":       ["Near", "Moderate", "Far"],
}

# binary columns -> (value mapped to 0, value mapped to 1)
BINARY = {
    "Extracurricular_Activities": ("No", "Yes"),
    "Internet_Access":            ("No", "Yes"),
    "School_Type":                ("Public", "Private"),
    "Learning_Disabilities":      ("No", "Yes"),
    "Gender":                     ("Male", "Female"),
}

NOMINAL = ["Commute_Mode"]     # -> one-hot

# valid ranges from the project brief (used to detect invalid entries)
VALID_RANGES = {
    "Hours_Studied": (0, 44),
    "Attendance": (0, 100),
    "Sleep_Hours": (4, 10),
    "Previous_Scores": (50, 100),
    "Tutoring_Sessions": (0, 8),
    "Physical_Activity": (0, 6),
}
