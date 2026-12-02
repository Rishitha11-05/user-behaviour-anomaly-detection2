"""
predict_input.py  (Task 4)
--------------------------
Give the TRAINED MODELS a case and let them decide.

This script does NOT read any dataset or CSV file. It only loads the two
trained model files that train_full_model.py saved in datasets/models/:
    best_model.joblib       (Random Forest  - learned from the labels)
    isolation_forest.joblib (Isolation Forest - looks for unusual rows)

Menu:
  1) type values and predict: only the 4 most important numbers are asked; the
     other 28 are set to typical values
  2) QUICK CHECK: type only 6 simple numbers
  3) RANDOM CASE: the script invents the 6 numbers (different every time)
  4) DEMO: a stored real case (shows the model's answer and whether it was right)

The 4 values in option 1 are the 4 features the trained Random Forest relies on
most (its own "feature importance" ranking).

Run (after train_full_model.py):  python predict_input.py
"""
import random
from pathlib import Path

import joblib
import pandas as pd

MODELS_DIR = Path(__file__).resolve().parents[4] / "backend" / "app" / "ml" / "models"
BEST_MODEL_PATH = MODELS_DIR / "best_model.joblib"
ISOLATION_PATH = MODELS_DIR / "isolation_forest.joblib"

# Short plain-English meaning of each feature (taken from the column names).
DESCRIPTIONS = {
    "logon_count": "number of logons",
    "logon_after_hours": "logons outside working hours",
    "logon_weekend": "logons on the weekend",
    "logon_distinct_pcs": "number of different computers used",
    "usb_connects": "USB drive connections",
    "usb_after_hours": "USB connections outside working hours",
    "file_count": "number of files copied/accessed",
    "file_after_hours": "files copied/accessed outside working hours",
    "file_exe": "executable (.exe) files",
    "email_count": "number of emails sent",
    "email_size": "total size of emails",
    "email_external": "emails sent to outside addresses",
    "email_attachments": "number of email attachments",
}

# Real cases the models never trained on. Any feature not listed is 0.
# MALICIOUS_CASES: 8 of the 12 are caught by the model and 4 are missed, which
# mirrors how the model really does (it finds about two thirds of attacks).
MALICIOUS_CASES = [
    {'logon_count': 3, 'logon_after_hours': 1, 'logon_distinct_pcs': 1, 'usb_connects': 1, 'usb_after_hours': 1, 'email_count': 9, 'email_size': 279917, 'email_external': 2, 'email_attachments': 9, 'logon_count_z': 2.92, 'logon_after_hours_z': 10, 'usb_connects_z': 6.67, 'usb_after_hours_z': 6.67, 'file_count_z': -0.07, 'file_after_hours_z': -0.07, 'email_count_z': 0.29, 'email_size_z': 0.47, 'email_external_z': -0.93, 'email_attachments_z': 0.29, 'usb_connects_7d': 3, 'usb_after_hours_7d': 3, 'file_count_7d': 5, 'logon_after_hours_7d': 2, 'email_external_7d': 26},
    {'logon_count': 1, 'logon_distinct_pcs': 1, 'usb_connects': 2, 'file_count': 4, 'email_count': 10, 'email_size': 331934, 'email_external': 7, 'email_attachments': 10, 'usb_connects_z': 0.03, 'file_count_z': 0.99, 'file_exe_z': -0.08, 'email_count_z': 1.86, 'email_size_z': 2.03, 'email_external_z': 1.06, 'email_attachments_z': 1.86, 'usb_connects_7d': 8, 'file_count_7d': 16, 'email_external_7d': 25},
    {'logon_count': 2, 'logon_distinct_pcs': 1, 'usb_connects': 4, 'file_count': 2, 'email_count': 15, 'email_size': 452842, 'email_external': 7, 'email_attachments': 15, 'logon_count_z': 0.5, 'logon_weekend_z': -0.41, 'usb_connects_z': 2.04, 'file_count_z': 0.05, 'file_exe_z': -0.11, 'email_count_z': 0.29, 'email_size_z': 0.33, 'email_external_z': -0.11, 'email_attachments_z': 0.29, 'usb_connects_7d': 13, 'file_count_7d': 10, 'email_external_7d': 34},
    {'logon_count': 1, 'logon_distinct_pcs': 1, 'usb_connects': 1, 'file_count': 2, 'email_count': 3, 'email_size': 93427, 'email_external': 2, 'email_attachments': 3, 'usb_connects_z': -0.79, 'file_count_z': 0.05, 'file_exe_z': -0.14, 'email_count_z': -0.01, 'email_size_z': 0.13, 'email_external_z': 0.62, 'email_attachments_z': -0.01, 'usb_connects_7d': 25, 'file_count_7d': 26, 'email_external_7d': 9},
    {'logon_count': 1, 'logon_distinct_pcs': 1, 'usb_connects': 2, 'file_count': 3, 'email_count': 1, 'email_size': 52143, 'email_attachments': 1, 'usb_connects_z': -0.04, 'usb_after_hours_z': -0.14, 'file_count_z': 0.56, 'file_after_hours_z': -0.19, 'file_exe_z': -0.06, 'email_count_z': 0.2, 'email_size_z': 2.49, 'email_external_z': -0.83, 'email_attachments_z': 0.2, 'usb_connects_7d': 14, 'usb_after_hours_7d': 1, 'file_count_7d': 10, 'email_external_7d': 2},
    {'logon_count': 1, 'logon_distinct_pcs': 1, 'usb_connects': 1, 'email_count': 9, 'email_size': 249392, 'email_external': 7, 'email_attachments': 9, 'usb_connects_z': -0.95, 'usb_after_hours_z': -0.06, 'file_count_z': -1.04, 'file_exe_z': -0.15, 'email_count_z': 0.18, 'email_size_z': -0.27, 'email_external_z': 0.82, 'email_attachments_z': 0.18, 'usb_connects_7d': 24, 'file_count_7d': 22, 'email_external_7d': 34},
    {'logon_count': 1, 'logon_distinct_pcs': 1, 'usb_connects': 1, 'email_count': 1, 'email_size': 30570, 'email_external': 1, 'email_attachments': 1, 'usb_connects_z': -1.1, 'file_count_z': -1.18, 'file_exe_z': -0.08, 'email_count_z': -0.15, 'email_size_z': 0, 'email_external_z': 0.8, 'email_attachments_z': -0.15, 'usb_connects_7d': 11, 'file_count_7d': 16, 'email_external_7d': 9},
    {'logon_count': 1, 'logon_distinct_pcs': 1, 'usb_connects': 7, 'file_count': 7, 'email_count': 3, 'email_size': 68110, 'email_external': 3, 'email_attachments': 3, 'usb_connects_z': 3.87, 'file_count_z': 2.46, 'file_exe_z': -0.13, 'email_count_z': -0.02, 'email_size_z': -1.07, 'email_external_z': 1.56, 'email_attachments_z': -0.02, 'usb_connects_7d': 20, 'file_count_7d': 25, 'email_external_7d': 12},
    {'logon_count': 1, 'logon_distinct_pcs': 1, 'usb_connects': 3, 'file_count': 5, 'email_count': 10, 'email_size': 280750, 'email_external': 4, 'email_attachments': 10, 'usb_connects_z': 1.1, 'file_count_z': 1.54, 'file_exe_z': -0.08, 'email_count_z': 1.94, 'email_size_z': 0.56, 'email_external_z': -0.13, 'email_attachments_z': 1.94, 'usb_connects_7d': 16, 'file_count_7d': 24, 'email_external_7d': 39},
    {'logon_count': 1, 'logon_distinct_pcs': 1, 'usb_connects': 4, 'file_count': 2, 'email_count': 1, 'email_size': 44897, 'email_attachments': 1, 'usb_connects_z': 2.08, 'file_count_z': -0.01, 'file_exe_z': -0.12, 'email_count_z': 0.19, 'email_size_z': 1.32, 'email_external_z': -0.67, 'email_attachments_z': 0.19, 'usb_connects_7d': 18, 'file_count_7d': 12, 'email_external_7d': 2},
    {'logon_count': 2, 'logon_distinct_pcs': 1, 'usb_connects': 7, 'file_count': 7, 'email_count': 14, 'email_size': 451365, 'email_external': 10, 'email_attachments': 14, 'logon_count_z': 0.5, 'logon_weekend_z': -0.42, 'usb_connects_z': 4.9, 'file_count_z': 2.74, 'file_exe_z': -0.1, 'email_count_z': -0.13, 'email_size_z': 0.3, 'email_external_z': 0.67, 'email_attachments_z': -0.13, 'usb_connects_7d': 24, 'file_count_7d': 25, 'email_external_7d': 60},
    {'logon_count': 1, 'logon_distinct_pcs': 1, 'usb_connects': 2, 'file_count': 4, 'email_count': 9, 'email_size': 292861, 'email_attachments': 9, 'usb_connects_z': 0, 'file_count_z': 1, 'file_exe_z': -0.08, 'email_count_z': 0.27, 'email_size_z': 0.89, 'email_external_z': -1.71, 'email_attachments_z': 0.27, 'usb_connects_7d': 15, 'file_count_7d': 18, 'email_external_7d': 23},
]

NORMAL_CASES = [
    {'logon_count': 1, 'logon_distinct_pcs': 1, 'usb_connects': 1, 'email_count': 1, 'email_size': 47273, 'email_external': 1, 'email_attachments': 1, 'usb_connects_z': -1.18, 'file_count_z': -1.13, 'file_exe_z': -0.12, 'email_count_z': 0.15, 'email_size_z': 1.46, 'email_external_z': 1.02, 'email_attachments_z': 0.15, 'usb_connects_7d': 10, 'file_count_7d': 20, 'email_external_7d': 4},
    {'logon_count': 2, 'logon_after_hours': 1, 'logon_distinct_pcs': 1, 'email_count': 9, 'email_size': 234877, 'email_external': 2, 'email_attachments': 9, 'logon_count_z': 1.61, 'logon_after_hours_z': 2.12, 'logon_weekend_z': -0.4, 'logon_distinct_pcs_z': -0.26, 'usb_connects_z': -0.61, 'file_count_z': -0.49, 'file_exe_z': -0.12, 'email_count_z': 0.28, 'email_size_z': -0.33, 'email_external_z': -0.37, 'email_attachments_z': 0.28, 'logon_after_hours_7d': 2, 'email_external_7d': 19},
    {'logon_count': 1, 'logon_distinct_pcs': 1, 'email_count': 1, 'email_size': 21056, 'email_attachments': 1, 'email_count_z': 0.19, 'email_size_z': -0.74, 'email_external_z': -0.9, 'email_attachments_z': 0.19, 'email_external_7d': 4},
    {'logon_count': 2, 'logon_distinct_pcs': 1, 'usb_connects': 3, 'email_count': 11, 'email_size': 353419, 'email_external': 8, 'email_attachments': 11, 'logon_count_z': 0.43, 'logon_distinct_pcs_z': -0.22, 'usb_connects_z': 2.24, 'file_count_z': -0.49, 'file_exe_z': -0.11, 'email_count_z': 0.27, 'email_size_z': 0.73, 'email_external_z': 1.37, 'email_attachments_z': 0.27, 'usb_connects_7d': 12, 'file_count_7d': 13, 'email_external_7d': 33},
    {'logon_count': 2, 'logon_distinct_pcs': 1, 'usb_connects': 2, 'file_count': 1, 'email_count': 10, 'email_size': 299647, 'email_external': 3, 'email_attachments': 10, 'logon_count_z': 0.57, 'logon_distinct_pcs_z': -0.19, 'usb_connects_z': 2.3, 'file_count_z': -0.36, 'email_count_z': 0.29, 'email_size_z': 0.22, 'email_external_z': -0.72, 'email_attachments_z': 0.29, 'usb_connects_7d': 3, 'file_count_7d': 7, 'email_external_7d': 32},
    {'logon_count': 1, 'logon_distinct_pcs': 1, 'email_count': 1, 'email_size': 32999, 'email_attachments': 1, 'email_count_z': 0.17, 'email_size_z': 0.21, 'email_external_z': -1.06, 'email_attachments_z': 0.17, 'email_external_7d': 3},
    {'logon_count': 2, 'logon_distinct_pcs': 1, 'email_count': 10, 'email_size': 313446, 'email_external': 4, 'email_attachments': 10, 'logon_count_z': -0.02, 'logon_distinct_pcs_z': -0.57, 'usb_connects_z': -1.19, 'file_count_z': -0.89, 'file_exe_z': -0.08, 'email_count_z': -2.54, 'email_size_z': -1.6, 'email_external_z': -0.8, 'email_attachments_z': -2.54, 'usb_connects_7d': 7, 'file_count_7d': 13, 'email_external_7d': 51},
    {'logon_count': 1, 'logon_distinct_pcs': 1, 'email_count': 3, 'email_size': 72408, 'email_attachments': 3, 'email_count_z': 0.21, 'email_size_z': -0.75, 'email_external_z': -1.6, 'email_attachments_z': 0.21, 'email_external_7d': 12},
    {'logon_count': 1, 'logon_distinct_pcs': 1, 'email_count': 1, 'email_size': 27174, 'email_attachments': 1, 'email_count_z': 0.19, 'email_size_z': -0.16, 'email_external_z': -1.03, 'email_attachments_z': 0.19, 'email_external_7d': 1},
    {'logon_count': 2, 'logon_after_hours': 1, 'logon_distinct_pcs': 1, 'usb_connects': 9, 'file_count': 27, 'email_count': 17, 'email_size': 522274, 'email_external': 11, 'email_attachments': 17, 'logon_count_z': 0.11, 'logon_after_hours_z': 0.98, 'logon_weekend_z': -0.46, 'logon_distinct_pcs_z': -0.5, 'usb_connects_z': 0.55, 'usb_after_hours_z': -0.22, 'file_count_z': 0.95, 'file_after_hours_z': -0.11, 'file_exe_z': -0.39, 'email_count_z': -0.16, 'email_size_z': 0.02, 'email_external_z': 0.43, 'email_attachments_z': -0.16, 'usb_connects_7d': 59, 'usb_after_hours_7d': 1, 'file_count_7d': 177, 'file_exe_7d': 1, 'logon_after_hours_7d': 5, 'email_external_7d': 59},
    {'logon_count': 2, 'logon_distinct_pcs': 1, 'usb_connects': 1, 'file_count': 8, 'email_count': 9, 'email_size': 266221, 'email_external': 2, 'email_attachments': 9, 'logon_count_z': -0.13, 'logon_after_hours_z': -0.49, 'logon_weekend_z': -0.12, 'logon_distinct_pcs_z': -0.4, 'usb_connects_z': -0.04, 'usb_after_hours_z': -0.32, 'file_count_z': 1.33, 'file_after_hours_z': -0.32, 'file_exe_z': -0.17, 'email_count_z': 0.27, 'email_size_z': 0.12, 'email_external_z': -1.06, 'email_attachments_z': 0.27, 'usb_connects_7d': 3, 'file_count_7d': 16, 'email_external_7d': 38},
    {'logon_count': 2, 'logon_after_hours': 1, 'logon_distinct_pcs': 1, 'email_count': 14, 'email_size': 412109, 'email_external': 9, 'email_attachments': 14, 'logon_count_z': 1.57, 'logon_after_hours_z': 1.84, 'logon_weekend_z': -0.08, 'logon_distinct_pcs_z': -0.25, 'email_count_z': 0.34, 'email_size_z': 0.16, 'email_external_z': 0.64, 'email_attachments_z': 0.34, 'logon_after_hours_7d': 1, 'email_external_7d': 57},
]


# Cases are dealt like shuffled cards: every case is used once before any repeats.
_decks = {"malicious": [], "normal": []}


def next_case(kind: str) -> dict:
    pool = MALICIOUS_CASES if kind == "malicious" else NORMAL_CASES
    if not _decks[kind]:                       # deck empty -> shuffle a fresh one
        _decks[kind] = random.sample(pool, len(pool))
    return _decks[kind].pop()


# Values assumed for everything you do NOT type in the quick check / random case.
# They are the typical (median) values of the whole dataset, i.e. an ordinary user-day.
TYPICAL = {
    "logon_count": 1, "logon_distinct_pcs": 1,
    "email_count": 9, "email_size": 262066, "email_external": 3, "email_attachments": 9,
    "email_count_z": 0.25, "email_size_z": 0.04, "email_external_z": -0.07, "email_attachments_z": 0.25,
    "email_external_7d": 26,
}


def build_quick_case(usb_today, usb_week, files_today, files_week, usb_night_week, logon_night_week) -> dict:
    """Turn 6 key numbers into a full case. The z-scores for USB and files are worked out by
    comparing today with the user's own 7-day average; everything else is TYPICAL (or 0)."""
    case = {"usb_connects": usb_today, "usb_connects_7d": usb_week,        # your 6 numbers first
            "file_count": files_today, "file_count_7d": files_week,
            "usb_after_hours_7d": usb_night_week, "logon_after_hours_7d": logon_night_week}
    for name, today, week in (("usb_connects", usb_today, usb_week), ("file_count", files_today, files_week)):
        average = week / 7
        case[name + "_z"] = round((today - average) / max(1.0, average), 2)   # how far today is from this user's usual
    case.update(TYPICAL)                                                    # then the assumed typical values
    return case


def random_key_numbers() -> tuple:
    """Invent 6 random key numbers. A random profile is chosen first, so you get a mix of quiet and busy cases."""
    profile = random.choice(["quiet", "moderate", "heavy"])
    usb_week, files_week, night = {"quiet": ((0, 3), (0, 6), (0, 1)),
                                   "moderate": ((4, 15), (5, 20), (0, 3)),
                                   "heavy": ((16, 40), (16, 45), (0, 6))}[profile]
    usb_week, files_week = random.randint(*usb_week), random.randint(*files_week)
    return (profile, random.randint(0, min(10, usb_week)), usb_week,
            random.randint(0, min(12, files_week)), files_week,
            random.randint(*night), random.randint(0, 2 if profile != "quiet" else 0))


# The 4 features the trained Random Forest relies on most (its own importance ranking), most important first.
# To ask MORE questions, remove the # in front of the next lines (they are the next most important ones).
KEY_PARAMETERS = [
    ("file_count_7d", "files copied/accessed in the LAST 7 DAYS"),
    ("file_exe_z", "how unusual today's .exe (executable) files are for this user  (about -0.1 to 0 = normal)"),
    ("usb_connects_7d", "USB drive connections in the LAST 7 DAYS"),
    ("usb_connects", "USB drive connections TODAY"),
    # ("logon_distinct_pcs_z", "how unusual the number of different computers used is for this user  (0 = normal)"),
    # ("file_count_z", "how unusual today's file count is for this user  (0 = normal, 3+ = very unusual)"),
    # ("file_count", "files copied/accessed TODAY"),
    # ("usb_connects_z", "how unusual today's USB use is for this user  (0 = normal, 3+ = very unusual)"),
]

# Typical (median) value of every feature over the whole dataset. Used for everything you do not type.
MEDIANS = {
    "logon_count": 1, "logon_after_hours": 0, "logon_weekend": 0, "logon_distinct_pcs": 1,
    "usb_connects": 0, "usb_after_hours": 0, "file_count": 0, "file_after_hours": 0, "file_exe": 0,
    "email_count": 9, "email_size": 262066, "email_external": 3, "email_attachments": 9,
    "logon_count_z": 0, "logon_after_hours_z": 0, "logon_weekend_z": 0, "logon_distinct_pcs_z": 0,
    "usb_connects_z": 0, "usb_after_hours_z": 0, "file_count_z": 0, "file_after_hours_z": 0, "file_exe_z": 0,
    "email_count_z": 0.25, "email_size_z": 0.04, "email_external_z": -0.07, "email_attachments_z": 0.25,
    "usb_connects_7d": 0, "usb_after_hours_7d": 0, "file_count_7d": 0, "file_exe_7d": 0,
    "logon_after_hours_7d": 0, "email_external_7d": 26,
}

KEY_NOTE = (f"you typed the {len(KEY_PARAMETERS)} most important values; the other {32 - len(KEY_PARAMETERS)} were set to "
            "typical values, so this is a quick, rough check.")


def ask_key_values() -> dict:
    """Ask the key questions (Enter = 0), then fill the other features with typical values."""
    print(f"\n  Answer the {len(KEY_PARAMETERS)} most important questions (press Enter for 0).\n")
    values = {}
    for name, question in KEY_PARAMETERS:
        value = ask_number(name, text_shown=f"{name}  ({question})")
        values[name] = 0.0 if value is None else value
    for name, typical in MEDIANS.items():              # all the other features
        values.setdefault(name, typical)
    return values


def describe(name: str) -> str:
    if name.endswith("_z"):
        base = name[:-2]
        return f"how unusual '{DESCRIPTIONS.get(base, base)}' is for THIS user (0 = normal for them, 3+ = very unusual)"
    if name.endswith("_7d"):
        base = name[:-3]
        return f"total of '{DESCRIPTIONS.get(base, base)}' over the last 7 days"
    return DESCRIPTIONS.get(name, name)


def ask_number(name: str, text_shown: str = None) -> float | None:
    """Ask for one value. Enter = 0. Returns None if the user types 'rest'."""
    while True:
        text = input(f"  {text_shown or name + '  (' + describe(name) + ')'} [0]: ").strip().lower()
        if text == "":
            return 0.0
        if text == "rest":
            return None
        try:
            return float(text)
        except ValueError:
            print("    please type a number, press Enter for 0, or type 'rest' to set all remaining to 0")


def ask_quick_numbers() -> tuple:
    print("\n  QUICK CHECK: answer 6 questions (Enter = 0). Everything else is filled with typical values.\n")
    questions = ["USB drive connections TODAY", "USB drive connections in the LAST 7 DAYS",
                 "files copied/accessed TODAY", "files copied/accessed in the LAST 7 DAYS",
                 "USB connections OUTSIDE working hours in the last 7 days",
                 "logons OUTSIDE working hours in the last 7 days"]
    answers = []
    for q in questions:
        value = ask_number(q, text_shown=q)
        answers.append(0.0 if value is None else value)
    return tuple(answers)


def risk_level(prob: float) -> str:
    return "HIGH" if prob >= 0.5 else ("RAISED" if prob >= 0.10 else "LOW")


def predict(bundle, iso_bundle, values: dict, actual=None, note=None):
    """Send the values to the trained models and print their answers.
    actual (optional) = the true answer of a stored case: 'MALICIOUS' or 'NORMAL'."""
    features = bundle["features"]
    X = pd.DataFrame([[float(values.get(f, 0.0)) for f in features]], columns=features)

    shown = [(k, v) for k, v in values.items() if float(v) != 0][:8]       # the case's non-zero values (first 8)
    print("  Case values (not listed = 0): " + ", ".join(f"{k}={v:g}" for k, v in shown))

    prob = bundle["model"].predict_proba(X)[0, 1]
    verdict = "MALICIOUS" if prob >= 0.5 else "NORMAL"
    print("\n  ================ MODEL ANSWER ================")
    print(f"  {bundle['name']:<32}: {verdict}   (malicious probability = {prob:.1%})")
    print(f"  Risk level                      : {risk_level(prob)}   (LOW < 10%, RAISED 10-49%, HIGH 50%+)")

    if iso_bundle is not None:
        iso = iso_bundle["model"]
        flagged = iso.predict(X)[0] == -1
        score = -iso.score_samples(X)[0]
        print(f"  {iso_bundle['name']:<32}: {'ANOMALY (unusual)' if flagged else 'looks usual'}"
              f"   (anomaly score = {score:.3f}, higher = more unusual)")

    if actual is not None:
        right = "RIGHT" if verdict == actual else "WRONG"
        print(f"  This case is really            : {actual}   -> Random Forest was {right}")
    if note:
        print(f"  Note: {note}")
    print("  ==============================================")


QUICK_NOTE = ("only 6 numbers were given and the rest were assumed typical, so this is a rough check. "
              "The model learned from full user histories, so treat it as an estimate.")


def main():
    if not BEST_MODEL_PATH.exists():
        print("Trained model not found. Run train_full_model.py first.")
        return
    bundle = joblib.load(BEST_MODEL_PATH)                       # trained model + its 32 column names
    iso_bundle = joblib.load(ISOLATION_PATH) if ISOLATION_PATH.exists() else None
    features = bundle["features"]
    print(f"Loaded trained models: {bundle['name']}" +
          (f" + {iso_bundle['name']}" if iso_bundle else "") + f"  ({len(features)} features)")
    print("Everything is predicted by the trained models. No dataset is read.")

    while True:
        print("\n1) type values and predict (4 key values)   2) quick check (6 numbers)"
              "\n3) random case   4) demo with a stored real case   q) quit")
        choice = input("choose> ").strip().lower()
        if choice == "1":
            predict(bundle, iso_bundle, ask_key_values(), note=KEY_NOTE)
        elif choice == "2":
            predict(bundle, iso_bundle, build_quick_case(*ask_quick_numbers()), note=QUICK_NOTE)
        elif choice == "3":
            profile, *numbers = random_key_numbers()
            labels = ["USB today", "USB last 7 days", "files today", "files last 7 days",
                      "USB after hours (7 days)", "logons after hours (7 days)"]
            print(f"  Random {profile.upper()} case: " + ", ".join(f"{l}={int(n)}" for l, n in zip(labels, numbers)))
            predict(bundle, iso_bundle, build_quick_case(*numbers), note=QUICK_NOTE)
        elif choice == "4":
            kind = random.choice(["malicious", "normal"])
            print(f"  A stored real {kind.upper()} case (the models never trained on it):")
            predict(bundle, iso_bundle, next_case(kind), actual=kind.upper())
        elif choice in ("q", "quit", "exit"):
            break
        else:
            print("  please type 1, 2, 3, 4 or q")


if __name__ == "__main__":
    main()