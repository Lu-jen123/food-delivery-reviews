"""The complaint categories, in one place.

Every other module (LLM labeling, hand labeling, models, dashboard) imports
CATEGORIES from here, so the label set only has to change in one file.
The full labeling guide with examples is in docs/labeling_guide.md.

The task is multi-label: one review can belong to several categories
(e.g. "late AND cold") or to none (praise, or a complaint that fits nowhere).
"""

# name -> one-line definition (used in the LLM prompt and in the hand-labeling tool)
CATEGORIES: dict[str, str] = {
    "delivery": (
        "Problems with the delivery itself: late or very slow delivery, order never "
        "arrived, courier got lost / went to the wrong address / did not follow "
        "instructions, rude or dishonest courier, order marked delivered but not received."
    ),
    "order_accuracy": (
        "The order that arrived was wrong or incomplete: missing items, wrong items, "
        "someone else's order, special requests ignored."
    ),
    "food_quality": (
        "The food arrived in bad condition: cold, soggy, spilled, crushed, unsafe, "
        "or simply poor quality."
    ),
    "fees_pricing": (
        "Money charged: high service/delivery fees, menu prices marked up, surprise or "
        "double charges, promo codes or subscriptions (DashPass, Uber One, Grubhub+) "
        "not working as promised, poor value."
    ),
    "customer_service": (
        "Dealing with support: refund or credit denied or too small, unhelpful or "
        "scripted support / chatbot, hard to reach a human, account banned or "
        "deactivated, problem left unresolved."
    ),
    "app_issues": (
        "The app or website does not work: crashes, freezes, login or verification "
        "problems, payment fails, bad tracking/GPS, confusing UI, unwanted update, "
        "notifications or ads."
    ),
}

LABELS: list[str] = list(CATEGORIES)


def labels_to_vector(names: list[str]) -> list[int]:
    """["delivery", "app_issues"] -> [1, 0, 0, 0, 0, 1] (order of LABELS)."""
    unknown = set(names) - set(LABELS)
    if unknown:
        raise ValueError(f"unknown label(s): {sorted(unknown)}")
    return [int(name in names) for name in LABELS]


def vector_to_labels(vector) -> list[str]:
    """Inverse of labels_to_vector."""
    return [name for name, flag in zip(LABELS, vector) if flag]
