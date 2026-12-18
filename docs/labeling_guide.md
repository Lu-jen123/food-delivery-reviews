# Labeling guide: complaint categories

This guide is used for **both** the LLM labels and the hand-labeled gold set, so the
two can be compared fairly. The category names and one-line definitions live in
`src/food_delivery_reviews/labels.py`; this file adds rules and examples.

## The task

Read one Google Play review of DoorDash, Uber Eats or Grubhub and mark **every**
category the reviewer complains about. It is **multi-label**:

- a review can have several categories ("food came an hour late and cold" →
  `delivery` + `food_quality`);
- a review can have **none** (pure praise, a feature request, a complaint about
  something outside the six categories, or text that is too vague to tell).

Only mark what the reviewer actually complains about. Do not guess from the star
rating alone.

## Categories

| Label | Mark it when the reviewer complains about ... | Examples |
|---|---|---|
| `delivery` | late / slow delivery, order never arrived, courier lost or at wrong address, ignored drop-off instructions, rude or dishonest courier, "marked delivered but I never got it" | "Waited 2 hours", "driver kept the food", "left it at the wrong building" |
| `order_accuracy` | missing items, wrong items, someone else's order, special requests ignored | "Missing my drink again", "got a burger instead of a salad" |
| `food_quality` | cold, soggy, spilled, crushed, unsafe or poor-quality food | "Fries were cold and soggy", "the bag was soaked" |
| `fees_pricing` | high fees, marked-up menu prices, surprise / double charges, promos or subscriptions (DashPass, Uber One, Grubhub+) not working, bad value | "$15 in fees for a $10 meal", "charged twice", "Uber One doesn't give free delivery" |
| `customer_service` | refund or credit denied / too small, unhelpful or scripted support or chatbot, no way to reach a human, account banned / deactivated, problem never resolved | "Support only offered $2 credit", "can't talk to a real person", "account disabled for no reason" |
| `app_issues` | crashes, freezes, login / verification problems, payment failures, bad tracking / GPS, confusing UI, unwanted update, spammy notifications or ads | "App crashes at checkout", "can't log in after update" |

## Edge cases (decide the same way every time)

1. **Refunds.** The original problem gets its own label; *how support handled it*
   is `customer_service`. "Missing item and they refused a refund" →
   `order_accuracy` + `customer_service`. A refund that was simply given is not a
   complaint.
2. **Money lost because of a bug.** "App charged me but the order failed" →
   `app_issues` + `fees_pricing`.
3. **Driver-side and merchant-side reviews.** Couriers (Dashers, Uber drivers)
   and restaurants sometimes review the customer app. Label only by the same six
   definitions: low pay → none (it is not one of the six), "app freezes when I
   accept orders" → `app_issues`, "support deactivated my account" →
   `customer_service`.
4. **Restaurant availability, too few restaurants, delivery area** → none.
5. **Sarcasm / vague anger** ("worst app ever!!!") with nothing specific → none.
6. **Positive review that mentions a past problem** that was fixed → none, unless
   they still complain about it.
7. **Non-English or gibberish text** → none.

## Workflow

- LLM labels: `uv run label-llm` (prompt built from `labels.py` + rules 1–7 above).
- Gold labels: `uv run label-gold` (terminal tool, one review at a time). Label the
  gold set **without** looking at the LLM labels so the comparison is honest.
