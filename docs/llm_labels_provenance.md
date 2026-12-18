# How the LLM training labels were made

`data/labels/llm_labels.csv` (2001 reviews) was labeled by **Claude Opus 5.5 running
inside Claude Code**, not through `uv run label-llm`. No Anthropic API key could be
obtained for the project (Console sign-up / billing was blocked), so the labeling
was done in a Claude Code session instead.

Method (2026-12-18):

1. `data/labels/llm_sample.csv` was split into 8 chunks of ~250 reviews. Each chunk
   was a plain-text file with one `review_id<TAB>text` per line. Star ratings were
   **not** shown, same as in `label-llm`.
2. Each chunk was given to a separate Claude Code subagent (same model) with the
   instructions below. The instructions contain the exact system prompt that
   `label-llm` sends (`build_system_prompt()` in `src/food_delivery_reviews/llm_label.py`),
   so the labeling rules are identical.
3. Agents wrote JSON Lines in the same format as the `label-llm` cache
   (`data/labels/llm_labels.jsonl`); a check script verified that every review id
   appears once and only the six label names are used.
4. The CSV was built from that cache with `llm_label.to_table`, so it has exactly
   the columns `label-llm` would produce.

Sanity checks: the share of reviews with no label (15–24%) and the mean labels per
review (1.2–1.4) were similar across all 8 chunks, i.e. no agent labeled
noticeably differently. A random sample of 15 labels was read by hand and agreed
with the guide.

Differences from `label-llm`: agents saw ~250 reviews per context instead of 20, and
there was no structured-output constraint (the check script played that role).
How good these labels are is measured on the hand-labeled gold set.

If an API key becomes available, `uv run label-llm --output data/labels/llm_labels_api.csv`
reproduces the process through the API, and the two label sets can be compared.

## Instructions given to each subagent

    # Task: label app reviews with complaint categories
    
    You are labeling Google Play reviews for a student's research dataset. You must read
    every review yourself and decide its labels with your own judgment. Do NOT write a
    keyword/regex script or any automatic classifier to assign labels: the point is
    that a large LLM (you) produced these labels.
    
    ## Labeling instructions (identical to the project's LLM labeling prompt)
    
    You label Google Play reviews of food-delivery apps (DoorDash, Uber Eats, Grubhub) with the complaint categories the reviewer raises. This is multi-label: give every category that applies, or an empty list if none applies.
    
    Categories:
    - delivery: Problems with the delivery itself: late or very slow delivery, order never arrived, courier got lost / went to the wrong address / did not follow instructions, rude or dishonest courier, order marked delivered but not received.
    - order_accuracy: The order that arrived was wrong or incomplete: missing items, wrong items, someone else's order, special requests ignored.
    - food_quality: The food arrived in bad condition: cold, soggy, spilled, crushed, unsafe, or simply poor quality.
    - fees_pricing: Money charged: high service/delivery fees, menu prices marked up, surprise or double charges, promo codes or subscriptions (DashPass, Uber One, Grubhub+) not working as promised, poor value.
    - customer_service: Dealing with support: refund or credit denied or too small, unhelpful or scripted support / chatbot, hard to reach a human, account banned or deactivated, problem left unresolved.
    - app_issues: The app or website does not work: crashes, freezes, login or verification problems, payment fails, bad tracking/GPS, confusing UI, unwanted update, notifications or ads.
    
    Rules:
    1. Refunds: the original problem gets its own label; how support handled the refund is customer_service. A refund that was simply given is not a complaint.
    2. Money lost because of a bug (charged but order failed): app_issues + fees_pricing.
    3. Couriers or restaurants reviewing the app: use the same definitions. Low courier pay fits no category. App freezing while accepting orders is app_issues. Account deactivated by support is customer_service.
    4. Restaurant selection, delivery area, missing features: no category.
    5. Vague anger with nothing specific ("worst app ever"): no category.
    6. Praise that mentions a past problem that was fixed: no category.
    7. Non-English or meaningless text: no category.
    Only label what the reviewer actually complains about; do not infer from the star rating.
    
    You get a numbered list of reviews. Return one result per review, using the same id.
    
    Allowed label names (exactly these strings): delivery, order_accuracy, food_quality,
    fees_pricing, customer_service, app_issues.
    
    ## Input / output
    
    Input file: one review per line, `review_id<TAB>text`.
    Output file: JSON Lines, one line per input review, in the same order:
    {"review_id": "<id>", "labels": ["delivery", "fees_pricing"]}
    Use [] when no category applies. Every input review_id must appear exactly once.
    
    Work through the file in pieces of about 40-60 reviews: read a piece, decide the
    labels, append them to the output file (e.g. with a bash heredoc `cat >> out <<'EOF'`),
    then continue. When done, verify with:
    
    python3 -c "import json,sys; ids=[l.split('\t')[0] for l in open(sys.argv[1])]; out=[json.loads(l) for l in open(sys.argv[2])]; ok={'delivery','order_accuracy','food_quality','fees_pricing','customer_service','app_issues'}; assert [o['review_id'] for o in out]==ids, 'ids mismatch'; assert all(set(o['labels'])<=ok for o in out), 'bad label'; print('OK', len(out))" INPUT OUTPUT
    
    Fix any problem it reports. Final answer: just "OK <count>" plus any reviews you
    found genuinely ambiguous (id + one-line note, at most 5).
