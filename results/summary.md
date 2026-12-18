| run              | model                                       |   train_size |   val_macro_f1 |   val_micro_f1 |   gold_macro_f1 |   gold_micro_f1 |
|:-----------------|:--------------------------------------------|-------------:|---------------:|---------------:|----------------:|----------------:|
| zero_shot_claude | claude-opus-5-5 via Claude Code (zero-shot) |          nan |        nan     |        nan     |           0.846 |           0.869 |
| baseline_n200    | tfidf_logreg                                |          200 |          0.557 |          0.611 |           0.54  |           0.627 |
| baseline_n400    | tfidf_logreg                                |          400 |          0.622 |          0.671 |           0.651 |           0.704 |
| baseline_n800    | tfidf_logreg                                |          800 |          0.692 |          0.725 |           0.641 |           0.707 |
| baseline         | tfidf_logreg                                |         1600 |          0.737 |          0.763 |           0.699 |           0.752 |
