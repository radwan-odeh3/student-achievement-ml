Ai Porject  -- Student Achievement ML 

Team rules : 
1.  The test file is untouchable until the final evaluation, which only the leader runs (Member 1). All choices (imputation, feature selection, tuning) use the training set and cross-validation.
2.  Always use a Pipeline (make_pipeline). Imputers, encoders and scalers must be fitted on training folds only, to avoid data leakage.
3.  Seed 42 and StratifiedKFold(5) everywhere, so results are reproducible and comparable.
4.  Import from src/, don't copy-paste constants or functions into notebooks.
5.  Git workflow: one branch per person (m2-preprocessing, m3-viz...), small commits, pull request to main, and the leader merges.
6.  Every plot gets a one-line insight written under it. The brief explicitly asks for "visualizations describing each insight". Save figures to figures/ with clear names (eda_attendance_vs_target.png).
7.  Everyone must understand everything. Most of the grade is individual discussion. Before merging your work, explain it to a teammate for 5 minutes.
8.  Daily update: 2 lines in the group chat (done, blocked on).
