# Box refinement experiment plan

Use the saved 40-image HOG/SVM detector and the previous 80-image ranker-training
predictions. Fit box regression from overlapping detector proposals (IoU >= 0.25)
and synthetic detector-like jitters around annotated training boxes. Predict
four center/size offsets using median, two regularized linear regressors on
local appearance descriptors, and a shallow ensemble of regression trees.
Compare five grouped out-of-fold splits on the 80 training images, and choose
the refiner by mean per-image best proposal IoU. All refined training proposals
used to fit candidate rankers come from their respective held-out fold.

For each original proposal, recognize the original crop and two predicted box
sizes/locations using 60% and 100% of the learned correction. Compare the locked
v2 ranker on each variant and on their individual maximum scores; train new
logistic and shallow boosted rankers on unions of original/refined proposals.
Select the final configuration only on the existing 30-image validation set by
combined localization/text exact matches, then localization, then similarity.
Keep the v2 option in the comparison. Record all outcomes and candidate-oracle
diagnostics. Neither prior test nor the 15 label-disjoint reserve images are
used in this experiment.
