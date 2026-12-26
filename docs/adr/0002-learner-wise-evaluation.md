# ADR 0002: Learner-wise evaluation and causal KT sequences

Status: accepted

Splitting responses instead of learners would leak learner identity into
holdout evaluation. Likewise, including the current answer in a KT input would
inflate AUC. M2 assigns whole learners to splits and uses first-half/second-half
prediction. M3 encoding places only preceding interactions in each input.
