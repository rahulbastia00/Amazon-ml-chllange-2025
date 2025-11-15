Critical Issues Identified
🚨 Issue #1: Data Shape Mismatch (CRITICAL)

Problem: Test embeddings have 75,100 samples but test_df has only 75,000
Current Fix: Slicing first 75,000 predictions — this is dangerous
Impact: Could cause misaligned predictions and submission failure
Root Cause: Likely an error in the feature generation pipeline

🚨 Issue #2: Negative Price Predictions

Problem: Model predicts negative prices (min: -$16.82)
Current Fix: Post-hoc clipping to $0.01
Impact: Suboptimal modeling; negative predictions indicate poor fit for low-priced items
Root Cause: Linear regression in price space without constraints

🚨 Issue #3: Heteroscedasticity

Problem: Prediction error variance increases with price (fanning pattern in residuals plot)
Impact: Model is unreliable for high-value items
Root Cause: Using raw price as target; multiplicative errors in price data

⚠️ Issue #4: SMAPE Sensitivity

Problem: SMAPE explodes for items with very low actual prices
Example: Predicting $19.40 for $0.13 item → 18,546% error
Impact: Skewed error metrics; misleading performance assessment