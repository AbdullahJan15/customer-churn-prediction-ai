# Build status

## Completed
- Dataset received and validated: 7,043 rows × 21 columns.
- No duplicate customer IDs; 11 blank `TotalCharges` entries are handled by numeric median imputation.
- Four candidate models compared; Gradient Boosting selected using validation ROC-AUC.
- Held-out test metrics and diagnostic plots generated.
- Trained model pipeline and app input schema saved.
- Streamlit app improved with robust project-relative paths, cached model loading, input validation handling, and an adjustable classification threshold.
- Deployment configuration and step-by-step `DEPLOYMENT.md` added.
- `.gitignore` corrected so the trained model and schema are included in Git; raw data and generated reports are excluded.
- Python syntax, model loading, schema alignment, and one model-inference smoke test passed.

## Pending external actions
- Full browser/UI test: Streamlit is not installed in this execution environment, and package installation could not reach the package index. Run locally or use Streamlit Community Cloud after upload.
- GitHub push and public hosting: requires the project owner's GitHub authorization and Streamlit Community Cloud sign-in/authorization. No account credentials or repository destination were supplied.

See `reports/` for the measured model results and `DEPLOYMENT.md` for publishing instructions.
