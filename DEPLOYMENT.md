# Deployment checklist — Streamlit Community Cloud

## Files that must be in the GitHub repository

- `app.py`
- `requirements.txt`
- `runtime.txt`
- `.streamlit/config.toml`
- `artifacts/churn_pipeline.joblib`
- `artifacts/feature_schema.json`

The repository does not need the raw CSV or generated reports to run the app. The `.gitignore` excludes those items and explicitly keeps the two required artifact files.

## Publish

1. Sign in to GitHub and create a repository named `customer-churn-prediction` (public is simplest for the free Streamlit Community Cloud workflow).
2. Upload the project files listed above, preserving their folder structure.
3. Sign in at https://share.streamlit.io/ using the same GitHub account and authorize access to the repository.
4. Select **Create app**. Choose the repository, the `main` branch, and `app.py` as the main file path.
5. Deploy. If the build fails, open **Manage app → Logs** and use the error message to troubleshoot.
6. Open the published app URL and test at least one hypothetical profile. Confirm the probability and classification are displayed.

## Important

- Do not upload passwords, personal access tokens, or private keys.
- The model and schema files must both be committed; otherwise the app will show a missing-model message.
- The deployed app is an educational demonstration, not a validated real-world customer decision system.
- Publishing requires the repository owner's GitHub and Streamlit Cloud authorization. This project workspace cannot sign in to those accounts on the owner's behalf.
