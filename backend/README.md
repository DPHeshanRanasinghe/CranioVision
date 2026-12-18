# CranioVision backend

The default FastAPI entry point serves the corrected five-label prototype. Configure the frozen checkpoints using the [local setup](../README.md#run-locally), then start the backend from the repository root.

```powershell
.venv/Scripts/python -m uvicorn main:app --app-dir backend --host 127.0.0.1 --port 8000
```

[OpenAPI](http://127.0.0.1:8000/docs) lists the model inventory, demo cases, uploads, job status, native viewers, foreground agreement and downloads. Demos use the checked Fold 0 inner-validation manifest. A case can queue several checkpoints with one upload. Jobs run serially and write native-grid masks. Reference masks, when supplied, are read only for scoring after prediction. Job handles are scoped to the running process. Uploaded files and outputs are stored locally under the ignored job directory.

The earlier atlas, ensemble, PDF and explanation routes remain in the source history and legacy modules. The current entry point uses [the corrected router](api/prototype.py).
