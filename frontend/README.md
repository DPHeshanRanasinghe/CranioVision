# CranioVision frontend

The Next.js dashboard provides drag-and-drop case upload, inner-validation demos, single-model inference or a case-wide comparison, and the original interactive 3D viewer. Review native MRI slices, compartment volumes and reference scores, and download the selected model's mask or research PDF. Follow [the repository setup](../README.md#run-locally) to configure the backend and install dependencies.

```powershell
npm --prefix frontend run dev
```

Open [the local interface](http://localhost:3000). Requests to `/api` are forwarded to `http://127.0.0.1:8000` by default. Set `BACKEND_URL` before starting the frontend if the FastAPI server uses another address. The 3D surfaces use WebGL. Native slices and NIfTI downloads are available separately.
