# ERA API — running and design notes

## Run

```bash
# from the repo root, with the venv active
uvicorn era.api.app:app --reload --host 127.0.0.1 --port 8000
# or:
python -m era.api.run --reload
```

Interactive docs: <http://127.0.0.1:8000/docs> · OpenAPI JSON: `/openapi.json`

## Endpoints

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/health` | Liveness; returns version + known parser ids. |
| GET | `/formats` | Supported transcript formats (`fmt`, `description`). |
| GET | `/schema` | JSON Schema for the `Assessment` artifact. |
| POST | `/analyse` | JSON `{text, format?, source?}` → full `Assessment`. |
| POST | `/analyse/file` | Multipart `.txt` upload (+ optional `format` form field). |
| POST | `/analyse/stream` | Same body as `/analyse`; returns the markdown report. |

### Error mapping

* Bad/missing request fields → `422` (Pydantic validation).
* Unparseable transcript (`ParseError`, unknown `format` id) → `422` with
  `{"detail": "..."}`.
* Upload larger than 2 MiB → `413`.
* Anything unexpected → `500` with a generic `detail`; tracebacks are logged
  server-side and never returned.

## Auth-free by design

The API is intentionally unauthenticated: it is meant for a local demo and for
running behind a trusted proxy. It holds no user data between requests, keeps
no session state, and makes no outbound network calls, so there is nothing to
authorise and nothing to leak across requests. **Do not expose it directly to
the public internet** without putting authentication and TLS in front of it.

## Rate and size limits

* **Upload size:** hard cap of `2 MiB` per file (`MAX_UPLOAD_BYTES` in
  `era/api/app.py`). Larger uploads get `413` before any parsing happens.
* **Request body:** the JSON endpoints have no explicit byte cap; FastAPI /
  the ASGI server apply their own defaults. Transcripts are small text, so this
  is rarely relevant — set a reverse-proxy body limit if you expose the API.
* **Rate limiting:** none is implemented in-process. Because the service is
  stateless, add rate limiting at the proxy (nginx `limit_req`, a cloud gateway,
  etc.) rather than in application code.

## CORS

Loopback origins only — `http://localhost[:port]` and `http://127.0.0.1[:port]`
— which covers the bundled web demo. Credentials are not allowed. Widen the
regex in `era/api/app.py` if the demo is served from another host.
