# Part E verification log

## API verification

Command run from the project folder:

```powershell
$env:PYTHONPATH = "."
.\.venv\Scripts\python.exe .\tests\api_checks.py
```

Actual terminal output:

```text
Both saved pipelines start with build_features.
ETA and cancellation predictions matched offline on five orders.
Invalid order returned HTTP 422.
Support endpoint returned the expected refund policy.
Support endpoint refused the injection before policy retrieval.
All API checks passed.
```
## Docker verification

PowerShell could not find the Docker command on this machine.

```text
docker : The term 'docker' is not recognized as the name of a cmdlet, function, script file, or operable program.
```

The Docker image build and container run were unavailable. The API was verified locally with Uvicorn.

Local command:

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Actual server output:

```text
INFO:     Application startup complete.
INFO:     127.0.0.1:54670 - "GET /health HTTP/1.1" 200 OK
```

## Release gate verification

### Normal run

```powershell
.\.venv\Scripts\python.exe -m mlops.pipeline_gates
Write-Output "Exit code: $LASTEXITCODE"
```

```text
Training minority-class share: 6.54%
ETA RMSE: 6.1099 min | Maximum: 10.3247 min
Cancellation AP: 0.2421 | Minimum: 0.1313
Data-quality gate: PASS
Model gate: PASS
Output gate: PASS
Exit code: 0
```

### Deliberate failing run

```powershell
.\.venv\Scripts\python.exe -m mlops.pipeline_gates --simulate-failure
Write-Output "Exit code: $LASTEXITCODE"
```

```text
Simulating failure by making items constant in the training copy.
Training minority-class share: 6.54%
ETA RMSE: 6.1099 min | Maximum: 10.3247 min
Cancellation AP: 0.2421 | Minimum: 0.1313
Data-quality gate: FAIL
  - ETA constant features: numeric__items
  - Cancellation constant features: numeric__items
Model gate: PASS
Output gate: PASS
Exit code: 1
```

The 5% minimum minority-class share is configurable because a naturally rare event can have a lower valid base rate.

## Prediction monitoring

```powershell
.\.venv\Scripts\python.exe -m scripts.partE_monitoring_check
```

```text
Simulated requests: 200 (100 ETA, 100 cancellation risk)
Total predictions: 200
Total errors: 0
Last 100 cancellation predictions flagged: 17.00%
P50: 48.886 ms
P95: 202.640 ms
P99: 343.780 ms
Verified 200 log lines with only the approved fields.
```

| Requests | P50 (ms) | P95 (ms) | P99 (ms) |
| ---: | ---: | ---: | ---: |
| 200 | 48.886 | 202.640 | 343.780 |

P99 shows how long the slowest requests can take, which an average can hide.

### Twenty sample prediction log lines

```jsonl
{"timestamp": "2026-12-16T11:25:43.865448+00:00", "model_version": "1.0.0", "endpoint": "/predict/eta", "prediction": 44.85899947067549, "confidence": 0.9168060200668896, "latency_ms": 398.826, "status_code": 200}
{"timestamp": "2026-12-16T11:25:44.086276+00:00", "model_version": "1.0.0", "endpoint": "/predict/cancel-risk", "prediction": 0, "confidence": 0.169647216796875, "latency_ms": 214.238, "status_code": 200}
{"timestamp": "2026-12-16T11:25:44.238457+00:00", "model_version": "1.0.0", "endpoint": "/predict/eta", "prediction": 81.30649824924527, "confidence": 0.9168060200668896, "latency_ms": 140.503, "status_code": 200}
{"timestamp": "2026-12-16T11:25:44.594685+00:00", "model_version": "1.0.0", "endpoint": "/predict/cancel-risk", "prediction": 0, "confidence": 0.19037440419197083, "latency_ms": 342.002, "status_code": 200}
{"timestamp": "2026-12-16T11:25:44.866904+00:00", "model_version": "1.0.0", "endpoint": "/predict/eta", "prediction": 46.59247224013019, "confidence": 0.9168060200668896, "latency_ms": 266.703, "status_code": 200}
{"timestamp": "2026-12-16T11:25:44.954034+00:00", "model_version": "1.0.0", "endpoint": "/predict/cancel-risk", "prediction": 0, "confidence": 0.1512947529554367, "latency_ms": 82.975, "status_code": 200}
{"timestamp": "2026-12-16T11:25:45.022765+00:00", "model_version": "1.0.0", "endpoint": "/predict/eta", "prediction": 48.15487247038452, "confidence": 0.9168060200668896, "latency_ms": 61.749, "status_code": 200}
{"timestamp": "2026-12-16T11:25:45.079537+00:00", "model_version": "1.0.0", "endpoint": "/predict/cancel-risk", "prediction": 1, "confidence": 0.7267948985099792, "latency_ms": 49.294, "status_code": 200}
{"timestamp": "2026-12-16T11:25:45.153213+00:00", "model_version": "1.0.0", "endpoint": "/predict/eta", "prediction": 51.79469213038193, "confidence": 0.9168060200668896, "latency_ms": 68.847, "status_code": 200}
{"timestamp": "2026-12-16T11:25:45.238834+00:00", "model_version": "1.0.0", "endpoint": "/predict/cancel-risk", "prediction": 0, "confidence": 0.16821548342704773, "latency_ms": 79.894, "status_code": 200}
{"timestamp": "2026-12-16T11:25:45.301711+00:00", "model_version": "1.0.0", "endpoint": "/predict/eta", "prediction": 39.07245853113706, "confidence": 0.9168060200668896, "latency_ms": 56.373, "status_code": 200}
{"timestamp": "2026-12-16T11:25:45.371531+00:00", "model_version": "1.0.0", "endpoint": "/predict/cancel-risk", "prediction": 1, "confidence": 0.8420096039772034, "latency_ms": 65.322, "status_code": 200}
{"timestamp": "2026-12-16T11:25:45.449550+00:00", "model_version": "1.0.0", "endpoint": "/predict/eta", "prediction": 49.886087392749076, "confidence": 0.9168060200668896, "latency_ms": 70.485, "status_code": 200}
{"timestamp": "2026-12-16T11:25:45.531736+00:00", "model_version": "1.0.0", "endpoint": "/predict/cancel-risk", "prediction": 0, "confidence": 0.2399797886610031, "latency_ms": 77.117, "status_code": 200}
{"timestamp": "2026-12-16T11:25:45.597622+00:00", "model_version": "1.0.0", "endpoint": "/predict/eta", "prediction": 51.59658642750887, "confidence": 0.9168060200668896, "latency_ms": 60.171, "status_code": 200}
{"timestamp": "2026-12-16T11:25:45.698039+00:00", "model_version": "1.0.0", "endpoint": "/predict/cancel-risk", "prediction": 0, "confidence": 0.594104528427124, "latency_ms": 94.965, "status_code": 200}
{"timestamp": "2026-12-16T11:25:45.788567+00:00", "model_version": "1.0.0", "endpoint": "/predict/eta", "prediction": 39.13947977655177, "confidence": 0.9168060200668896, "latency_ms": 85.225, "status_code": 200}
{"timestamp": "2026-12-16T11:25:45.885352+00:00", "model_version": "1.0.0", "endpoint": "/predict/cancel-risk", "prediction": 1, "confidence": 0.799784779548645, "latency_ms": 91.395, "status_code": 200}
{"timestamp": "2026-12-16T11:25:45.968610+00:00", "model_version": "1.0.0", "endpoint": "/predict/eta", "prediction": 52.69250361550127, "confidence": 0.9168060200668896, "latency_ms": 74.82, "status_code": 200}
{"timestamp": "2026-12-16T11:25:46.068920+00:00", "model_version": "1.0.0", "endpoint": "/predict/cancel-risk", "prediction": 1, "confidence": 0.7392051815986633, "latency_ms": 94.997, "status_code": 200}
```
