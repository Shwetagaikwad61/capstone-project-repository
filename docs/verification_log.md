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
