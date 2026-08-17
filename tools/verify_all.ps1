$ErrorActionPreference = 'Stop'
$env:TEMP = 'D:\aicraft\tmp'
$env:TMP = 'D:\aicraft\tmp'
$env:PYTEST_ADDOPTS = '-p no:cacheprovider'
New-Item -ItemType Directory -Force D:\aicraft\tmp | Out-Null
$env:Path = "D:\aicraft\cuda\v12.5\bin;D:\aicraft\tools\cmake-3.31.6-windows-x86_64\bin;$env:Path"
$env:PYTHONPATH = "D:\aicraft\python-packages;python"
$bin = "build-cuda3\Release"
& "$bin\aicraft_cuda_rmsnorm_test.exe"
& "$bin\aicraft_cuda_gemm_test.exe"
& "$bin\aicraft_cuda_softmax_test.exe"
& "$bin\aicraft_cuda_attention_test.exe"
& "$bin\aicraft_cuda_kv_cache_test.exe"
& "$bin\aicraft_cuda_kv_read_test.exe"
& "$bin\aicraft_cuda_benchmark.exe"
& "C:\Users\ASUS\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe" -m pytest -q
if ($LASTEXITCODE -ne 0) { throw "pytest failed with exit code $LASTEXITCODE" }
& "build-consumer\Release\consumer.exe"
Write-Host "AICraft verification passed" -ForegroundColor Green
