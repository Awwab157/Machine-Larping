# Rebuild features -> sample -> eval sets -> leakage tests -> benchmark, stopping at the first failure.
# Usage (from the project root):  powershell -File src\run_pipeline.ps1 *> reports\logs\pipeline.log
$ErrorActionPreference = "Stop"
$env:PYTHONIOENCODING = "utf-8"
$py = ".venv\Scripts\python.exe"
$steps = @(
    "src\features\build_features.py",
    "src\features\add_weather.py",
    "src\features\make_sample.py",
    "src\features\make_eval_sets.py",
    "tests\test_leakage.py",
    "tests\test_weather.py",
    "src\models\benchmark.py"
)
foreach ($s in $steps) {
    Write-Output "===== $(Get-Date -Format HH:mm:ss) $s"
    $ok = $false
    for ($try = 1; $try -le 3 -and -not $ok; $try++) {   # Smart App Control sometimes blocks a DLL on first load
        & $py -u $s
        if ($LASTEXITCODE -eq 0) { $ok = $true } else { Write-Output "exit $LASTEXITCODE (try $try)" }
    }
    if (-not $ok) { Write-Output "FAILED at $s"; exit 1 }
}
Write-Output "===== $(Get-Date -Format HH:mm:ss) pipeline complete"
