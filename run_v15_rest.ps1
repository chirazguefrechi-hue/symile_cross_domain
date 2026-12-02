# Runs test inference and all analyses in order (Windows PowerShell).
# Usage: powershell -ExecutionPolicy Bypass -File .\run_v15_rest.ps1 [-SkipClip] [-From 05]
param([switch]$SkipClip, [string]$From = "01b")

$env:PYTHONIOENCODING = "utf-8"

$steps = @(
  @("01b", "symile_clip_pretrain_v15.py",              "01b_pretrain_clip.log"),
  @("05",  "symile_trimodal_test_seeds_v13_fix2.py",    "05_test_cardiac.log"),
  @("06",  "symile_thoracic_test_seeds_v13_fix2.py",    "06_test_thoracic.log"),
  @("07",  "symile_trimodal_explain_val_v13_fix3.py",   "07_explain.log"),
  @("08",  "symile_thoracic_evaluate_test_v13_fix2.py", "08_evaluate.log"),
  @("09",  "results_tables_v13.py",                     "09_results_tables.log"),
  @("10",  "symile_calibration_v14.py",                 "10_calibration.log"),
  @("11",  "symile_linear_probe_v14.py",                "11_linear_probe.log"),
  @("12",  "symile_probe_baselines_v14.py",             "12_probe_baselines.log"),
  @("13",  "symile_calibration_ci_v15.py",              "13_calibration_ci.log")
)

$order = @($steps | ForEach-Object { $_[0] })
$startIdx = [array]::IndexOf($order, $From)
if ($startIdx -lt 0) { Write-Host "Etape inconnue : $From (choix : $($order -join ', '))"; exit 1 }

for ($i = $startIdx; $i -lt $steps.Count; $i++) {
  $code   = $steps[$i][0]
  $script = $steps[$i][1]
  $log    = $steps[$i][2]
  if ($SkipClip -and $code -eq "01b") { Write-Host "[$code] CLIP saute"; continue }
  if (-not (Test-Path $script)) { Write-Host "[$code] Script introuvable : $script"; exit 1 }

  $t0 = Get-Date
  Write-Host ("[{0}] {1} -> {2}  (debut {3:dd/MM HH:mm})" -f $code, $script, $log, $t0)
  cmd /c "python $script > $log 2>&1"
  $rc = $LASTEXITCODE
  $dur = (Get-Date) - $t0
  if ($rc -ne 0) {
    Write-Host ("[{0}] ECHEC (code {1}) apres {2:hh\:mm}. Fin du log :" -f $code, $rc, $dur)
    Get-Content $log -Tail 25
    Write-Host "Corriger puis relancer avec : -From $code"
    exit $rc
  }
  Write-Host ("[{0}] OK en {1:hh\:mm}" -f $code, $dur)
}

Write-Host "Toutes les etapes sont terminees. Envoyer les logs v15_*.log et les JSON listes dans RUN_ORDER_v15.txt."
