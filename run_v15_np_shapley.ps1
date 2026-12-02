# Shapley analysis with non-pretrained arms (ImageNet CXR, random ECG and laboratory encoders), seeds 101-102.
# Usage: powershell -ExecutionPolicy Bypass -File .\run_v15_np_shapley.ps1 [-From 27]
param([string]$From = "25")

$env:PYTHONIOENCODING = "utf-8"
$A = "--arms Lab-only CXR-only ECG-only CXR+Lab CXR+ECG ECG+Lab"
$S = "--seeds 101 102"
$V = "symile_run_variant_v15.py --tag np_shap --no-pretrain --pretrain-ckpt model_pretrain_symile_v15.pth"

$steps = @(
  @("25", "$V symile_trimodal_train_seeds_v13_fixe.py $S $A", "25_np_cardiac.log"),
  @("26", "$V symile_thoracic_train_seeds_v13_fixe.py $S $A", "26_np_thoracic.log"),
  @("27", "$V symile_trimodal_test_seeds_v13_fix2.py $S $A",  "27_np_test_cardiac.log"),
  @("28", "$V symile_thoracic_test_seeds_v13_fix2.py $S $A",  "28_np_test_thoracic.log"),
  @("29", "symile_np_shapley_prepare_v15.py --tag np_shap $S", "29_np_prepare.log"),
  @("30", "$V symile_thoracic_evaluate_test_v13_fix2.py $S",  "30_np_shapley.log")
)

$order = @($steps | ForEach-Object { $_[0] })
$startIdx = [array]::IndexOf($order, $From)
if ($startIdx -lt 0) { Write-Host "Etape inconnue : $From (choix : $($order -join ', '))"; exit 1 }

for ($i = $startIdx; $i -lt $steps.Count; $i++) {
  $code = $steps[$i][0]
  $cmd  = $steps[$i][1]
  $log  = $steps[$i][2]
  $t0 = Get-Date
  Write-Host ("[{0}] {1}  (debut {2:dd/MM HH:mm})" -f $code, $log, $t0)
  cmd /c "python $cmd > $log 2>&1"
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

Write-Host "Termine. Envoyer 30_np_shapley.log et np_shap\results_thoracic_TEST_v13.json."
