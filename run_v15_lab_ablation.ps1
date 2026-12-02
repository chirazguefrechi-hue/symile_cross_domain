# Ablation: laboratory input without presence indicators (missing values drawn at random, indicators set to 0), seeds 101-102.
# Usage: powershell -ExecutionPolicy Bypass -File .\run_v15_lab_ablation.ps1 [-From 33]
param([string]$From = "31")

$env:PYTHONIOENCODING = "utf-8"
$A = "--arms Lab-only Trimodal"
$S = "--seeds 101 102"
$V = "symile_run_variant_v15.py --tag lab_noind --no-lab-presence --pretrain-ckpt model_pretrain_symile_v15.pth"

$steps = @(
  @("31", "$V symile_trimodal_train_seeds_v13_fixe.py $S $A", "31_lababl_cardiac.log"),
  @("32", "$V symile_thoracic_train_seeds_v13_fixe.py $S $A", "32_lababl_thoracic.log"),
  @("33", "$V symile_trimodal_test_seeds_v13_fix2.py $S $A",  "33_lababl_test_cardiac.log"),
  @("34", "$V symile_thoracic_test_seeds_v13_fix2.py $S $A",  "34_lababl_test_thoracic.log"),
  @("35", "symile_compare_init_v15.py --tags lab_noind --arm Lab-only $S", "35_lababl_compare_labonly.log"),
  @("36", "symile_compare_init_v15.py --tags lab_noind --arm Trimodal $S", "36_lababl_compare_trimodal.log")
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

Write-Host "Termine. Envoyer les logs 35 et 36."
