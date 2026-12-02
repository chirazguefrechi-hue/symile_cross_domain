# Step 5: fine-tuning of the trimodal model initialized from the CLIP checkpoint (Windows PowerShell).
# Usage: powershell -ExecutionPolicy Bypass -File .\run_v15_clipft.ps1 [-From 15]
param([string]$From = "14")

$env:PYTHONIOENCODING = "utf-8"
$S = "--seeds 101 102 103 104 --arms Trimodal"
$V = "symile_run_variant_v15.py --tag ft_clip --pretrain-ckpt model_pretrain_clip_v15.pth"

$steps = @(
  @("14", "$V symile_trimodal_train_seeds_v13_fixe.py $S",  "14_clipft_cardiac.log"),
  @("15", "$V symile_thoracic_train_seeds_v13_fixe.py $S",  "15_clipft_thoracic.log"),
  @("16", "$V symile_trimodal_test_seeds_v13_fix2.py $S",   "16_clipft_test_cardiac.log"),
  @("17", "$V symile_thoracic_test_seeds_v13_fix2.py $S",   "17_clipft_test_thoracic.log"),
  @("18", "symile_compare_init_v15.py --tags ft_clip",      "18_compare_clipft.log")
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

Write-Host "Termine. Envoyer 14 a 18 (logs) et results_compare_init_ft_clip_v15.json."
