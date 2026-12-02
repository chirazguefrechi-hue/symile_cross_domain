# Step 6: two additional pretraining seeds per objective, linear probes, optional fine-tuning (Windows PowerShell).
# Usage: powershell -ExecutionPolicy Bypass -File .\run_v15_pretrain_seeds.ps1 [-WithFinetune] [-From s44-symile]
param([switch]$WithFinetune, [string]$From = "s43-symile", [int[]]$Seeds = @(43, 44))

$env:PYTHONIOENCODING = "utf-8"
$S = "--seeds 101 102 103 104 --arms Trimodal"
$steps = @()
foreach ($s in $Seeds) {
  $P = "symile_run_variant_v15.py --tag pt_s$s --pretrain-seed $s"
  $steps += ,@("s$s-symile", "$P symile_trimodal_train_hf_af_ihd_v15.py", "19_pt_s${s}_symile.log")
  $steps += ,@("s$s-clip",   "$P symile_clip_pretrain_v15.py",            "20_pt_s${s}_clip.log")
  $steps += ,@("s$s-probe",  "symile_run_variant_v15.py --tag pt_s$s symile_linear_probe_v14.py", "21_pt_s${s}_probe.log")
}
$steps += ,@("summary", "symile_pretrain_seeds_summary_v15.py --tags " + (($Seeds | ForEach-Object { "pt_s$_" }) -join " "), "22_pretrain_seeds_summary.log")
if ($WithFinetune) {
  $tags = @()
  foreach ($s in $Seeds) {
    foreach ($obj in @("symile", "clip")) {
      $t = "ft_${obj}_s$s"
      $tags += $t
      $V = "symile_run_variant_v15.py --tag $t --pretrain-ckpt pt_s$s\model_pretrain_${obj}_v15.pth"
      $steps += ,@("$t-card",  "$V symile_trimodal_train_seeds_v13_fixe.py $S", "23_${t}_cardiac.log")
      $steps += ,@("$t-thor",  "$V symile_thoracic_train_seeds_v13_fixe.py $S", "23_${t}_thoracic.log")
      $steps += ,@("$t-tcard", "$V symile_trimodal_test_seeds_v13_fix2.py $S",  "23_${t}_test_cardiac.log")
      $steps += ,@("$t-tthor", "$V symile_thoracic_test_seeds_v13_fix2.py $S",  "23_${t}_test_thoracic.log")
    }
  }
  $steps += ,@("compare", "symile_compare_init_v15.py --tags " + ($tags -join " "), "24_compare_pretrain_seeds.log")
}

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

Write-Host "Termine. Envoyer les logs 19 a 24 et results_pretrain_seeds_v15.json."
