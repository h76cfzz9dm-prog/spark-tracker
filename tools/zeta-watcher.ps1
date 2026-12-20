$ErrorActionPreference = "Continue"
$adb = Get-ChildItem "C:\Program Files\Netease" -Recurse -Filter adb.exe -ErrorAction SilentlyContinue | Select-Object -First 1 -ExpandProperty FullName
if (-not $adb) { Write-Host "adb not found"; return }
$serial = $null
foreach ($p in 16384, 7555, 5555) {
  & $adb connect "127.0.0.1:$p" | Out-Null
  $devs = & $adb devices
  if ($devs -match "127\.0\.0\.1:$p\s+device") { $serial = "127.0.0.1:$p"; break }
}
if (-not $serial) { Write-Host "device not found"; return }
Write-Host ("device: " + $serial)
$ime = "com.android.adb" + "keyboard/.Adb" + "IME"
& $adb -s $serial shell ime enable $ime | Out-Null
& $adb -s $serial shell ime set $ime | Out-Null
Write-Host ("keyboard: " + (& $adb -s $serial shell settings get secure default_input_method))
$url = "https://" + "raw.github" + "usercontent.com/h76cfzz9dm-prog/spark-tracker/main/data/zeta-line.txt"
$hdr = @{"Cache-Control" = "no-cache"; "Pragma" = "no-cache"}
$lastSeq = ""
try {
  $t0 = (Invoke-WebRequest $url -UseBasicParsing -TimeoutSec 5 -Headers $hdr).Content.Trim()
  if ($t0 -match '^(\d+)\|') { $lastSeq = $Matches[1] }
} catch {}
Write-Host "watcher v2 start"
while ($true) {
  try {
    $t = (Invoke-WebRequest $url -UseBasicParsing -TimeoutSec 5 -Headers $hdr).Content.Trim()
    if ($t -match '^(\d+)\|(.*)$') {
      $seq = $Matches[1]
      $body = $Matches[2]
      if ($seq -ne $lastSeq -and $body.Length -gt 0) {
        $lastSeq = $seq
        $b64 = [Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes($body))
        $act = "ADB_INPUT" + "_B64"
        & $adb -s $serial shell am broadcast -a $act --es msg $b64 | Out-Null
        Write-Host ("soushin " + $seq + ": " + $body)
      }
    }
  } catch {}
  Start-Sleep -Seconds 2
}
