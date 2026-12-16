$model = "/d/models/dolphin-mixtral-8x22b-q2k-local/dolphin-2.9.2-mixtral-8x22b-Q2_K.gguf"
foreach ($cfg in @("zc","arena","zc","arena")) {
    $env:TENSORHIVE_RAMTIER = $(if ($cfg -eq "arena") { "1" } else { "0" })
    $env:TENSORHIVE_STATIC_PER_LAYER = "3"
    $env:TENSORHIVE_EXPERT_GPU_MB = "20480"
    $env:TENSORHIVE_TOPK_DECODE = "1"
    $env:TENSORHIVE_NO_EOS_STOP = "1"
    $out = & ./target/release/tensorhive.exe bench --model $model --prompt "Write a story about a dragon" --tokens 48 --ctx 2048 2>&1 | Out-String
    $tok = ([regex]::Match($out, "= ([\d.]+) tok/s")).Groups[1].Value
    $fill = ([regex]::Match($out, "static-moe\] .* in ([\d.]+)s")).Groups[1].Value
    Write-Output "$cfg : $tok tok/s (static fill ${fill}s)"
}
