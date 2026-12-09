param(
    [Parameter(Mandatory)]
    [ValidateSet('split', 'web', 'features', 'train4', 'train7')]
    [string]$Task,
    [string]$Python = 'python'
)

$ErrorActionPreference = 'Stop'
$executable = (Get-Command $Python -CommandType Application).Source
$project = Join-Path $PSScriptRoot '../../seasound'
Push-Location -LiteralPath $project
try {
    switch ($Task) {
        'split' {
            $checkCsv = Join-Path ([IO.Path]::GetTempPath()) ("seasound-split-" + [guid]::NewGuid() + ".csv")
            & $executable -m data_io.split --seed 42 --output $checkCsv --wav-root data/vtuad_wav/strict_interval_wav/inclusion_4000_exclusion_6000
            if ($LASTEXITCODE -ne 0) { throw "Split validation failed." }
            $columns = 'recording_id','path','dataset','unified_label','split','duration_sec'
            if (Compare-Object (Import-Csv data/catalog.csv) (Import-Csv $checkCsv) -Property $columns) {
                throw "Regenerated catalog differs: $checkCsv"
            }
            Write-Output "All catalog records match: $checkCsv"
        }
        'web' { & $executable -m flask --app web.app run --host 127.0.0.1 --port 5000 }
        'features' { & $executable -m data_io.build_features --config configs/preprocess_nfft4096.yaml }
        'train4' { & $executable -m ml.train --config configs/train_repro.yaml }
        'train7' { & $executable -m ml.train --config runs/20261206-031940_7cls_noTanker_bal_v2_s42/config.yaml }
    }
    if ($LASTEXITCODE -ne 0) { throw "SeaSound task failed: $Task (exit $LASTEXITCODE)" }
} finally {
    Pop-Location
}
