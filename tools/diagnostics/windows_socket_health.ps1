# Read-only Windows socket inventory. No endpoints, command lines, credentials,
# process termination, network changes, or files are recorded.
# Windows PowerShell: .\scripts\windows_socket_health.ps1 -InspectModules
# Repeat only as needed: -Samples 3 -IntervalSeconds 10 (one JSON object per sample).
[CmdletBinding()]
param(
    [ValidateRange(1, 12)][int]$Samples = 1,
    [ValidateRange(5, 60)][int]$IntervalSeconds = 10,
    [switch]$InspectModules
)

$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)

for ($sampleNumber = 1; $sampleNumber -le $Samples; $sampleNumber++) {
    $connections = @(Get-NetTCPConnection)
    $states = @($connections | Group-Object State | ForEach-Object {
        [PSCustomObject]@{ State = $_.Name; Count = $_.Count }
    })
    $owners = @($connections | Where-Object { $_.State -eq 'Bound' } |
        Group-Object OwningProcess | Sort-Object Count -Descending |
        Select-Object -First 5 | ForEach-Object {
            $process = Get-Process -Id ([int]$_.Name) -ErrorAction SilentlyContinue
            $moduleStatus = 'not_requested'
            $wslDeviceHost = $null
            if ($InspectModules -and $null -ne $process) {
                try {
                    $moduleNames = @($process.Modules | Select-Object -ExpandProperty ModuleName)
                    $wslDeviceHost = $moduleNames -contains 'wsldevicehost.dll'
                    $moduleStatus = 'read'
                } catch { $moduleStatus = 'unavailable' }
            }
            [PSCustomObject]@{
                Process = $process.ProcessName
                Pid = [int]$_.Name
                Bound = $_.Count
                Handles = $process.HandleCount
                WslDeviceHost = $wslDeviceHost
                ModuleInspection = $moduleStatus
            }
        })
    [PSCustomObject]@{
        CheckedAtUtc = [DateTime]::UtcNow.ToString('o')
        Sample = $sampleNumber
        States = $states
        TopBoundOwners = $owners
    } | ConvertTo-Json -Depth 5 -Compress
    if ($sampleNumber -lt $Samples) { Start-Sleep -Seconds $IntervalSeconds }
}
