#!/usr/bin/env bash
# Windows-side GPU memory (GiB): dedicated and shared, summed over adapters.
powershell.exe -NoProfile -Command "\$d=(Get-Counter '\GPU Adapter Memory(*)\Dedicated Usage').CounterSamples | Measure-Object CookedValue -Sum; \$s=(Get-Counter '\GPU Adapter Memory(*)\Shared Usage').CounterSamples | Measure-Object CookedValue -Sum; '{0:N2} dedicated, {1:N2} shared' -f (\$d.Sum/1GB), (\$s.Sum/1GB)" 2>/dev/null | tr -d '\r'
