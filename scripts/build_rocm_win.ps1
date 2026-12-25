<#
.SYNOPSIS
  在 Windows (x86_64) 上使用 AMD ROCm / HIP SDK (clang++ + Ninja) 构建 tela-rocm v0.5.23-rocm.1。
  默认同时编译 RDNA 4 (gfx1201, gfx1200) 与 RDNA 3 (gfx1100) 三架构。
  支持已有本机 HIP SDK 7.2 / ROCm SDK (-RocmRoot) 或自动拉取官方 ROCm 10.2.0 (TheRock) Windows SDK (-AutoInstallSdk)。
#>
param(
  [string]$RocmRoot = "",
  [string]$Archs = "gfx1201;gfx1200;gfx1100",
  [string]$PackageVersion = "v0.5.23-rocm.1",
  [string]$BuildDir = "build-rocm-win",
  [string]$DistDir = "dist-rocm-win",
  [switch]$AutoInstallSdk,
  [switch]$BuildTests = $true,
  [switch]$RunCpuTests,
  [switch]$PackageZip
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$PackageName = "tela-rocm-$PackageVersion-windows-x86_64"
Write-Host "=== tela-rocm Windows 构建脚本 ($PackageVersion) ==="
Write-Host "RepoRoot : $RepoRoot"
Write-Host "Archs    : $Archs"
Write-Host "Package  : $PackageName"

$RuntimeBinDirs = @()

if ($AutoInstallSdk -and [string]::IsNullOrWhiteSpace($RocmRoot)) {
  $VenvDir = Join-Path $RepoRoot ".venv-rocm102-win"
  $PyExe = Join-Path $VenvDir "Scripts\python.exe"
  if (-not (Test-Path $PyExe)) {
    Write-Host "创建虚拟环境: $VenvDir"
    python -m venv $VenvDir
  }
  & $PyExe -m pip install --upgrade pip
  Write-Host "从官方 whl-next 安装 ROCm 10.2.0 Windows SDK 与 Ninja..."
  & $PyExe -m pip install --no-cache-dir ninja setuptools
  $env:ROCM_SDK_TARGET_FAMILY = "gfx1201"
  & $PyExe -m pip install --no-cache-dir `
    --extra-index-url https://stable.repo.amd.com/rocm/whl-next/ `
    "rocm-sdk-core==10.2.0" `
    "rocm-sdk-devel==10.2.0" `
    "rocm-sdk-libraries==10.2.0" `
    "rocm-sdk-device-gfx1201==10.2.0" `
    "rocm-sdk-device-gfx1100==10.2.0"
  $prevEap = $ErrorActionPreference
  $ErrorActionPreference = "Continue"
  try {
    & $PyExe -m pip install --no-cache-dir `
      --extra-index-url https://stable.repo.amd.com/rocm/whl-next/ `
      "rocm-sdk-device-gfx1200==10.2.0" 2>$null | Out-Null
  } catch {}
  $ErrorActionPreference = $prevEap
  $global:LASTEXITCODE = 0
  & $PyExe -m pip install --no-cache-dir --no-deps `
    --extra-index-url https://stable.repo.amd.com/rocm/whl-next/ `
    "rocm==10.2.0"

  $SitePkgs = (& $PyExe -c "import sysconfig; print(sysconfig.get_paths()['purelib'])").Trim()
  $VenvScripts = Join-Path $VenvDir "Scripts"
  if ($env:PATH -notlike "*$VenvScripts*") { $env:PATH = "$VenvScripts;$env:PATH" }

  Write-Host "执行 python -m rocm_sdk init 展开开发包头文件与导入库..."
  & $PyExe -m rocm_sdk init
  if ($LASTEXITCODE -ne 0) { throw "rocm_sdk init 失败 ($LASTEXITCODE)" }
  $SdkRootFromCli = (& $PyExe -m rocm_sdk path --root).Trim()
  if ($LASTEXITCODE -eq 0 -and $SdkRootFromCli -and (Test-Path $SdkRootFromCli)) {
    Write-Host "rocm_sdk path --root => $SdkRootFromCli"
    $RocmRoot = $SdkRootFromCli
  }

  if ([string]::IsNullOrWhiteSpace($RocmRoot) -or -not (Test-Path $RocmRoot)) {
    foreach ($candDir in @("_rocm_sdk_devel", "_rocm_sdk_core")) {
      $p = Join-Path $SitePkgs $candDir
      if ((Test-Path "$p\lib\llvm\bin\clang++.exe") -or (Test-Path "$p\bin\clang++.exe")) {
        $RocmRoot = $p
        break
      }
    }
  }
  if ([string]::IsNullOrWhiteSpace($RocmRoot) -or -not (Test-Path $RocmRoot)) {
    $FoundClang = Get-ChildItem $SitePkgs -Filter "clang++.exe" -Recurse -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($FoundClang) {
      $d = $FoundClang.Directory
      while ($d -and ($d.Name -notin @("_rocm_sdk_devel", "_rocm_sdk_core", "rocm_sdk_devel", "rocm_sdk_core")) -and ($d.FullName -ne $SitePkgs)) {
        $d = $d.Parent
      }
      if ($d -and ($d.FullName -ne $SitePkgs)) { $RocmRoot = $d.FullName }
    }
  }

  foreach ($sub in @("_rocm_sdk_core\bin", "_rocm_sdk_libraries\bin", "_rocm_sdk_devel\bin", "_rocm_sdk_core\lib", "_rocm_sdk_libraries\lib", "_rocm_sdk_devel\lib")) {
    $p = Join-Path $SitePkgs $sub
    if (Test-Path $p) { $RuntimeBinDirs += $p }
  }
}

if ([string]::IsNullOrWhiteSpace($RocmRoot)) {
  if ($env:TELA_ROCM_ROOT) { $RocmRoot = $env:TELA_ROCM_ROOT }
  elseif ($env:HIP_PATH) { $RocmRoot = $env:HIP_PATH }
  elseif ($env:ROCM_PATH) { $RocmRoot = $env:ROCM_PATH }
  else {
    $cands = Get-ChildItem "C:\Program Files\AMD\ROCm" -Directory -ErrorAction SilentlyContinue | Sort-Object Name
    if ($cands) { $RocmRoot = $cands[-1].FullName }
  }
}

if ([string]::IsNullOrWhiteSpace($RocmRoot) -or -not (Test-Path $RocmRoot)) {
  throw "未找到 ROCm SDK 目录，请传 -RocmRoot 或启用 -AutoInstallSdk。"
}

$RocmRoot = (Resolve-Path $RocmRoot).Path
Write-Host "RocmRoot : $RocmRoot"

$ClangXX = ""
$ClangC = ""
foreach ($c in @("$RocmRoot\lib\llvm\bin\clang++.exe", "$RocmRoot\bin\clang++.exe")) {
  if (Test-Path $c) { $ClangXX = $c; break }
}
foreach ($c in @("$RocmRoot\lib\llvm\bin\clang.exe", "$RocmRoot\bin\clang.exe")) {
  if (Test-Path $c) { $ClangC = $c; break }
}
if (-not $ClangXX) { throw "未在 $RocmRoot 下找到 clang++.exe" }
Write-Host "Clang++  : $ClangXX"
& $ClangXX --version | Select-Object -First 2

$SdkBinPaths = @("$RocmRoot\lib\llvm\bin", "$RocmRoot\bin") + $RuntimeBinDirs
foreach ($p in $SdkBinPaths) {
  if ((Test-Path $p) -and ($env:PATH -notlike "*$p*")) {
    $env:PATH = "$p;$env:PATH"
  }
}

$BuildPath = Join-Path $RepoRoot $BuildDir
$NativeDir = Join-Path $RepoRoot "native"
$RocmRootCmake = $RocmRoot -replace '\\', '/'
$ClangXXCmake = $ClangXX -replace '\\', '/'
$ClangCCmake = $ClangC -replace '\\', '/'

$PrefixPaths = @($RocmRootCmake, "$RocmRootCmake/lib/cmake")
$ParentDir = Split-Path $RocmRoot -Parent
foreach ($sib in @("_rocm_sdk_devel", "_rocm_sdk_core", "_rocm_sdk_libraries")) {
  $sp = Join-Path $ParentDir $sib
  if (Test-Path $sp) {
    $spCmake = $sp -replace '\\', '/'
    if ($PrefixPaths -notcontains $spCmake) {
      $PrefixPaths += $spCmake
      $PrefixPaths += "$spCmake/lib/cmake"
    }
  }
}
$PrefixJoined = $PrefixPaths -join ";"

Write-Host "=== CMake 配置 ==="
cmake -S $NativeDir -B $BuildPath -G Ninja `
  -DCMAKE_BUILD_TYPE=Release `
  -DTELA_ROCM=ON `
  "-DTELA_ROCM_ROOT=$RocmRootCmake" `
  "-DTELA_ROCM_ARCHS=$Archs" `
  "-DCMAKE_C_COMPILER=$ClangCCmake" `
  "-DCMAKE_CXX_COMPILER=$ClangXXCmake" `
  "-DCMAKE_PREFIX_PATH=$PrefixJoined" `
  "-DTELA_TESTS=$(if ($BuildTests) { 'ON' } else { 'OFF' })"
if ($LASTEXITCODE -ne 0) { throw "CMake 配置失败 ($LASTEXITCODE)" }

$Targets = @("tela-cli", "tela", "tela_w4a4")
if ($BuildTests) {
  $Targets += @(
    "test_core_heap",
    "test_h3_latent_upscaler",
    "test_relayvsr_ops",
    "test_seedvr2_ops",
    "test_kernels_w4a4_c",
    "test_kernels_linear_int4",
    "test_kernels_linear_calibrate_int4",
    "test_kernels_linear_w4a8",
    "test_kernels_linear_int8",
    "test_kernels_attn_reblock_large",
    "test_ideogram4_attn_d256",
    "test_ideogram4_ops_and_vae",
    "test_qwen_image21_gpu",
    "test_krea2_gpu",
    "test_core_arena",
    "test_core_oom_report",
    "test_core_os",
    "test_core_safetensors",
    "test_engine_options",
    "test_engine_serve",
    "test_engine_registry",
    "test_convrot_quant_ssot",
    "test_latent_upscaler_cpu",
    "test_upscaler_cli_and_policy",
    "test_vram_pick",
    "test_ideogram4_cpu",
    "test_qwen_image21_cpu",
    "test_krea2_cpu"
  )
}

Write-Host "=== 编译目标 ($($Targets.Count) 项) ==="
cmake --build $BuildPath --target @Targets -j $env:NUMBER_OF_PROCESSORS
if ($LASTEXITCODE -ne 0) { throw "CMake 编译失败 ($LASTEXITCODE)" }

Write-Host "=== 校验生成二进制 CLI 启动 ==="
$TelaExe = Join-Path $BuildPath "tela.exe"
& $TelaExe --version
if ($LASTEXITCODE -ne 0) { throw "tela.exe --version 失败" }

if ($RunCpuTests) {
  Write-Host "=== 运行 Windows CPU 与 C ABI 单元测试 ==="
  $CpuTests = @(
    "test_core_arena.exe",
    "test_core_oom_report.exe",
    "test_core_os.exe",
    "test_core_safetensors.exe",
    "test_engine_options.exe",
    "test_engine_serve.exe",
    "test_engine_registry.exe",
    "test_kernels_w4a4_c.exe",
    "test_convrot_quant_ssot.exe",
    "test_latent_upscaler_cpu.exe",
    "test_upscaler_cli_and_policy.exe",
    "test_vram_pick.exe",
    "test_ideogram4_cpu.exe",
    "test_qwen_image21_cpu.exe",
    "test_krea2_cpu.exe"
  )
  foreach ($t in $CpuTests) {
    $tp = Join-Path $BuildPath $t
    Write-Host "  -> 运行 $t"
    & $tp
    if ($LASTEXITCODE -ne 0) { throw "CPU 单测失败: $t (rc=$LASTEXITCODE)" }
  }
  Write-Host "=== 全部 $($CpuTests.Count) 项 Windows CPU / C ABI 单测 PASS ==="
}

if ($PackageZip) {
  $DistPath = Join-Path $RepoRoot $DistDir
  $StageDir = Join-Path $DistPath $PackageName
  if (Test-Path $StageDir) { Remove-Item -Recurse -Force $StageDir }
  New-Item -ItemType Directory -Force -Path "$StageDir\bin", "$StageDir\lib", "$StageDir\tests" | Out-Null

  foreach ($f in @("tela.exe", "tela.dll", "tela_w4a4.dll")) {
    $src = Join-Path $BuildPath $f
    if (Test-Path $src) { Copy-Item $src "$StageDir\bin\" }
  }
  foreach ($f in @("tela.lib", "libtela.dll.a", "tela_w4a4.lib", "libtela_w4a4.dll.a")) {
    $src = Join-Path $BuildPath $f
    if (Test-Path $src) { Copy-Item $src "$StageDir\lib\" }
  }
  if (Test-Path (Join-Path $RepoRoot "native\include\tela")) {
    Copy-Item -Recurse (Join-Path $RepoRoot "native\include\tela") "$StageDir\include\tela"
  }
  foreach ($f in @(
    "test_core_heap.exe", "test_h3_latent_upscaler.exe", "test_relayvsr_ops.exe", "test_seedvr2_ops.exe",
    "test_kernels_w4a4_c.exe", "test_kernels_linear_int4.exe", "test_kernels_linear_calibrate_int4.exe",
    "test_kernels_linear_w4a8.exe", "test_kernels_linear_int8.exe", "test_kernels_attn_reblock_large.exe",
    "test_ideogram4_attn_d256.exe", "test_ideogram4_ops_and_vae.exe",
    "test_qwen_image21_gpu.exe", "test_krea2_gpu.exe"
  )) {
    $src = Join-Path $BuildPath $f
    if (Test-Path $src) { Copy-Item $src "$StageDir\tests\" }
  }

  if (Get-Command dumpbin.exe -ErrorAction SilentlyContinue) {
    Write-Host "=== Windows 二进制 DLL 依赖表检查 ==="
    foreach ($bin in @("tela.exe", "tela.dll", "tela_w4a4.dll")) {
      $bp = Join-Path "$StageDir\bin" $bin
      if (Test-Path $bp) {
        Write-Host "--- $bin ---"
        & dumpbin.exe /nologo /dependents $bp
      }
    }
  }

  foreach ($doc in @("README.md", "ENTERPRISE.md", "LICENSE", "THIRD_PARTY_NOTICES.txt")) {
    $dp = Join-Path $RepoRoot $doc
    if (Test-Path $dp) { Copy-Item $dp $StageDir }
  }
  if (Test-Path (Join-Path $RepoRoot "native\presets")) {
    Copy-Item -Recurse (Join-Path $RepoRoot "native\presets") "$StageDir\presets"
  }
  if (Test-Path (Join-Path $RepoRoot "native\assets")) {
    Copy-Item -Recurse (Join-Path $RepoRoot "native\assets") "$StageDir\assets"
  }

  Write-Host "=== 打包文件清单 ==="
  Get-ChildItem $StageDir -Recurse -File | ForEach-Object {
    $rel = $_.FullName.Substring($StageDir.Length + 1)
    Write-Host ("  {0,12:N0} B  {1}" -f $_.Length, $rel)
  }

  $ZipPath = Join-Path $DistPath "$PackageName.zip"
  if (Test-Path $ZipPath) { Remove-Item -Force $ZipPath }
  Compress-Archive -Path "$StageDir\*" -DestinationPath $ZipPath -CompressionLevel Optimal
  $Hash = (Get-FileHash $ZipPath -Algorithm SHA256).Hash
  Write-Host "PACKAGED: $ZipPath"
  Write-Host "SHA256  : $Hash"
}
