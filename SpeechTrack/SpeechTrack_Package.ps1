# # # 取得實際套件位置
# # $llamaLib = (& python -c "from pathlib import Path; import importlib.util; s = importlib.util.find_spec('llama_cpp'); print(Path(s.origin).parent / 'lib')").Trim()

# # # 檢查來源是否正確
# # if (-not (Test-Path -LiteralPath (Join-Path $llamaLib "llama.dll"))) {
# #     throw "找不到 llama.dll，請檢查來源：$llamaLib"
# # }

# # # 基本打包參數
# # $pyiArgs = @(
# #     "-D",
# #     "-n", "SpeechTrack_test",
# #     "--clean",
# #     "--noconfirm",
# #     "--collect-all", "opencc",
# #     "--hidden-import=opencc.clib.opencc_clib",
# #     "--collect-all", "transcribe_cpp_native",
# #     "--copy-metadata", "transcribe-cpp-native",
# #     "--copy-metadata", "transcribe-cpp",
# #     "--hidden-import=model_worker",
# #     "--noupx"
# # )

# # # 只收集 llama_cpp/lib 下的 DLL
# # Get-ChildItem -LiteralPath $llamaLib -File -Filter "*.dll" |
# #     ForEach-Object {
# #         $pyiArgs += @(
# #             "--add-binary",
# #             "$($_.FullName);llama_cpp/lib"
# #         )
# #     }

# # $pyiArgs += "SpeechTrack_test1.py"

# # # 開始打包
# # python -m PyInstaller @pyiArgs

# # $destination_path = "C:\Allen\PythonProject\SpeechTrack\SpeechTrack_STT\Speedup_backend_test\SpeechTrack\dist\SpeechTrack_test"
# # $dict_exist = Test-Path $destination_path

# # if ($dict_exist){
# #     Copy-Item -Path "C:\Allen\PythonProject\SpeechTrack\SpeechTrack_STT\Speedup_backend_test\SpeechTrack\models\" -Destination $destination_path -Recurse -Force
# #     Copy-Item -Path "C:\Allen\PythonProject\SpeechTrack\SpeechTrack_STT\Speedup_backend_test\SpeechTrack\frontend\" -Destination $destination_path -Recurse -Force
# # }


# $ErrorActionPreference = 'Stop'
# $PSNativeCommandUseErrorActionPreference = $false

# $projectPath = $PSScriptRoot
# $appName = 'SpeechTrack_test'
# $entryScript = Join-Path $projectPath 'SpeechTrack_test1.py'
# $resourceFolders = @('models', 'frontend')
# $pythonExe = Join-Path $projectPath 'SpeechTrack_Local.venv\Scripts\python.exe'

# if (-not (Test-Path -LiteralPath $pythonExe -PathType Leaf)) {
#     $pythonExe = (Get-Command python -CommandType Application -TotalCount 1).Source
# }

# if (-not (Test-Path -LiteralPath $entryScript -PathType Leaf)) {
#     throw "Entry script not found: $entryScript"
# }
# foreach ($folder in $resourceFolders) {
#     $source = Join-Path $projectPath $folder
#     if (-not (Test-Path -LiteralPath $source -PathType Container)) {
#         throw "Resource folder not found: $source"
#     }
# }

# $llamaLib = & $pythonExe -c "from pathlib import Path; import importlib.util; s = importlib.util.find_spec('llama_cpp'); print(Path(s.origin).parent / 'lib' if s else '')"
# if ($LASTEXITCODE -ne 0 -or -not $llamaLib) {
#     throw "Could not locate llama_cpp using $pythonExe"
# }
# $llamaLib = $llamaLib.Trim()
# if (-not (Test-Path -LiteralPath (Join-Path $llamaLib 'llama.dll') -PathType Leaf)) {
#     throw "llama.dll not found in $llamaLib"
# }

# $distPath = [IO.Path]::GetFullPath((Join-Path $projectPath 'dist'))
# $destinationPath = Join-Path $distPath $appName
# $buildId = [guid]::NewGuid().ToString('N').Substring(0, 12)
# $stagePath = [IO.Path]::GetFullPath((Join-Path $distPath ".pyi_$buildId"))
# $stageDist = Join-Path $stagePath 'out'
# $stagedApp = Join-Path $stageDist $appName
# $previousApp = Join-Path $stagePath 'previous'

# $pyiArgs = @(
#     '-D',
#     '-n', $appName,
#     '--clean',
#     '--noconfirm',
#     '--distpath', $stageDist,
#     '--workpath', (Join-Path $stagePath 'work'),
#     '--specpath', $stagePath,
#     '--collect-all', 'opencc',
#     '--hidden-import=opencc.clib.opencc_clib',
#     '--collect-all', 'transcribe_cpp_native',
#     '--copy-metadata', 'transcribe-cpp-native',
#     '--copy-metadata', 'transcribe-cpp',
#     '--hidden-import=model_worker',
#     '--noupx'
# )
# foreach ($dll in Get-ChildItem -LiteralPath $llamaLib -File -Filter '*.dll') {
#     $pyiArgs += @('--add-binary', "$($dll.FullName);llama_cpp/lib")
# }
# $pyiArgs += $entryScript

# [void][IO.Directory]::CreateDirectory($stagePath)
# $oldAppMoved = $false
# $defaultPublished = $false

# try {
#     $previousCache = $env:PYINSTALLER_CONFIG_DIR
#     Push-Location -LiteralPath $projectPath
#     try {
#         $env:PYINSTALLER_CONFIG_DIR = Join-Path $stagePath 'cache'
#         & $pythonExe -m PyInstaller @pyiArgs
#         if ($LASTEXITCODE -ne 0) {
#             throw "PyInstaller failed with exit code $LASTEXITCODE."
#         }
#     }
#     finally {
#         $env:PYINSTALLER_CONFIG_DIR = $previousCache
#         Pop-Location
#     }

#     if (-not (Test-Path -LiteralPath (Join-Path $stagedApp "$appName.exe") -PathType Leaf)) {
#         throw "PyInstaller finished without producing $appName.exe."
#     }
#     foreach ($folder in $resourceFolders) {
#         Copy-Item -LiteralPath (Join-Path $projectPath $folder) -Destination $stagedApp -Recurse -Force
#     }

#     # Publish only after the executable and resources are ready.
#     try {
#         if (Test-Path -LiteralPath $destinationPath) {
#             $oldApp = Get-Item -LiteralPath $destinationPath -Force
#             if (-not $oldApp.PSIsContainer -or ($oldApp.Attributes -band [IO.FileAttributes]::ReparsePoint)) {
#                 throw [IO.IOException]::new("The existing output is not a regular directory.")
#             }
#             [IO.Directory]::Move($destinationPath, $previousApp)
#             $oldAppMoved = $true
#         }

#         [IO.Directory]::Move($stagedApp, $destinationPath)
#         $defaultPublished = $true
#     }
#     catch [IO.IOException], [UnauthorizedAccessException] {
#         Write-Warning "Could not publish to $destinationPath. $($_.Exception.Message)"
#         if ($oldAppMoved) {
#             try {
#                 [IO.Directory]::Move($previousApp, $destinationPath)
#                 $oldAppMoved = $false
#             }
#             catch {
#                 Write-Warning "The previous package can be recovered from $previousApp."
#             }
#         }

#         $destinationPath = Join-Path $distPath "${appName}_$buildId"
#         [IO.Directory]::Move($stagedApp, $destinationPath)
#     }

#     Write-Host ("Package ready: {0}" -f (Join-Path $destinationPath "$appName.exe"))
# }
# finally {
#     # Keep the previous package if its original location could not be restored.
#     if (-not $oldAppMoved -or $defaultPublished) {
#         try {
#             $stage = Get-Item -LiteralPath $stagePath -Force
#             if ($stage.Parent.FullName -eq $distPath -and
#                 -not ($stage.Attributes -band [IO.FileAttributes]::ReparsePoint)) {
#                 [IO.Directory]::Delete($stage.FullName, $true)
#             }
#         }
#         catch{

#         }
#     }
# }

$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $false

$projectPath = $PSScriptRoot
$appName = 'SpeechTrackEdge'
$entryScript = Join-Path $projectPath 'SpeechTrack_test_CrispASR_latest_only_cohere_v2.py'
$resourceFolders = @('models', 'frontend')
$pythonExe = Join-Path $projectPath 'SpeechTrack_Local.venv\Scripts\python.exe'

if (-not (Test-Path -LiteralPath $pythonExe -PathType Leaf)) {
    $pythonExe = (Get-Command python -CommandType Application -TotalCount 1).Source
}

if (-not (Test-Path -LiteralPath $entryScript -PathType Leaf)) {
    throw "Entry script not found: $entryScript"
}
foreach ($folder in $resourceFolders) {
    $source = Join-Path $projectPath $folder
    if (-not (Test-Path -LiteralPath $source -PathType Container)) {
        throw "Resource folder not found: $source"
    }
}

$llamaLib = & $pythonExe -c "from pathlib import Path; import importlib.util; s = importlib.util.find_spec('llama_cpp'); print(Path(s.origin).parent / 'lib' if s else '')"
if ($LASTEXITCODE -ne 0 -or -not $llamaLib) {
    throw "Could not locate llama_cpp using $pythonExe"
}
$llamaLib = $llamaLib.Trim()
if (-not (Test-Path -LiteralPath (Join-Path $llamaLib 'llama.dll') -PathType Leaf)) {
    throw "llama.dll not found in $llamaLib"
}

$distPath = [IO.Path]::GetFullPath((Join-Path $projectPath 'dist'))
$destinationPath = Join-Path $distPath $appName
$targetExe = Join-Path $destinationPath "$appName.exe"

$buildId = [guid]::NewGuid().ToString('N').Substring(0, 12)
$stagePath = [IO.Path]::GetFullPath((Join-Path $distPath ".pyi_$buildId"))
$stageDist = Join-Path $stagePath 'out'
$stagedApp = Join-Path $stageDist $appName
$envFile = Join-Path $projectPath '.env'

if (-not (Test-Path -LiteralPath $envFile -PathType Leaf)) {
    throw ".env file not found: $envFile"
}

# $pyiArgs = @(
#     '-D',
#     '-n', $appName,
#     '--clean',
#     '--noconfirm',
#     '--distpath', $stageDist,
#     '--workpath', (Join-Path $stagePath 'work'),
#     '--specpath', $stagePath,
#     '--collect-all', 'opencc',
#     '--hidden-import=opencc.clib.opencc_clib',
#     '--collect-all', 'transcribe_cpp_native',
#     '--copy-metadata', 'transcribe-cpp-native',
#     '--copy-metadata', 'transcribe-cpp',
#     '--hidden-import=model_worker',
#     '--noupx'
#     '--add-data ".env;."'
# )
$pyiArgs = @(
    '-D',
    '-n', $appName,
    '--clean',
    '--noconfirm',
    '--distpath', $stageDist,
    '--workpath', (Join-Path $stagePath 'work'),
    '--specpath', $stagePath,

    # OpenCC
    '--collect-all', 'opencc',
    '--hidden-import=opencc.clib.opencc_clib',

    # CrispASR（取代 transcribe.cpp）
    '--collect-all', 'crispasr',
    '--copy-metadata', 'crispasr',

    # Multiprocessing Worker
    '--hidden-import=model_worker',

    # 其他設定
    '--noupx',

    # .env
    '--add-data', "$envFile;."
)
foreach ($dll in Get-ChildItem -LiteralPath $llamaLib -File -Filter '*.dll') {
    $pyiArgs += @('--add-binary', "$($dll.FullName);llama_cpp/lib")
}
$pyiArgs += $entryScript

[void][IO.Directory]::CreateDirectory($stagePath)

try {
    # 1. 先在暫存區完成 PyInstaller 打包與資源複製
    $previousCache = $env:PYINSTALLER_CONFIG_DIR
    Push-Location -LiteralPath $projectPath
    try {
        $env:PYINSTALLER_CONFIG_DIR = Join-Path $stagePath 'cache'
        & $pythonExe -m PyInstaller @pyiArgs
        if ($LASTEXITCODE -ne 0) {
            throw "PyInstaller failed with exit code $LASTEXITCODE."
        }
    }
    finally {
        $env:PYINSTALLER_CONFIG_DIR = $previousCache
        Pop-Location
    }

    if (-not (Test-Path -LiteralPath (Join-Path $stagedApp "$appName.exe") -PathType Leaf)) {
        throw "PyInstaller finished without producing $appName.exe."
    }

    foreach ($folder in $resourceFolders) {
        Copy-Item -LiteralPath (Join-Path $projectPath $folder) -Destination $stagedApp -Recurse -Force
    }

    # 2. 結束所有從 dist\SpeechTrack_test 啟動的程序，避免 WinError 5 / 32 鎖定資料夾
    $normalizedDest = $destinationPath.TrimEnd('\') + '\'
    $lockingProcs = Get-CimInstance Win32_Process -ErrorAction SilentlyContinue | Where-Object {
        $_.ExecutablePath -and $_.ExecutablePath.StartsWith($normalizedDest, [System.StringComparison]::OrdinalIgnoreCase)
    }
    foreach ($proc in $lockingProcs) {
        Write-Host "Stopping running process: $($proc.Name) (PID: $($proc.ProcessId))"
        Stop-Process -Id $proc.ProcessId -Force -ErrorAction SilentlyContinue
    }
    if ($lockingProcs) {
        Start-Sleep -Milliseconds 500
    }

    # 3. 徹底刪除舊的 dist\SpeechTrack_test（先清除唯讀屬性並加入重試等待）
    if (Test-Path -LiteralPath $destinationPath) {
        Get-ChildItem -LiteralPath $destinationPath -Recurse -Force -ErrorAction SilentlyContinue | ForEach-Object {
            if ($_.Attributes -band [IO.FileAttributes]::ReadOnly) {
                $_.Attributes = $_.Attributes -band (-bnot [IO.FileAttributes]::ReadOnly)
            }
        }

        $deleted = $false
        for ($attempt = 1; $attempt -le 5; $attempt++) {
            try {
                Remove-Item -LiteralPath $destinationPath -Recurse -Force -ErrorAction Stop
                $deleted = $true
                break
            }
            catch {
                if ($attempt -eq 5) {
                    throw "無法刪除 $destinationPath，請確認檔案總管或終端機沒有停留在該資料夾內。原始錯誤：$($_.Exception.Message)"
                }
                Start-Sleep -Milliseconds 500
            }
        }
    }

    # 4. 將完整打包好的新資料夾移入 dist\SpeechTrack_test
    [IO.Directory]::Move($stagedApp, $destinationPath)

    Write-Host "Clean build ready: $targetExe"
}
finally {
    if (Test-Path -LiteralPath $stagePath) {
        Remove-Item -LiteralPath $stagePath -Recurse -Force -ErrorAction SilentlyContinue
    }
}