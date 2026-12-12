# Run Visfly on Windows

Install 64-bit Python 3.13 and Git for Windows. Run the commands below in PowerShell from the repository root. The Python executable inside the virtual environment can be called directly.

```powershell
py -3.13 -m venv .venv
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install -r requirements.txt
& $python main.py --config config/dataset_demo.json
```

The smoke test writes a camera preview and recorded frames using bundled synthetic terrain. Run the automated tests with `& $python -m unittest discover -v`.

## Pune imagery and the camera demo

```powershell
New-Item -ItemType Directory -Force outputs/tools | Out-Null
git clone https://github.com/andolg/satellite-imagery-downloader.git outputs/tools/satellite-imagery-downloader
git -C outputs/tools/satellite-imagery-downloader checkout a77d0a17f23f32e5f2c0b5ca85378cd0353fbdbf
& $python -m pip install requests
& $python -m visfly fetch-map esri
& $python -m visfly demo --open
```

The demo prints paths to the MP4 and standalone 3D replay. `--open` looks for Chrome, Chromium, or Edge in common installation folders. Run `& $python -m visfly fetch-map google` as well for cross-provider benchmarks.

## Native ArduPlane SITL

Mission Control, `fly`, and `benchmark` use the Windows ArduPlane executable. Keep its matching Cygwin runtime DLLs beside it. The following commands use the current stable Windows build from the ArduPilot firmware server. [ArduPlane Windows firmware](https://firmware.ardupilot.org/Tools/MissionPlanner/sitl/PlaneStable/)

```powershell
& $python -m pip install -r requirements-sitl.txt

$firmware = "https://firmware.ardupilot.org/Tools/MissionPlanner/sitl/PlaneStable"
Invoke-WebRequest -UseBasicParsing "$firmware/ArduPlane.elf" -OutFile outputs/tools/arduplane.exe
$runtime = @(
    "cygwin1.dll", "cygstdc++-6.dll", "cyggcc_s-seh-1.dll", "cyggcc_s-1.dll",
    "cygiconv-2.dll", "cygintl-8.dll", "cygatomic-1.dll", "cyggomp-1.dll",
    "cygquadmath-0.dll", "cygssp-0.dll"
)
foreach ($dll in $runtime) {
    Invoke-WebRequest -UseBasicParsing "$firmware/$dll" -OutFile "outputs/tools/$dll"
}

& $python -m visfly fly --route straight --source gps
& $python -m visfly mission
```

Open the loopback address printed by Mission Control. Use **Stop simulation** to end a run, or press Ctrl+C in PowerShell to shut down Mission Control. See [flight paths and benchmarks](../README.md#flight-paths) for the other presets.

Pass `--binary C:/path/to/arduplane.exe` to use an existing Windows SITL executable. If a Windows flight exits during startup, check the run's `arduplane.log` and keep the executable and DLLs from the same firmware directory.

## WSL 2

You can also run the Linux setup in WSL 2. Install Ubuntu with `wsl --install -d Ubuntu` from an administrator PowerShell session, then use a checkout inside Ubuntu and follow the [Linux setup](../README.md#setup-on-a-fresh-linux-checkout). Run the entire SITL flight inside Ubuntu and open the Mission Control loopback address in your Windows browser. [Install WSL](https://learn.microsoft.com/windows/wsl/install) · [WSL localhost access](https://learn.microsoft.com/windows/wsl/networking)
