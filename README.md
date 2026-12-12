# Reading the Road: Recognizing Cone Patterns for Safer Self-Driving
## Project Overview
A small self-driving "brain" that drives a simulated car along a road, notices **traffic cones**, and decides what to do:

- cones only partly block the road → **drive around them**
- cones block one lane but another lane is open → **switch lanes**, then optionally come back
- cones block the **complete lane** → **stop safely**
- cones block the **whole road** (complete road closure) → **turn around (U-turn)** and drive back

Everything runs through Python + CARLA integration. 
A second mode, **offline mode**, runs the same logic on a simple built-in car model, so you can try the project **without installing CARLA at all**.

## Requirements/Dependencies


| Item | Version | Needed for |
|---|---|---|
| **Python** | 3.10 or newer (our setup: 3.10.11) | everything |
| **numpy, matplotlib, pyyaml, shapely, casadi** | installed automatically by step 3 below | everything |
| **pytest** | installed with the `[dev]` option | running the tests |
| **Pillow** | `pip install pillow` | **CARLA mode** (the camera module imports it) and the camera/LiDAR tools |
| **CARLA server + matching Python client** | server and client must be the **same version** (the author's venv has client `carla 0.10.0`) | CARLA mode only |

- <i> If you are new to CARLA, you can get the `.whl` once you install CARLA and run it in your system. A runtime folder will appear in your `C:\` and you can navigate through that older to get the `.whl`. <br>Usual path: `"C:\Carla-0.10.0-Win64-Shipping\PythonAPI\carla\dist\carla-0.10.0-cp310-cp310-win_amd64.whl"`. </i> <br>
- <i> Never install `carla` from PyPI for this project. Use the `.whl` file that ships **inside your CARLA server package** (`PythonAPI\carla\dist`). Versions 0.9.x, 0.10.x and 1.0 are not interchangeable. </i>

## Getting Started

<i>Please run the commands from the **project root**, the folder that contains `scripts`, `src`, `scenarios` and `configs`.</i>

### Part A: Try it offline (no CARLA needed)

#### Step 1: Get the code and open a terminal in it

```powershell
cd path\to\selfDriveProject
```

#### Step 2: Create a virtual environment (recommended)

A virtual environment keeps this project's packages separate from the rest of your computer.

**Windows (PowerShell)**
```powershell
py -3.10 -m venv carla-env
.\carla-env\Scripts\Activate.ps1
```
If PowerShell refuses to run the activation script, run this once and try again:
`Set-ExecutionPolicy -Scope Process RemoteSigned`

**macOS / Linux**
```bash
python3 -m venv carla-env
source carla-env/bin/activate
```

You know it worked when your prompt starts with `(carla-env)`.

#### Step 3: Install the project

```bash
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
python -m pip install pillow
```

The `-e` ("editable") install is what makes `import cone_navigation` work from the scripts. Skipping it is the most common cause of `ModuleNotFoundError: No module named 'cone_navigation'` (see [Troubleshooting](#troubleshooting)).

#### Step 4: Check that everything is installed

```bash
python -m pytest -q
```

All tests should pass. They run offline and do not need CARLA.

#### Step 5: Run your first scenario

```bash
python scripts/run_episode.py scenarios/full_closure.yaml --offline
```

You should see something like `[episode] RESULT: PASS (STOPPED, expected STOPPED)`: the car drove towards a full barrier and stopped before it. A new folder appears in `outputs/` with a picture (`episode.png`); open it.

#### Step 6: Try the U-turn

```bash
python scripts/run_episode.py scenarios/full_closure_uturn.yaml --offline
```

The planning step takes a few seconds, and the whole run takes roughly a minute of CPU time. The log shows each phase of the manoeuvre, and `episode.png` shows the path.

Below is what would happen in CARLA. Click on the image to view the video.

[![U-turn demo in CARLA](https://img.youtube.com/vi/HubRYfnEMi4/hqdefault.jpg)](https://www.youtube.com/watch?v=HubRYfnEMi4)

### Part B: Run in the CARLA simulator

Parts B and C need a GPU, Windows or Linux, and CARLA 0.10.0. Finish Part A first.

#### Step 7: Install and start CARLA

1. Download **CARLA 0.10.0** and unzip it (for example to `C:\Carla-0.10.0-Win64-Shipping`).
2. Install the matching Python client into your virtual environment:
   ```powershell
   python -m pip install "C:\Carla-0.10.0-Win64-Shipping\PythonAPI\carla\dist\carla-0.10.0-cp310-cp310-win_amd64.whl"
   ```
3. Start the server in a **separate terminal** and leave it running. Wait until it has fully loaded:
   ```powershell
   C:\Carla-0.10.0-Win64-Shipping\CarlaUnreal.exe -quality-level=Low
   ```
   Add `-RenderOffScreen` if you don't want a window.

#### Step 8: Drive with the true cone positions

Back in your project terminal (with `(carla-env)` active):

```bash
python scripts/run_episode.py scenarios/partial_obstruction.yaml
python scripts/run_episode.py scenarios/tapered_diversion.yaml
python scripts/run_episode.py scenarios/full_closure.yaml
python scripts/run_episode.py scenarios/full_closure_uturn.yaml
```

The planner uses the exact cone positions from CARLA here. Add `--realtime` to watch at normal speed.

### Part C: Drive with camera + LiDAR cone detection

#### Step 9: Install the detection packages (once)

For a GPU, install the CUDA build of PyTorch first ([pytorch.org](https://pytorch.org/get-started/locally/)), then:

```bash
python -m pip install -e ".[perception]"
```

The trained YOLO weights are included in `models/cone_yolo.pt`.

#### Step 10: Run with detected cones

```bash
python scripts/run_episode.py scenarios/partial_obstruction.yaml --cone-source verified
python scripts/run_episode.py scenarios/tapered_diversion.yaml --cone-source verified
python scripts/run_episode.py scenarios/full_closure_uturn.yaml --cone-source verified
```

The car now only reacts to cones that both the camera and the LiDAR have confirmed. A second window shows the detections. Add `--no-window` to hide it.

Below is what would happen in CARLA for the tapered division example. Click on the image to view the video.

[![Tapered division demo in CARLA](https://img.youtube.com/vi/FA-weEO3_Sc/hqdefault.jpg)](https://www.youtube.com/watch?v=FA-weEO3_Sc)

Below is what would happen in CARLA for the full closure U-turn example. Click on the image to view the video.

[![Tapered division demo in CARLA](https://img.youtube.com/vi/nmVqgCji1Es/hqdefault.jpg)](https://www.youtube.com/watch?v=nmVqgCji1Es)

## Results

Every run, offline or CARLA, creates a folder in `outputs/` containing:

- `episode.png`: the path the car took
- `summary.json`: all metrics for the run
- `timeseries.csv`: one row per simulation step

Runs from Step 10 also save `verified_cone_map.json` and two `cone_verification_*.csv` files.

### Reproducing the paper's results

The paper's integrated navigation table comes from the first two commands in Step 10. Read these fields from each run's `summary.json`:

| Paper metric | `summary.json` field |
|---|---|
| Outcome | `outcome` |
| RMS tracking error | `cross_track_rms_m` |
| Min. cone clearance | `min_true_clearance_m` |
| Verification precision / recall | `cone_verification.eval_precision` / `eval_recall` |
| Actual cones matched | `cone_verification.final_map_matched` / `final_map_true_cones` |
| Mean matched-cone error | `cone_verification.final_map_pos_err_mean_m` |
| Mean planner / MPC / YOLO time | `plan_ms_mean` / `mpc_ms_mean` / `cone_verification.yolo_ms_mean` |

Expect close but not identical numbers. Detection runs as fast as your GPU allows, so the detection and timing results vary between computers and between runs.

## Troubleshooting

- **`ModuleNotFoundError: No module named 'cone_navigation'`**: run Step 3 again from the project root.
- **`Cannot reach a CARLA server`**: start `CarlaUnreal.exe` (Step 7) and wait until it has fully loaded.
- **`client X != server Y`**: install the `.whl` from your own CARLA folder (Step 7).
- **The simulator seems frozen after a crash**: run any script once (it resets the simulator), or restart `CarlaUnreal.exe`.
