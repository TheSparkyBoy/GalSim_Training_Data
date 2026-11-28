# GalSim_Training_Data
This repository contains a high-performance, multi-core astrophotography simulation pipeline. It uses European Space Agency (ESA) Gaia DR3 data to synthesize mathematically perfect starfields tailored to specific optical hardware (e.g., ASI294MM sensor, 200mm lens).

🛠️ Installation & Setup
This project requires a Conda environment (Miniforge/Miniconda) to properly handle the complex C++ astronomical dependencies required by GalSim.

Step 1: Create a Dedicated Environment
It is highly recommended to isolate these packages to prevent dependency conflicts.

# Install conda for linux x86
```
wget https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
bash Miniforge3-Linux-x86_64.sh
```

# Accept Terms of Service
This step can be skipped if it doesn't go through, otherwise try using AI if the conda environment can't be created successfuly.
```
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r
```
# Create a new environment named 'galsim_env' running Python 3.10
```
conda create -n galsim_env -c conda-forge python=3.10 galsim astropy astroquery pandas matplotlib numpy -y
```
# Activate the environment
```
conda activate galsim_env
```
Step 2: Install Required Packages
Run the following command to install the entire pipeline in one go from the conda-forge channel. This ensures all C++ binaries are correctly compiled for the Raspberry Pi's ARM architecture.

# Building Star Catalog
Bash
```
 python src/utils/cache_manager.py
```
# Running V3 Star Generator
```
python run_pipeline.py
```
To change the camera specification or catalog number, open config.py and adjust there. Make sure to save the config.py before running run_pipeline.py again.

# Using the csv_comparer.py
This is a CSV comparer tool to check if all the stars in a given CSV file exist in a star catalog file.
Make sure to install PyQt5, this is meant to be run on any machine, however windows is recommended for now.
```
pip install PyQt5 pandas
python catalog_validator_gui.py
```

Technical Specs of Hardware Simulated:
Sensor: ZWO ASI585MM Pro - https://www.zwoastro.com/product/asi585mc-mm-pro/
![alt text](image-1.png)
Lens: ZWO FF65 APO - https://www.zwoastro.com/product/zwo-ff65-apo/
![alt text](image.png)

# For devs
Install pyinstaller.
```
pip install pyinstaller
```
Compile executable by:
```
pyinstaller --name "ERAU_Catalog_Validator" --onefile --windowed catalog_validator.py
```
Compile executable for fits extractor.
```
pyinstaller --name "Fits Extractor" --onefile --windowed fits_extractor_gui.py
```
Compile star RA and DEC extractor
```
pyinstaller --name "Build Massive Star Ledge" --onefile --windowed build_massive_star_ledger.py
```

# Portable ASTAP Star Extraction Module

A lightweight Python module and GUI pipeline that invokes the external ASTAP command-line interface (`-extract2`) to extract detected star centroids and fluxes without plate-solving or RA/Dec catalog matching. It calculates star magnitudes using a user-defined photometric `zero_offset`, cleans up temporary ASTAP sidecar CSV files, and supports parallel multi-core batch processing across all available CPU cores.

---

## Features

* **Extraction-Only Mode (`-extract2`):** Detects star centroids (`x_image`, `y_image`) and raw fluxes without requiring astrometric plate-solving or star catalog databases.
* **User-Defined Zero-Point Offset:** Computes magnitudes directly using a configurable `zero_offset`:
  $$\text{mag} = \text{zero\_offset} - 2.5 \times \log_{10}(\text{flux})$$
* **In-Memory Return:** Returns structured Python dictionaries (`star_records`) directly to the calling program.
* **Multi-Core Batch Processing:** Scales across all available CPU cores (`os.cpu_count()`) using `concurrent.futures.ProcessPoolExecutor` with live per-image status updates in the PyQt5 GUI.

---

## Prerequisites

1. **ASTAP Binary:** Install ASTAP on your system:
   * **Windows:** `C:\Program Files\astap\astap.exe`
   * **Linux:** `/usr/bin/astap`
   > **Note:** Star databases (e.g., D50, D80, H18) are **not** required when running `-extract2` source extraction alone.
2. **Python 3.8+ & Dependencies:**
   ```bash
   pip install numpy pandas astropy PyQt5 opencv-python
   ```

---

## Repository Structure

```text
├── ASTAP_extraction_function.py   # Core CLI wrapper for ASTAP -extract2 star extraction
├── test_astap_extractor_4.py      # Multi-core PyQt5 GUI extractor & manifest builder
└── README.md
```

### Dataset Directory Layout

When running the GUI batch extractor on a target dataset directory (`<target_dir>`), input captures are read from `<target_dir>/fits` (if populated) or directly from `<target_dir>`, and outputs are written to:

```text
<target_dir>/
├── *.fits / *.fit / *.png         # Input image captures (or inside <target_dir>/fits/)
├── csv/                           # Per-image extracted star tables (<image_id>.csv)
├── png/                           # Annotated verification images (<image_id>.png)
└── dataset_manifest.csv           # Global summary manifest across all processed frames
```

---

## Quick Start: Single-Image Extraction

```python
from ASTAP_extraction_function import extract_stars_to_array

result = extract_stars_to_array(
    image_path="capture_001.fits",
    astap_exe=r"C:\Program Files\astap\astap.exe",
    zero_offset=20.0,
    extract_threshold=5,
    show_gui=False,
)

if result["success"]:
    print(f"Extracted {len(result['star_records'])} stars")
    for star in result["star_records"][:5]:
        print(star)
else:
    print("Extraction failed:", result.get("error"))
```

### Returned Data Structure

```python
{
    "success": True,
    "zero_offset": 20.0,
    "star_records": [
        {
            "star_id": 1,
            "x_image": 1024.45,
            "y_image": 512.18,
            "flux": 14520.0,
            "flux_mag": 9.59,
            "snr": 10.0,
            "is_artifact": 0
        }
    ]
}
```

---

## Parallel / Multi-Core Execution

Because each ASTAP subprocess invocation writes its own temporary `<base_name>.csv` next to the input image and cleans it up upon completion, multiple frames can be processed simultaneously across all available CPU cores.

```python
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from ASTAP_extraction_function import extract_stars_to_array


def _extract_worker(task):
    filepath, astap_exe, zero_offset = task
    res = extract_stars_to_array(
        image_path=filepath,
        astap_exe=astap_exe,
        zero_offset=zero_offset,
        show_gui=False,
    )
    return filepath, res


if __name__ == "__main__":
    image_files = ["frame_001.fits", "frame_002.fits", "frame_003.fits"]
    astap_bin = r"C:\Program Files\astap\astap.exe"
    zero_offset = 20.0
    max_workers = os.cpu_count() or 1

    tasks = [(fp, astap_bin, zero_offset) for fp in image_files]

    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(_extract_worker, t) for t in tasks]
        for fut in as_completed(futures):
            filepath, res = fut.result()
            print(f"{filepath}: success={res['success']}, stars={len(res['star_records'])}")
```

---

## Running the Multi-Core GUI

```bash
python test_astap_extractor_4.py
```

1. Select your **Target Dataset Directory** containing `.fits`, `.fit`, or `.png` files.
2. Verify the path to the **ASTAP Executable**.
3. Set your **Manual Zero Offset** (in magnitudes).
4. Click **Execute Multi-Core Extraction** to process all frames in parallel and monitor per-image extraction status in real time.

---

## Operational Best Practices

* **Disable GUI popups during parallel runs:** Always keep `show_gui=False` (or uncheck **Show ASTAP Window** in the GUI) when using `ProcessPoolExecutor` so dozens of ASTAP windows do not spawn simultaneously.
* **Use local storage (not cloud-only placeholders):** If your dataset resides in OneDrive or another cloud-synced folder, ensure files are downloaded locally (**"Always keep on this device"**) before running multi-core extraction.
* **Windows multiprocessing requirement:** Always define worker functions at the top level of your module and guard entry points with `if __name__ == "__main__":`.