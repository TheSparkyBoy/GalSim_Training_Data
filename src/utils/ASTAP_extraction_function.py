"""
Portable ASTAP Star Extraction Module (No Plate Solve / User Zero-Point)
Invokes ASTAP via CLI subprocess to extract sources directly to .csv and returns
star records as a native Python list of dictionaries using a user-defined
magnitude zero-point offset.
"""

import os
import subprocess
import numpy as np
import pandas as pd


def extract_stars_to_array(
    image_path=None,
    fits_path=None,
    astap_exe=r"C:\Program Files\astap\astap.exe" if os.name == 'nt' else "/usr/bin/astap",
    zero_offset=20.0,
    extract_threshold=5,
    show_gui=False
):
    target_path = image_path if image_path is not None else fits_path
    if target_path is None:
        return {'success': False, 'error': "No image path provided to extract_stars_to_array.", 'star_records': []}

    norm_path = os.path.normpath(os.path.abspath(target_path))
    if not os.path.exists(norm_path):
        return {'success': False, 'error': f"Image file not found: {norm_path}", 'star_records': []}

    ext = os.path.splitext(norm_path)[1].lower()
    if ext not in ('.fits', '.fit', '.png'):
        return {'success': False, 'error': f"Unsupported image format '{ext}'. Supported formats: .fits, .fit, .png", 'star_records': []}

    if not os.path.exists(astap_exe):
        return {'success': False, 'error': f"ASTAP executable not found at: {astap_exe}", 'star_records': []}

    try:
        mag_zero = float(zero_offset)
    except (TypeError, ValueError):
        return {'success': False, 'error': f"Invalid zero_offset value: {zero_offset}", 'star_records': []}

    base_name = os.path.splitext(norm_path)[0]
    astap_csv_path = f"{base_name}.csv"

    if os.path.exists(astap_csv_path):
        try:
            os.remove(astap_csv_path)
        except OSError:
            pass

    cmd = [astap_exe, "-f", norm_path, "-extract2", str(extract_threshold)]

    startupinfo = None
    creationflags = 0
    if show_gui and os.name == 'nt':
        startupinfo = subprocess.STARTUPINFO()
        startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW
        startupinfo.wShowWindow = 1
    elif not show_gui and os.name == 'nt':
        creationflags = subprocess.CREATE_NO_WINDOW

    try:
        subprocess.run(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            timeout=40, text=True, creationflags=creationflags, startupinfo=startupinfo
        )
    except subprocess.TimeoutExpired:
        return {'success': False, 'error': "ASTAP execution timed out after 40 seconds.", 'star_records': []}
    except Exception as e:
        return {'success': False, 'error': f"ASTAP subprocess exception: {str(e)}", 'star_records': []}

    result = {
        'success': True,
        'zero_offset': mag_zero,
        'star_records': []
    }

    if os.path.exists(astap_csv_path):
        try:
            df_astap = pd.read_csv(astap_csv_path, sep=None, engine='python')
            star_records = []

            for rank, row in df_astap.iterrows():
                try:
                    cx = float(row.iloc[0])
                    cy = float(row.iloc[1])
                    s_flux = float(row.iloc[4]) if len(row) > 4 else 15.0

                    if s_flux > 0:
                        inst_mag = round(mag_zero - 2.5 * float(np.log10(s_flux)), 2)
                    else:
                        inst_mag = None

                    star_records.append({
                        'star_id': int(rank + 1),
                        'x_image': round(cx, 2),
                        'y_image': round(cy, 2),
                        'flux': s_flux,
                        'flux_mag': inst_mag,
                        'snr': 10.0,
                        'is_artifact': 0
                    })
                except Exception:
                    continue

            result['star_records'] = star_records

        except Exception as e:
            result['success'] = False
            result['error'] = f"Failed parsing ASTAP CSV: {e}"
        finally:
            if os.path.exists(astap_csv_path):
                try:
                    os.remove(astap_csv_path)
                except OSError:
                    pass
    else:
        result['success'] = False
        result['error'] = "ASTAP did not produce an extraction .csv output file."

    return result