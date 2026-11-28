# fits_extractor_gui.py
# Production Star Extractor & Universal Manifest Builder [V8.2 MULTI-CORE / MANUAL ZERO-POINT]

import sys
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
import pandas as pd
import numpy as np
from astropy.io import fits
import cv2

from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QLabel, QLineEdit, QFileDialog, QTableWidget,
    QTableWidgetItem, QHeaderView, QMessageBox, QGroupBox, QGridLayout,
    QStyleFactory, QCheckBox, QProgressBar, QTextEdit, QSplitter, QDoubleSpinBox
)
from PyQt5.QtGui import QColor, QFont, QTextCursor
from PyQt5.QtCore import Qt, QSettings

from ASTAP_extraction_function import extract_stars_to_array


def _save_annotated_png_worker(img_float, star_records, output_path, bg_mean, bg_std):
    try:
        vmin = bg_mean - (1.0 * bg_std)
        vmax = bg_mean + (10.0 * bg_std) if bg_std > 0 else np.max(img_float)
        if vmax <= vmin:
            vmax = vmin + 1.0

        img_norm = np.clip((img_float - vmin) / (vmax - vmin), 0.0, 1.0)
        img_uint8 = (img_norm * 255.0).astype(np.uint8)
        img_bgr = cv2.cvtColor(img_uint8, cv2.COLOR_GRAY2BGR)

        for s in star_records:
            cv2.circle(
                img_bgr,
                (int(round(s['x_image'])), int(round(s['y_image']))),
                radius=12,
                color=(0, 0, 255),
                thickness=2,
                lineType=cv2.LINE_AA
            )

        cv2.imwrite(output_path, img_bgr)
        return None
    except Exception as e:
        return f"Failed writing verification PNG: {e}"


def _process_single_frame_worker(task):
    """Worker function executed in a separate process for multi-core extraction."""
    (
        row_idx,
        filename,
        filepath,
        csv_dir,
        png_dir,
        dataset_group,
        astap_bin,
        zero_offset_val,
        default_focal_len,
        show_astap_gui
    ) = task

    img_id = os.path.splitext(filename)[0]
    ext = os.path.splitext(filename)[1].lower()

    try:
        img_data = None
        focal_val = default_focal_len
        exp_val = 30.0

        if ext in ('.fits', '.fit'):
            with fits.open(filepath, mode='readonly') as hdul:
                header = hdul[0].header
                img_data = hdul[0].data if len(hdul) > 0 else None

                focal_raw = header.get('FOCALLEN') or header.get('FOCLEN')
                try:
                    focal_val = float(focal_raw) if focal_raw is not None else default_focal_len
                except (TypeError, ValueError):
                    focal_val = default_focal_len
                if focal_val <= 0:
                    focal_val = default_focal_len

                exp_raw = header.get('EXPTIME')
                try:
                    exp_val = float(exp_raw) if exp_raw is not None else 30.0
                except (TypeError, ValueError):
                    exp_val = 30.0
        else:
            img_gray = cv2.imread(filepath, cv2.IMREAD_GRAYSCALE)
            if img_gray is not None:
                img_data = img_gray.astype(np.float32)

        bg_mean = float(np.median(img_data)) if img_data is not None else 0.0
        bg_std = float(np.std(img_data)) if img_data is not None else 1.0

        astap_res = extract_stars_to_array(
            image_path=filepath,
            astap_exe=astap_bin,
            zero_offset=zero_offset_val,
            show_gui=show_astap_gui
        )

        star_records = astap_res.get('star_records', [])
        extracted_ok = bool(astap_res.get('success'))
        status_str = "Extracted" if extracted_ok else "Extract Failed"

        med_snr = 10.0 if star_records else 0.0
        mags = [s['flux_mag'] for s in star_records if s.get('flux_mag') is not None]
        mean_mag_str = f"{np.mean(mags):.2f}" if mags else "NA"

        if star_records:
            formatted_records = [
                {
                    'star_id': s['star_id'],
                    'x_image': s['x_image'],
                    'y_image': s['y_image'],
                    'flux': s.get('flux'),
                    'flux_mag': s['flux_mag'],
                    'zero_offset': zero_offset_val,
                    'focal_length': focal_val,
                    'exposure_time': exp_val,
                    'snr': s['snr'],
                    'is_artifact': s['is_artifact'],
                }
                for s in star_records
            ]
            pd.DataFrame(formatted_records).to_csv(os.path.join(csv_dir, f"{img_id}.csv"), index=False)

        png_warn = None
        if img_data is not None:
            png_warn = _save_annotated_png_worker(
                img_data.astype(np.float32),
                star_records,
                os.path.join(png_dir, f"{img_id}.png"),
                bg_mean,
                bg_std
            )

        manifest_row = {
            'image_id': str(img_id),
            'dataset_group': dataset_group,
            'zero_offset': str(zero_offset_val),
            'focal_length_mm': str(focal_val),
            'exposure_time_s': str(exp_val),
            'total_stars': str(len(star_records)),
            'median_image_snr': str(med_snr),
            'bg_mean_e': str(bg_mean),
            'bg_std_e': str(bg_std),
            'mean_mag': mean_mag_str,
            'distorted_stars': 'NA', 'dropped_stars': 'NA', 'false_stars': 'NA', 'smear_px': 'NA',
            'anom_lens_on': False, 'anom_false_on': False, 'anom_drop_on': False,
            'anom_pos_on': False, 'anom_mag_on': False, 'anom_smear_on': False
        }

        table_cells = [
            manifest_row['image_id'],
            manifest_row['dataset_group'],
            manifest_row['zero_offset'],
            manifest_row['focal_length_mm'],
            manifest_row['exposure_time_s'],
            manifest_row['total_stars'],
            manifest_row['median_image_snr'],
            f"{bg_mean:.2f}",
            f"{bg_std:.2f}",
            manifest_row['mean_mag'],
            status_str
        ]

        return {
            'row_idx': row_idx,
            'filename': filename,
            'ok': extracted_ok,
            'status_str': status_str,
            'star_count': len(star_records),
            'error_msg': astap_res.get('error') if not extracted_ok else None,
            'png_warn': png_warn,
            'manifest_row': manifest_row,
            'table_cells': table_cells
        }

    except Exception as e:
        return {
            'row_idx': row_idx,
            'filename': filename,
            'ok': False,
            'status_str': "Error",
            'star_count': 0,
            'error_msg': str(e),
            'png_warn': None,
            'manifest_row': None,
            'table_cells': None
        }


class AstapFUSExtractor(QMainWindow):
    def __init__(self):
        super().__init__()
        self.cpu_count = os.cpu_count() or 1
        self.setWindowTitle(
            f"Aerospace ASTAP Live Extractor & Telemetry Builder [V8.2 MULTI-CORE ({self.cpu_count} Cores)]"
        )
        self.setGeometry(60, 40, 1420, 960)
        self.settings = QSettings("Aerospace", "ASTAPExtractor")

        self.telemetry_data = []
        self.init_ui()

    def init_ui(self):
        file_group = QGroupBox("1. Hardware Sensor, ASTAP & Photometric Zero-Point Configuration")
        file_layout = QGridLayout()

        self.dir_input = QLineEdit()
        self.dir_input.setPlaceholderText("Select target dataset folder containing captures (.fits/.fit/.png)...")
        last_dir = self.settings.value("last_fits_dir", "")
        if last_dir and os.path.exists(last_dir):
            self.dir_input.setText(last_dir)
        dir_btn = QPushButton("Browse Folder")
        dir_btn.clicked.connect(self.browse_directory)

        default_astap = self.settings.value("last_astap_path", "")
        if not default_astap or not os.path.exists(default_astap):
            default_astap = r"C:\Program Files\astap\astap.exe" if os.name == 'nt' else "/usr/bin/astap"

        self.astap_input = QLineEdit()
        self.astap_input.setText(default_astap)
        self.astap_input.textChanged.connect(self._save_astap_path)
        astap_btn = QPushButton("Browse ASTAP")
        astap_btn.clicked.connect(self.browse_astap)

        self.out_input = QLineEdit()
        self.out_input.setText("dataset_manifest.csv")
        self.out_input.textChanged.connect(self._check_ready_state)

        self.spin_zero_offset = QDoubleSpinBox()
        self.spin_zero_offset.setRange(-20.0, 60.0)
        self.spin_zero_offset.setDecimals(3)
        self.spin_zero_offset.setSingleStep(0.1)
        self.spin_zero_offset.setValue(float(self.settings.value("last_zero_offset", 20.0)))
        self.spin_zero_offset.setSuffix(" mag")
        self.spin_zero_offset.valueChanged.connect(self._save_zero_offset)

        self.spin_pixel_size = QDoubleSpinBox()
        self.spin_pixel_size.setRange(0.5, 20.0)
        self.spin_pixel_size.setValue(float(self.settings.value("last_pixel_size", 2.9)))
        self.spin_pixel_size.setSingleStep(0.1)
        self.spin_pixel_size.setSuffix(" µm")
        self.spin_pixel_size.valueChanged.connect(self._update_sensor_settings)

        self.spin_focal_len = QDoubleSpinBox()
        self.spin_focal_len.setRange(10.0, 5000.0)
        self.spin_focal_len.setValue(float(self.settings.value("last_focal_len", 416.0)))
        self.spin_focal_len.setSingleStep(10.0)
        self.spin_focal_len.setSuffix(" mm")
        self.spin_focal_len.valueChanged.connect(self._update_sensor_settings)

        self.lbl_mag_formula = QLabel(
            f"Magnitude Formula: <b>mag = ZeroOffset − 2.5 × log10(flux)</b> | "
            f"Worker Pool: <b>{self.cpu_count} CPU Cores (Max Available)</b>"
        )
        self.lbl_mag_formula.setStyleSheet("color: #0277BD; font-weight: bold;")

        opt_layout = QHBoxLayout()
        self.chk_show_astap_gui = QCheckBox("Show ASTAP Window")
        self.chk_show_astap_gui.setChecked(False)
        self.chk_show_astap_gui.setStyleSheet("font-weight: bold; color: #D81B60;")
        opt_layout.addWidget(self.chk_show_astap_gui)
        opt_layout.addStretch()

        file_layout.addWidget(QLabel("Target Dataset Directory:"), 0, 0)
        file_layout.addWidget(self.dir_input, 0, 1, 1, 2)
        file_layout.addWidget(dir_btn, 0, 3)

        file_layout.addWidget(QLabel("ASTAP Executable:"), 1, 0)
        file_layout.addWidget(self.astap_input, 1, 1, 1, 2)
        file_layout.addWidget(astap_btn, 1, 3)

        file_layout.addWidget(QLabel("Manifest CSV Name:"), 2, 0)
        file_layout.addWidget(self.out_input, 2, 1)
        file_layout.addWidget(QLabel("Manual Zero Offset:"), 2, 2)
        file_layout.addWidget(self.spin_zero_offset, 2, 3)

        file_layout.addWidget(QLabel("Sensor Pixel Size:"), 3, 0)
        file_layout.addWidget(self.spin_pixel_size, 3, 1)
        file_layout.addWidget(QLabel("Preset Focal Length:"), 3, 2)
        file_layout.addWidget(self.spin_focal_len, 3, 3)

        file_layout.addWidget(self.lbl_mag_formula, 4, 0, 1, 4)
        file_layout.addLayout(opt_layout, 5, 0, 1, 4)
        file_group.setLayout(file_layout)

        exec_layout = QHBoxLayout()
        self.run_btn = QPushButton(f"Execute Multi-Core Extraction ({self.cpu_count} Cores)")
        self.run_btn.setFixedHeight(42)
        self.run_btn.setStyleSheet("background-color: #0277BD; color: white; font-weight: bold; font-size: 14px;")
        self.run_btn.clicked.connect(self.run_extraction)
        self.run_btn.setEnabled(bool(last_dir and os.path.exists(last_dir)))

        clear_log_btn = QPushButton("Clear Console")
        clear_log_btn.setFixedHeight(42)
        clear_log_btn.clicked.connect(lambda: self.log_console.clear())

        exec_layout.addWidget(self.run_btn, 4)
        exec_layout.addWidget(clear_log_btn, 1)

        kpi_layout = QHBoxLayout()
        self.lbl_found = self._create_kpi_card("Dataset Captures", "0", "#1565C0")
        self.lbl_success = self._create_kpi_card("Extracted Frames", "0", "#2E7D32")
        self.lbl_failed = self._create_kpi_card("Extraction Failures", "0", "#C62828")
        self.lbl_zp = self._create_kpi_card("Zero Offset", f"{self.spin_zero_offset.value():.3f}", "#6A1B9A")

        kpi_layout.addWidget(self.lbl_found)
        kpi_layout.addWidget(self.lbl_success)
        kpi_layout.addWidget(self.lbl_failed)
        kpi_layout.addWidget(self.lbl_zp)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setFixedHeight(22)
        self.progress_bar.setStyleSheet("""
            QProgressBar {
                border: 1px solid #ccc;
                border-radius: 4px;
                text-align: center;
                background-color: #f5f5f5;
                font-weight: bold;
            }
            QProgressBar::chunk {
                background-color: #0277BD;
            }
        """)

        splitter = QSplitter(Qt.Vertical)

        table_container = QWidget()
        table_layout = QVBoxLayout(table_container)
        table_layout.setContentsMargins(0, 0, 0, 0)
        table_layout.addWidget(QLabel("<b>Universal Mission Manifest & Per-Image Extraction Status:</b>"))

        self.table = QTableWidget()
        self.table.setColumnCount(11)
        self.table.setHorizontalHeaderLabels([
            "Image ID", "Dataset Group", "Zero Offset", "Focal (mm)",
            "Exp (s)", "Total Stars", "Med SNR", "BG Mean (e⁻)",
            "Noise Floor (e⁻)", "Mean Mag", "Status"
        ])
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.Stretch)
        header.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        header.setSectionResizeMode(10, QHeaderView.ResizeToContents)
        table_layout.addWidget(self.table)

        console_container = QWidget()
        console_layout = QVBoxLayout(console_container)
        console_layout.setContentsMargins(0, 0, 0, 0)
        console_layout.addWidget(QLabel("<b>Live Multi-Core Extraction Stream:</b>"))

        self.log_console = QTextEdit()
        self.log_console.setReadOnly(True)
        self.log_console.setFont(QFont("Consolas", 10))
        self.log_console.setStyleSheet("""
            QTextEdit {
                background-color: #121212;
                color: #ECEFF1;
                border: 1px solid #37474F;
                border-radius: 4px;
                padding: 6px;
            }
        """)
        console_layout.addWidget(self.log_console)

        splitter.addWidget(table_container)
        splitter.addWidget(console_container)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)

        main_layout = QVBoxLayout()
        main_layout.addWidget(file_group)
        main_layout.addLayout(exec_layout)
        main_layout.addWidget(self.progress_bar)
        main_layout.addLayout(kpi_layout)
        main_layout.addWidget(splitter)

        central_widget = QWidget()
        central_widget.setLayout(main_layout)
        self.setCentralWidget(central_widget)

    def _create_kpi_card(self, title, val, color):
        lbl = QLabel(f"<div style='text-align: center;'><small>{title}</small><br><b style='font-size: 18px; color: {color};'>{val}</b></div>")
        lbl.setFrameStyle(QLabel.StyledPanel | QLabel.Raised)
        lbl.setStyleSheet("background-color: #f8f9fa; padding: 6px; border-radius: 4px; border: 1px solid #ddd;")
        return lbl

    def _update_sensor_settings(self):
        self.settings.setValue("last_pixel_size", self.spin_pixel_size.value())
        self.settings.setValue("last_focal_len", self.spin_focal_len.value())

    def _save_zero_offset(self, val):
        self.settings.setValue("last_zero_offset", val)
        self.lbl_zp.setText(self._create_kpi_card("Zero Offset", f"{val:.3f}", "#6A1B9A").text())

    def _save_astap_path(self, text):
        astap_bin = text.strip()
        if astap_bin:
            self.settings.setValue("last_astap_path", astap_bin)
        self._check_ready_state()

    def log_debug(self, message, level="INFO"):
        timestamp = datetime.now().strftime("%H:%M:%S.%f")[:-3]
        color_map = {
            "INFO": "#29B6F6", "SUCCESS": "#66BB6A", "WARN": "#FFA726",
            "ERROR": "#EF5350", "ASTAP": "#AB47BC", "CMD": "#90A4AE"
        }
        color = color_map.get(level, "#ECEFF1")
        html_msg = f"<span style='color: #78909C;'>[{timestamp}]</span> <b style='color: {color};'>[{level}]</b> {message}"
        self.log_console.append(html_msg)
        self.log_console.moveCursor(QTextCursor.End)
        QApplication.processEvents()

    def browse_directory(self):
        last_dir = self.dir_input.text().strip() or self.settings.value("last_fits_dir", os.path.expanduser("~"))
        directory = QFileDialog.getExistingDirectory(self, "Select Target Dataset Directory", last_dir)
        if directory:
            self.dir_input.setText(directory)
            self.settings.setValue("last_fits_dir", directory)
            self._check_ready_state()

    def browse_astap(self):
        last_astap = self.astap_input.text().strip() or self.settings.value("last_astap_path", os.path.expanduser("~"))
        exe_filter = "Executables (*.exe)" if os.name == 'nt' else "Executables (*)"
        filename, _ = QFileDialog.getOpenFileName(self, "Select ASTAP Executable", last_astap, exe_filter)
        if filename:
            self.astap_input.setText(filename)
            self.settings.setValue("last_astap_path", filename)
            self._check_ready_state()

    def _check_ready_state(self):
        has_dir = bool(self.dir_input.text().strip())
        has_out = bool(self.out_input.text().strip())
        has_astap = bool(self.astap_input.text().strip())
        if has_dir and has_out and has_astap:
            self.run_btn.setEnabled(True)

    def _set_row_status(self, row_idx, status_text, bg_color, cells=None):
        if cells:
            for c_idx, val_str in enumerate(cells):
                itm = self.table.item(row_idx, c_idx)
                if itm is None:
                    itm = QTableWidgetItem(val_str)
                    itm.setTextAlignment(Qt.AlignCenter)
                    self.table.setItem(row_idx, c_idx, itm)
                else:
                    itm.setText(val_str)
                itm.setBackground(bg_color)
        else:
            status_itm = self.table.item(row_idx, 10)
            if status_itm is None:
                status_itm = QTableWidgetItem(status_text)
                status_itm.setTextAlignment(Qt.AlignCenter)
                self.table.setItem(row_idx, 10, status_itm)
            else:
                status_itm.setText(status_text)
            for c_idx in range(self.table.columnCount()):
                itm = self.table.item(row_idx, c_idx)
                if itm is not None:
                    itm.setBackground(bg_color)

    def run_extraction(self):
        target_dir = os.path.normpath(os.path.abspath(self.dir_input.text().strip()))
        output_csv_name = self.out_input.text().strip()
        astap_bin = os.path.normpath(os.path.abspath(self.astap_input.text().strip()))
        show_astap_gui = self.chk_show_astap_gui.isChecked()
        zero_offset_val = float(self.spin_zero_offset.value())
        default_focal_len = float(self.spin_focal_len.value())

        if not os.path.exists(target_dir):
            QMessageBox.critical(self, "Directory Error", "Target dataset directory does not exist.")
            return

        if not os.path.exists(astap_bin):
            QMessageBox.critical(self, "ASTAP Error", f"ASTAP binary not found at:\n{astap_bin}")
            return

        workers = min(self.cpu_count, 64)
        self.run_btn.setText(f"Running Multi-Core Extraction ({workers} Workers)...")
        self.run_btn.setEnabled(False)
        self.log_console.clear()
        self.log_debug(
            f"Initiating Multi-Core Extraction on <b>{workers} CPU cores</b> "
            f"with manual zero_offset=<b>{zero_offset_val:.3f}</b>...",
            "INFO"
        )

        try:
            # Maintain folder structure: <target_dir>/fits if populated, else <target_dir>; outputs in /csv, /png, and manifest in <target_dir>
            fits_dir = os.path.join(target_dir, "fits")
            csv_dir = os.path.join(target_dir, "csv")
            png_dir = os.path.join(target_dir, "png")

            os.makedirs(csv_dir, exist_ok=True)
            os.makedirs(png_dir, exist_ok=True)

            exts = ('.fits', '.fit', '.png')
            scan_dir = (
                fits_dir
                if (os.path.isdir(fits_dir) and any(f.lower().endswith(exts) for f in os.listdir(fits_dir)))
                else target_dir
            )
            active_files = sorted([f for f in os.listdir(scan_dir) if f.lower().endswith(exts)])

            if not active_files:
                QMessageBox.information(
                    self, "No Files",
                    f"No supported captures (.fits, .fit, .png) found in:\n{scan_dir}"
                )
                return

            total_files = len(active_files)
            dataset_group = os.path.basename(target_dir)
            self.telemetry_data = [None] * total_files
            self.table.setRowCount(0)
            self.lbl_found.setText(self._create_kpi_card("Dataset Captures", str(total_files), "#1565C0").text())
            self.lbl_success.setText(self._create_kpi_card("Extracted Frames", "0", "#2E7D32").text())
            self.lbl_failed.setText(self._create_kpi_card("Extraction Failures", "0", "#607D8B").text())
            self.progress_bar.setValue(0)
            self.progress_bar.setFormat(f"Queued {total_files} images across {workers} cores (0%)")

            queued_bg = QColor(245, 245, 245)
            running_bg = QColor(227, 242, 253)
            done_bg = QColor(232, 245, 233)
            fail_bg = QColor(255, 235, 238)

            tasks = []
            for row_idx, filename in enumerate(active_files):
                img_id = os.path.splitext(filename)[0]
                filepath = os.path.join(scan_dir, filename)

                self.table.insertRow(row_idx)
                placeholder = [
                    img_id, dataset_group, f"{zero_offset_val:.3f}", f"{default_focal_len:.1f}",
                    "-", "-", "-", "-", "-", "-", "Queued"
                ]
                for c_idx, val_str in enumerate(placeholder):
                    itm = QTableWidgetItem(val_str)
                    itm.setTextAlignment(Qt.AlignCenter)
                    itm.setBackground(queued_bg)
                    self.table.setItem(row_idx, c_idx, itm)

                tasks.append((
                    row_idx,
                    filename,
                    filepath,
                    csv_dir,
                    png_dir,
                    dataset_group,
                    astap_bin,
                    zero_offset_val,
                    default_focal_len,
                    show_astap_gui
                ))

            success_cnt, failed_cnt, completed_cnt = 0, 0, 0

            with ProcessPoolExecutor(max_workers=workers) as executor:
                future_to_task = {}
                for t in tasks:
                    self._set_row_status(t[0], "Extracting...", running_bg)
                    fut = executor.submit(_process_single_frame_worker, t)
                    future_to_task[fut] = t

                QApplication.processEvents()

                for fut in as_completed(future_to_task):
                    completed_cnt += 1
                    res = fut.result()
                    r_idx = res['row_idx']
                    fname = res['filename']

                    if res['ok']:
                        success_cnt += 1
                        if res['manifest_row'] is not None:
                            self.telemetry_data[r_idx] = res['manifest_row']
                        self._set_row_status(r_idx, res['status_str'], done_bg, cells=res['table_cells'])
                        self.log_debug(
                            f"[{completed_cnt}/{total_files}] <b>{fname}</b> → "
                            f"<b>{res['star_count']} stars</b> | Status: <b>{res['status_str']}</b>",
                            "SUCCESS"
                        )
                    else:
                        failed_cnt += 1
                        self._set_row_status(r_idx, res['status_str'], fail_bg, cells=res['table_cells'])
                        self.log_debug(
                            f"[{completed_cnt}/{total_files}] <b>{fname}</b> → "
                            f"Status: <b>{res['status_str']}</b> ({res['error_msg'] or 'Unknown error'})",
                            "ERROR"
                        )

                    if res.get('png_warn'):
                        self.log_debug(res['png_warn'], "WARN")

                    pct = int((completed_cnt / total_files) * 100)
                    self.progress_bar.setValue(pct)
                    self.progress_bar.setFormat(f"Completed {completed_cnt} of {total_files} images ({pct}%)")
                    self.lbl_success.setText(self._create_kpi_card("Extracted Frames", str(success_cnt), "#2E7D32").text())
                    self.lbl_failed.setText(
                        self._create_kpi_card(
                            "Extraction Failures",
                            str(failed_cnt),
                            "#C62828" if failed_cnt > 0 else "#607D8B"
                        ).text()
                    )
                    QApplication.processEvents()

            valid_manifest_rows = [row for row in self.telemetry_data if row is not None]
            if valid_manifest_rows:
                manifest_columns = [
                    'image_id', 'dataset_group', 'zero_offset', 'focal_length_mm',
                    'exposure_time_s', 'total_stars', 'median_image_snr', 'bg_mean_e',
                    'bg_std_e', 'mean_mag', 'distorted_stars', 'dropped_stars',
                    'false_stars', 'smear_px', 'anom_lens_on', 'anom_false_on',
                    'anom_drop_on', 'anom_pos_on', 'anom_mag_on', 'anom_smear_on'
                ]
                df_manifest = pd.DataFrame(valid_manifest_rows)[manifest_columns]
                manifest_path = os.path.join(target_dir, output_csv_name)
                df_manifest.to_csv(manifest_path, index=False)

                self.log_debug(f"Universal manifest saved to: <code>{manifest_path}</code>", "SUCCESS")
                QMessageBox.information(
                    self,
                    "Dataset Extraction Complete",
                    f"Processed {total_files} captures across {workers} cores!\n"
                    f"• Succeeded:         {success_cnt}\n"
                    f"• Failed:            {failed_cnt}\n"
                    f"• Dataset Directory: {target_dir}\n"
                    f"• Star Catalogs:     {csv_dir}\n"
                    f"• Verification:      {png_dir}\n"
                    f"• Global Manifest:   {manifest_path}"
                )

        except Exception as e:
            self.log_debug(f"Fatal error: {e}", "ERROR")
            QMessageBox.critical(self, "System Error", f"Fatal execution exception:\n{str(e)}")
        finally:
            self.run_btn.setText(f"Execute Multi-Core Extraction ({self.cpu_count} Cores)")
            self.run_btn.setEnabled(True)


if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setStyle(QStyleFactory.create("Fusion"))
    window = AstapFUSExtractor()
    window.show()
    sys.exit(app.exec_())