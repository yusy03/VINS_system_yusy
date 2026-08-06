import csv
import math
import os
import signal
from pathlib import Path

from PyQt5.QtCore import QProcess, QTimer, Qt
from PyQt5.QtGui import QColor, QFont
from PyQt5.QtWidgets import (
    QAbstractItemView, QApplication, QCheckBox, QComboBox, QDoubleSpinBox,
    QFileDialog, QFormLayout, QFrame, QGridLayout, QGroupBox, QHBoxLayout,
    QHeaderView, QLabel, QMainWindow, QMessageBox, QPlainTextEdit,
    QProgressBar, QPushButton, QSpinBox, QSplitter, QStyle, QTableWidget,
    QTableWidgetItem, QVBoxLayout, QWidget,
)


VARIANTS = (
    ('P3-A1', 'Learned tracks'),
    ('P3-A2', 'Temporal RANSAC'),
    ('P3-A3', 'Spatial grid'),
    ('P3-A4', 'Stereo priority'),
)

DISPLAY_CONFIGS = {
    'B1': 'Original VINS-Fusion',
    'P3-A1': 'Learned tracks',
    'P3-A2': '+ Temporal RANSAC',
    'P3-A3': '+ Spatial grid',
    'P3-A4': '+ Stereo priority',
}

DATASETS = {
    'kitti00': {
        'label': 'KITTI Odometry 00',
        'default_end': 2700,
        'max_end': 4540,
        'rate_hz': 3.0,
        'result_root': 'results/kitti_p3_ablation',
        'required': (
            '~/datasets/KITTI/odometry/dataset/sequences/00',
            '~/datasets/KITTI/odometry/dataset/poses/00.txt',
        ),
        'run': 'src/superpoint_slam/scripts/run_kitti_seq00_p3_ablation.sh {variant}',
        'evaluate': 'src/superpoint_slam/scripts/evaluate_kitti_seq00_p3_ablation.sh --end-index {end}',
        'visualize': 'src/superpoint_slam/scripts/visualize_kitti_seq00_model_matrix.sh',
    },
    'euroc_mh01': {
        'label': 'EuRoC MH_01_easy',
        'default_end': 3681,
        'max_end': 3681,
        'rate_hz': 5.0,
        'result_root': 'results/euroc_mh01_p3_ablation',
        'required': (
            '~/ros2_ws/results/euroc_kitti_like/sequences/00',
            '~/datasets/EuRoC/machine_hall/MH_01_easy/mav0/state_groundtruth_estimate0/data.csv',
        ),
        'run': 'src/superpoint_slam/scripts/run_euroc_p3_ablation.sh MH01 {variant}',
        'evaluate': 'src/superpoint_slam/scripts/evaluate_euroc_p3_ablation.sh MH01 --end-index {end}',
        'visualize': 'src/superpoint_slam/scripts/visualize_euroc_p3_ablation.sh MH01 {end}',
    },
    'euroc_mh03': {
        'label': 'EuRoC MH_03_medium',
        'default_end': 2699,
        'max_end': 2699,
        'rate_hz': 5.0,
        'result_root': 'results/euroc_mh03_p3_ablation',
        'required': (
            '~/ros2_ws/results/euroc_mh03_kitti_like/sequences/00',
            '~/datasets/EuRoC/machine_hall/MH_03_medium/mav0/state_groundtruth_estimate0/data.csv',
        ),
        'run': 'src/superpoint_slam/scripts/run_euroc_p3_ablation.sh MH03 {variant}',
        'evaluate': 'src/superpoint_slam/scripts/evaluate_euroc_p3_ablation.sh MH03 --end-index {end}',
        'visualize': 'src/superpoint_slam/scripts/visualize_euroc_p3_ablation.sh MH03 {end}',
    },
}


class ExperimentConsole(QMainWindow):
    def __init__(self):
        super().__init__()
        self.workspace = Path.home() / 'ros2_ws'
        self.result_root = self.workspace / DATASETS['kitti00']['result_root']
        self.report_path = self.result_root / 'comparison.md'
        self.process = QProcess(self)
        self.process.setProcessChannelMode(QProcess.MergedChannels)
        self.process.readyReadStandardOutput.connect(self.read_process_output)
        self.process.finished.connect(self.process_finished)
        self.rviz_process = QProcess(self)
        self.rviz_process.setProcessChannelMode(QProcess.MergedChannels)
        self.rviz_process.readyReadStandardOutput.connect(self.read_rviz_output)
        self.rviz_process.finished.connect(self.rviz_finished)
        self.run_queue = []
        self.active_variant = None
        self.process_mode = None
        self.auto_stop_scheduled = False

        self.setWindowTitle('SLAM Experiment Console')
        self.resize(1400, 820)
        self.build_ui()
        self.apply_style()
        self.progress_timer = QTimer(self)
        self.progress_timer.timeout.connect(self.update_progress)
        self.progress_timer.start(1000)
        self.refresh_results()
        self.update_dataset_status()

    def build_ui(self):
        root = QWidget()
        self.setCentralWidget(root)
        layout = QVBoxLayout(root)
        layout.setContentsMargins(18, 16, 18, 16)
        layout.setSpacing(12)

        title_row = QHBoxLayout()
        title = QLabel('SLAM Experiment Console')
        title.setObjectName('title')
        self.status_label = QLabel('Idle')
        self.status_label.setObjectName('statusChip')
        self.status_label.setAlignment(Qt.AlignCenter)
        title_row.addWidget(title)
        title_row.addStretch()
        title_row.addWidget(self.status_label)
        layout.addLayout(title_row)

        splitter = QSplitter(Qt.Horizontal)
        splitter.setChildrenCollapsible(False)
        splitter.addWidget(self.build_control_panel())
        splitter.addWidget(self.build_results_panel())
        splitter.setSizes([350, 1020])
        layout.addWidget(splitter, 1)

        log_group = QGroupBox('Process Log')
        log_layout = QVBoxLayout(log_group)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(2500)
        self.log.setFont(QFont('Monospace', 9))
        log_layout.addWidget(self.log)
        layout.addWidget(log_group)

    def build_control_panel(self):
        panel = QFrame()
        panel.setObjectName('panel')
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(14, 14, 14, 14)
        layout.setSpacing(12)

        dataset_group = QGroupBox('Dataset')
        dataset_layout = QFormLayout(dataset_group)
        self.dataset_combo = QComboBox()
        for dataset_id, profile in DATASETS.items():
            self.dataset_combo.addItem(profile['label'], dataset_id)
        self.end_index = QSpinBox()
        self.end_index.setRange(100, 4540)
        self.end_index.setValue(2700)
        self.end_index.valueChanged.connect(self.update_progress)
        self.rate_hz = QDoubleSpinBox()
        self.rate_hz.setRange(0.5, 10.0)
        self.rate_hz.setSingleStep(0.5)
        self.rate_hz.setValue(3.0)
        self.rate_hz.setSuffix(' Hz')
        self.dataset_combo.currentIndexChanged.connect(self.dataset_changed)
        dataset_layout.addRow('Sequence', self.dataset_combo)
        dataset_layout.addRow('End frame', self.end_index)
        dataset_layout.addRow('Playback', self.rate_hz)
        layout.addWidget(dataset_group)

        variants_group = QGroupBox('Models to Run')
        variants_layout = QVBoxLayout(variants_group)
        self.variant_checks = {}
        self.variant_badges = {}
        for variant, label in VARIANTS:
            row = QHBoxLayout()
            check = QCheckBox(f'{variant}  -  {label}')
            check.setChecked(variant != 'P3-A4')
            check.setToolTip(f'Include {variant} in the experiment queue')
            check.stateChanged.connect(self.update_selection_state)
            badge = QLabel('Pending')
            badge.setObjectName('resultBadge')
            badge.setAlignment(Qt.AlignCenter)
            row.addWidget(check, 1)
            row.addWidget(badge)
            variants_layout.addLayout(row)
            self.variant_checks[variant] = check
            self.variant_badges[variant] = badge
        selection_buttons = QHBoxLayout()
        pending_button = QPushButton('Select Pending')
        pending_button.clicked.connect(self.select_pending)
        all_button = QPushButton('Select All')
        all_button.clicked.connect(self.select_all)
        clear_button = QPushButton('Clear')
        clear_button.clicked.connect(self.clear_selection)
        selection_buttons.addWidget(pending_button)
        selection_buttons.addWidget(all_button)
        selection_buttons.addWidget(clear_button)
        variants_layout.addLayout(selection_buttons)
        layout.addWidget(variants_group)

        self.dataset_status = QLabel()
        self.dataset_status.setObjectName('muted')
        layout.addWidget(self.dataset_status)
        self.progress = QProgressBar()
        self.progress.setRange(0, self.end_index.value() + 1)
        self.progress.setFormat('%v / %m frames')
        layout.addWidget(self.progress)

        buttons = QGridLayout()
        self.run_button = self.make_button('Run Selected', QStyle.SP_MediaPlay, self.run_selected)
        self.stop_button = self.make_button('Stop', QStyle.SP_MediaStop, self.stop_process)
        self.stop_button.setEnabled(False)
        self.evaluate_button = self.make_button('Evaluate', QStyle.SP_DialogApplyButton, self.run_evaluation)
        self.rviz_button = self.make_button('Open RViz', QStyle.SP_ComputerIcon, self.open_rviz)
        self.close_rviz_button = self.make_button('Close RViz', QStyle.SP_DialogCloseButton, self.close_rviz)
        self.close_rviz_button.setEnabled(False)
        buttons.addWidget(self.run_button, 0, 0, 1, 2)
        buttons.addWidget(self.stop_button, 1, 0)
        buttons.addWidget(self.evaluate_button, 1, 1)
        buttons.addWidget(self.rviz_button, 2, 0)
        buttons.addWidget(self.close_rviz_button, 2, 1)
        layout.addLayout(buttons)
        layout.addStretch()
        return panel

    def make_button(self, text, icon, callback):
        button = QPushButton(text)
        button.setIcon(self.style().standardIcon(icon))
        button.clicked.connect(callback)
        return button

    def build_results_panel(self):
        panel = QFrame()
        panel.setObjectName('panel')
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(14, 14, 14, 14)
        header = QHBoxLayout()
        label = QLabel('Trajectory Metrics')
        label.setObjectName('sectionTitle')
        refresh = self.make_button('', QStyle.SP_BrowserReload, self.refresh_results)
        refresh.setToolTip('Refresh metrics')
        refresh.setFixedSize(32, 32)
        report = self.make_button('Report', QStyle.SP_FileIcon, self.export_report)
        header.addWidget(label)
        header.addStretch()
        header.addWidget(report)
        header.addWidget(refresh)
        layout.addLayout(header)

        columns = ('ID', 'Configuration', 'Samples', 'ATE RMSE', 'ATE Mean', 'ATE Max', 'RPE 1s', 'Coverage')
        self.metrics_table = QTableWidget(0, len(columns))
        self.metrics_table.setHorizontalHeaderLabels(columns)
        self.metrics_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.metrics_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.metrics_table.setAlternatingRowColors(True)
        self.metrics_table.verticalHeader().setVisible(False)
        table_header = self.metrics_table.horizontalHeader()
        table_header.setSectionResizeMode(QHeaderView.ResizeToContents)
        table_header.setSectionResizeMode(1, QHeaderView.Stretch)
        layout.addWidget(self.metrics_table, 1)
        self.summary_label = QLabel('No report loaded')
        self.summary_label.setObjectName('summary')
        layout.addWidget(self.summary_label)
        return panel

    def apply_style(self):
        self.setStyleSheet('''
            QMainWindow, QWidget { background: #17191c; color: #e6e8eb; }
            QLabel#title { font-size: 22px; font-weight: 650; }
            QLabel#sectionTitle { font-size: 16px; font-weight: 600; }
            QLabel#statusChip, QLabel#resultBadge { background: #2a3036; border: 1px solid #3c454e; border-radius: 6px; padding: 4px 9px; min-width: 62px; }
            QLabel#muted, QLabel#summary { color: #a7b0b9; padding: 5px 1px; }
            QFrame#panel, QGroupBox { background: #1e2125; border: 1px solid #32373d; border-radius: 6px; }
            QGroupBox { margin-top: 10px; padding: 10px 8px 8px 8px; font-weight: 600; }
            QGroupBox::title { subcontrol-origin: margin; left: 9px; padding: 0 4px; }
            QCheckBox { spacing: 9px; padding: 4px 0; }
            QCheckBox::indicator { width: 18px; height: 18px; border: 1px solid #5a646e; border-radius: 3px; background: #171a1d; }
            QCheckBox::indicator:checked { background: #35b779; border-color: #58ce98; }
            QPushButton, QComboBox, QSpinBox, QDoubleSpinBox { background: #292e34; border: 1px solid #414850; border-radius: 5px; padding: 7px 9px; }
            QPushButton:hover { background: #343b43; border-color: #5d6975; }
            QPushButton:disabled { color: #70777e; background: #22262a; }
            QProgressBar { border: 1px solid #3a4148; border-radius: 4px; background: #24282d; text-align: center; min-height: 22px; }
            QProgressBar::chunk { background: #35b779; }
            QTableWidget, QPlainTextEdit { background: #181b1e; alternate-background-color: #202429; border: 1px solid #343a40; gridline-color: #30353a; selection-background-color: #315a4a; }
            QTableWidget::item { padding: 6px; }
            QHeaderView::section { background: #252a2f; color: #d9dde1; border: 0; border-right: 1px solid #353b41; padding: 7px; }
            QSplitter::handle { background: #292e33; width: 5px; }
        ''')

    def shell_command(self, command):
        log_dir = self.workspace / 'ros_logs/experiment_ui'
        log_dir.mkdir(parents=True, exist_ok=True)
        return (f'cd {self.workspace} && source /opt/ros/humble/setup.bash && '
                f'source install/setup.bash && export ROS_LOG_DIR={log_dir} && {command}')

    def start_process(self, command, mode):
        if self.process.state() != QProcess.NotRunning:
            return False
        self.process_mode = mode
        self.process.start('setsid', ['bash', '-lc', self.shell_command(command)])
        if not self.process.waitForStarted(3000):
            self.append_log(f'Failed to start: {command}')
            self.process_mode = None
            return False
        self.set_busy(True)
        return True

    def run_selected(self):
        selected = [key for key, _ in VARIANTS if self.variant_checks[key].isChecked()]
        if not selected:
            QMessageBox.information(self, 'No Selection', 'Select at least one P3 ablation.')
            return
        self.run_queue = selected
        self.append_log(f'Queued: {", ".join(selected)}')
        self.start_next_variant()

    def select_pending(self):
        for variant, check in self.variant_checks.items():
            check.setChecked(self.result_health(variant) != 'Complete')

    def select_all(self):
        for check in self.variant_checks.values():
            check.setChecked(True)

    def clear_selection(self):
        for check in self.variant_checks.values():
            check.setChecked(False)

    def update_selection_state(self):
        if not hasattr(self, 'run_button'):
            return
        count = sum(check.isChecked() for check in self.variant_checks.values())
        self.run_button.setText(f'Run Selected ({count})')
        ready = self.dataset_status.text() == 'Dataset ready'
        self.run_button.setEnabled(
            count > 0 and ready and self.process.state() == QProcess.NotRunning
        )

    def start_next_variant(self):
        if not self.run_queue:
            self.active_variant = None
            self.set_busy(False)
            self.set_status('Complete')
            self.refresh_results()
            return
        self.active_variant = self.run_queue.pop(0)
        self.auto_stop_scheduled = False
        self.progress.setValue(0)
        profile = self.current_profile()
        runner = profile['run'].format(variant=self.active_variant)
        command = (f'END_INDEX={self.end_index.value()} RATE_HZ={self.rate_hz.value():.1f} '
                   f'{runner}')
        self.append_log(f'\n=== {self.active_variant} ===')
        self.set_status(f'Running {self.active_variant}')
        if not self.start_process(command, 'experiment'):
            self.run_queue.clear()
            self.set_busy(False)

    def run_evaluation(self, continue_queue=False):
        if self.process.state() != QProcess.NotRunning:
            return
        mode = 'evaluation_queue' if continue_queue else 'evaluation'
        command = self.current_profile()['evaluate'].format(end=self.end_index.value())
        self.set_status('Evaluating')
        self.start_process(command, mode)

    def read_process_output(self):
        text = bytes(self.process.readAllStandardOutput()).decode(errors='replace')
        self.append_log(text.rstrip())
        if (self.process_mode == 'experiment' and not self.auto_stop_scheduled
                and 'KITTI sequence finished' in text):
            self.auto_stop_scheduled = True
            self.append_log('Sequence finished; draining VINS for 5 seconds.')
            QTimer.singleShot(5000, self.stop_process)

    def process_finished(self, exit_code, _exit_status):
        mode = self.process_mode
        self.process_mode = None
        self.append_log(f'Process exited with code {exit_code}.')
        self.set_busy(False)
        if mode == 'experiment':
            self.update_progress()
            QTimer.singleShot(600, lambda: self.run_evaluation(True))
        elif mode == 'evaluation_queue':
            self.refresh_results()
            QTimer.singleShot(300, self.start_next_variant)
        elif mode == 'evaluation':
            self.refresh_results()
            self.set_status('Idle')

    def stop_process(self):
        if self.process.state() == QProcess.NotRunning:
            return
        try:
            os.killpg(int(self.process.processId()), signal.SIGINT)
            self.set_status('Stopping')
        except (ProcessLookupError, PermissionError):
            self.process.terminate()
        QTimer.singleShot(8000, self.force_stop_if_needed)

    def force_stop_if_needed(self):
        if self.process.state() != QProcess.NotRunning:
            self.process.kill()

    def update_progress(self):
        maximum = self.end_index.value() + 1
        self.progress.setRange(0, maximum)
        if not self.active_variant:
            return
        path = self.result_root / f'{self.active_variant}_anchor.csv'
        if path.is_file():
            try:
                rows = max(0, sum(1 for _ in path.open(encoding='utf-8')) - 1)
                self.progress.setValue(min(rows, maximum))
            except OSError:
                pass

    def refresh_results(self):
        for variant, _ in VARIANTS:
            state = self.result_health(variant)
            badge = self.variant_badges[variant]
            badge.setText(state)
            colors = {
                'Complete': '#74d99f', 'Partial': '#e5b95c',
                'Invalid': '#ef8f86', 'Pending': '#a5adb5',
            }
            badge.setStyleSheet(f'color: {colors[state]};')
        self.metrics_table.setRowCount(0)
        if not self.report_path.is_file():
            self.summary_label.setText('No report loaded')
            return
        rows = []
        for line in self.report_path.read_text(encoding='utf-8').splitlines():
            if line.startswith('|') and not line.startswith('|---') and '| ID |' not in line:
                cells = [cell.strip() for cell in line.strip('|').split('|')]
                if len(cells) == 8:
                    cells[1] = DISPLAY_CONFIGS.get(cells[0], cells[1])
                    rows.append(cells)
        self.metrics_table.setRowCount(len(rows))
        for row_index, cells in enumerate(rows):
            for column, value in enumerate(cells):
                item = QTableWidgetItem(value)
                if column >= 2:
                    item.setTextAlignment(Qt.AlignCenter)
                if cells[0] == 'P3-A4':
                    item.setForeground(QColor('#74d99f'))
                self.metrics_table.setItem(row_index, column, item)
        complete = sum(self.result_health(variant) == 'Complete' for variant, _ in VARIANTS)
        self.summary_label.setText(f'{complete}/4 P3 variants complete  |  Common range: 0-{self.end_index.value()}')

    def result_health(self, variant):
        anchor = self.result_root / f'{variant}_anchor.csv'
        trajectory = self.result_root / f'{variant}_vio.csv'
        if not anchor.is_file() or not trajectory.is_file():
            return 'Pending'
        try:
            anchor_rows = list(csv.DictReader(anchor.open(encoding='utf-8')))
            anchor_times = [int(row['frame_stamp_ns']) for row in anchor_rows]
            if any(current <= previous for previous, current in zip(anchor_times, anchor_times[1:])):
                return 'Invalid'
            poses = []
            with trajectory.open(encoding='utf-8') as csv_file:
                for row in csv.reader(csv_file):
                    try:
                        poses.append((float(row[0]), *(float(value) for value in row[1:4])))
                    except (IndexError, TypeError, ValueError):
                        continue
            if any(current[0] <= previous[0] for previous, current in zip(poses, poses[1:])):
                return 'Invalid'
            jump_limit = 10.0 if self.dataset_combo.currentData() == 'kitti00' else 3.0
            if any(math.dist(previous[1:], current[1:]) > jump_limit
                   for previous, current in zip(poses, poses[1:])):
                return 'Invalid'
            expected = self.end_index.value() + 1
            if len(anchor_rows) < 0.9 * expected or len(poses) < 0.8 * expected:
                return 'Partial'
            return 'Complete'
        except (OSError, KeyError, TypeError, ValueError):
            return 'Invalid'

    def open_rviz(self):
        if self.rviz_process.state() != QProcess.NotRunning:
            return
        command = self.current_profile()['visualize'].format(end=self.end_index.value())
        self.rviz_process.start('setsid', ['bash', '-lc', self.shell_command(command)])
        if self.rviz_process.waitForStarted(3000):
            self.rviz_button.setEnabled(False)
            self.close_rviz_button.setEnabled(True)
            self.append_log('RViz started.')

    def close_rviz(self):
        if self.rviz_process.state() == QProcess.NotRunning:
            return
        try:
            os.killpg(int(self.rviz_process.processId()), signal.SIGINT)
        except (ProcessLookupError, PermissionError):
            self.rviz_process.terminate()

    def read_rviz_output(self):
        text = bytes(self.rviz_process.readAllStandardOutput()).decode(errors='replace')
        if text.strip():
            self.append_log('[RViz] ' + text.rstrip())

    def rviz_finished(self):
        self.rviz_button.setEnabled(True)
        self.close_rviz_button.setEnabled(False)
        self.append_log('RViz closed.')

    def current_profile(self):
        return DATASETS[self.dataset_combo.currentData()]

    def dataset_changed(self):
        profile = self.current_profile()
        self.end_index.blockSignals(True)
        self.end_index.setRange(100, profile['max_end'])
        self.end_index.setValue(profile['default_end'])
        self.end_index.blockSignals(False)
        self.rate_hz.setValue(profile['rate_hz'])
        self.result_root = self.workspace / profile['result_root']
        self.report_path = self.result_root / 'comparison.md'
        self.active_variant = None
        self.progress.setValue(0)
        self.update_progress()
        self.update_dataset_status()
        self.refresh_results()
        self.select_pending()

    def update_dataset_status(self):
        missing = [
            Path(path).expanduser() for path in self.current_profile()['required']
            if not Path(path).expanduser().exists()
        ]
        ready = not missing
        self.dataset_status.setText(
            'Dataset ready' if ready else f'Missing: {missing[0]}'
        )
        self.dataset_status.setStyleSheet('color: #74d99f;' if ready else 'color: #ef8f86;')
        self.run_button.setEnabled(ready and self.process.state() == QProcess.NotRunning)
        self.update_selection_state()

    def set_busy(self, busy):
        self.run_button.setEnabled(not busy)
        self.stop_button.setEnabled(busy and self.process_mode == 'experiment')
        self.evaluate_button.setEnabled(not busy)
        self.dataset_combo.setEnabled(not busy)
        self.end_index.setEnabled(not busy)
        self.rate_hz.setEnabled(not busy)
        for check in self.variant_checks.values():
            check.setEnabled(not busy)

    def set_status(self, text):
        self.status_label.setText(text)

    def append_log(self, text):
        if text:
            self.log.appendPlainText(text)
            self.log.verticalScrollBar().setValue(self.log.verticalScrollBar().maximum())

    def export_report(self):
        if not self.report_path.is_file():
            QMessageBox.information(self, 'Report', 'No report is available yet.')
            return
        selected, _ = QFileDialog.getSaveFileName(self, 'Export Report', str(self.report_path), 'Markdown (*.md)')
        if selected and Path(selected).resolve() != self.report_path.resolve():
            Path(selected).write_text(self.report_path.read_text(encoding='utf-8'), encoding='utf-8')

    def closeEvent(self, event):
        if self.process.state() != QProcess.NotRunning:
            self.stop_process()
            if not self.process.waitForFinished(10000):
                try:
                    os.killpg(int(self.process.processId()), signal.SIGKILL)
                except (ProcessLookupError, PermissionError):
                    self.process.kill()
                self.process.waitForFinished(2000)
        if self.rviz_process.state() != QProcess.NotRunning:
            self.close_rviz()
            if not self.rviz_process.waitForFinished(5000):
                try:
                    os.killpg(int(self.rviz_process.processId()), signal.SIGKILL)
                except (ProcessLookupError, PermissionError):
                    self.rviz_process.kill()
                self.rviz_process.waitForFinished(1000)
        event.accept()


def main():
    app = QApplication([])
    app.setApplicationName('SLAM Experiment Console')
    window = ExperimentConsole()
    window.show()
    app.exec_()


if __name__ == '__main__':
    main()
