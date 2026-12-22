"""Offline checks for a fresh clone. No network, private recordings or Android SDK required."""
import subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
SUITES=["checks.test_tracking","checks.test_guard","carry.test_runtime","carry_transfer.test_transfer","carry_transfer.test_positions","heading.test_heading","checks.test_gnss","checks.test_indoor24","discovery.check2019","indoor_geometry.test_geometry","azimuth.test_azimuth","heading_prior.test_diagnose","joint_eval.test_metrics","checks.test_compass","diagnostics.test_check_imu","vertical_modes.check","multifloor_heading.test_track","resilience.test_fallback",
        "floorflow.test_flow","floorflow.test_v2","floorflow.test_v3","channel_floor.check",
        "station_context.test_tracker","station_context.test_lift","paired.test_paired",
        "motion_history.test_history","floor_integral.test_model","heldout_sources.check","heading_drift.test_drift",
        "step_vector.test_step","corridor_axis.test_axis","heldout_sources.check2017",
        "transfer17.test_site","route_audit.test_audit","accel_only.test_model","magnetic_backup.test_signals",
        "signal_match.test_match","signal_match.test_gate","carry_distance.test_distance","carry_distance.test_history",
        "motion_bank.test_bank","motion_bank.test_display","carry_ipin.test_offline","timing_audit.test_measure",
        "survey_gap.test_gap","gps_influence.test_audit",
        "fix_trust.test_trust","walking_signal.test_positions","walking_signal.test_radio","level_audit.test_hold",
        "causal_audit.test_guard","vertical_stride.test_stride","limited_radio.test_radio",
        "route_vote.test_vote","survey_align.test_align","route_vote.test_control",
        "pose_audit.test_audit","signal_gaps.test_gaps","level_evidence.test_level",
        "slot_signal.test_slots","slot_signal.test_controller",
        "scan_lag.test_delay","wifi_history.test_wifi","heading_rescue.test_rescue",
        "corridor_bank.test_bank","corridor_bank.test_joint","floor_interplay.test_replay",
        "signal_path.test_path","stable_level.test_policy","radio_budget.test_budget",
        "carry_evidence.test_running","sparse_recovery.test_recovery","signal_path.test_replay",
        "floor_comparison.test_compare","level_evidence.continuity.test_floor","gap_recovery.test_gap",
        "gap_control.test_control","gap_control.test_online",
        "heading_support.test_heading","landing_context.test_landing","signal_integrity.test_audit",
        "route_lattice.test_lattice",
        "blind_spans.test_spans","motion_display.test_display","turn_support.test_turn",
        "passage_match.test_passage","passage_match.test_stream",
        "transfer_audit.test_audit","dense_sources.test_audit"]
def main():
    for cmd in [['unittest',*SUITES],['unittest','discover','-s','carry_motion','-p','test_*.py'],['unittest','discover','-s','run_motion','-p','test_*.py'],['vertical_modes.audit']]:
        subprocess.run([sys.executable,'-B','-m',*cmd],cwd=ROOT,check=True)
    from checks.chart import build
    if build()!=(ROOT/'docs/duration.svg').read_text('utf8'):
        raise ValueError('Regenerate docs/duration.svg with python -B -m checks.chart')
if __name__=='__main__':main()
