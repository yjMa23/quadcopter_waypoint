"""Regression coverage for branch accounting and the original Otter dwell gate."""
import json
from pathlib import Path
import tempfile
import unittest

from scripts.landing.mpc_wait_value_evidence import BranchJournal, evaluate


def tick(i, **changes):
    """Return one benign supported physics interval, with explicit observer evidence."""
    row = dict(tick=i, time_s=i/100, deck_force_n=.2, ground_force_n=0.,
               proxy_error_deck_m=[0.,0.,0.], proxy_velocity_deck_mps=[0.,0.,0.],
               footprint_inside=True, robot_xy_from_origin_m=[0.,0.], robot_z_m=.3,
               body_deck_angle_rad=0., body_up_world_z=1., body_angular_speed_radps=0.,
               applied_terminal=i>=12, applied_scale=1. if i<51 else 0.,
               force_flu_n=[0.,0.,0.], torque_flu_nm=[0.,0.,0.],
               qualified_first_contact=True, first_foot_identity="test-surface",
               first_foot_normal_velocity_mps=-.01, first_foot_tangential_speed_mps=.01)
    return {**row, **changes}


class EvidenceTest(unittest.TestCase):
    """Verify timing, all-start accounting and missing first-contact treatment."""

    def test_complete_dwell_and_first_contact_required(self):
        """Count the 100th true zero-wrench retention interval, after actual unload."""
        rows = [tick(i) for i in range(1,152)]
        self.assertNotEqual(evaluate(rows[:-1])["verdict"], "SUCCESS")
        self.assertEqual(evaluate(rows)["verdict"], "SUCCESS")
        rows[0]["qualified_first_contact"] = None
        self.assertEqual(evaluate(rows)["verdict"], "FIRST_CONTACT_UNQUALIFIED")
        rows[0]["qualified_first_contact"] = True
        rows[-1]["force_flu_n"]=[0.,0.,.12]
        self.assertEqual(evaluate(rows)["verdict"], "RETENTION_FAILED")

    def test_start_and_tick_continuity(self):
        """Make a crash before the first interval discoverable and reject missing ticks."""
        with tempfile.TemporaryDirectory() as tmp:
            journal=BranchJournal(Path(tmp), "w64200-i62200-d090", "A")
            self.assertTrue((journal.directory/"started.json").is_file())
            with self.assertRaises(ValueError):
                journal.record(tick(2))
            journal.record(tick(1))
            summary=journal.finish("BACKEND_ERROR")
            self.assertEqual(summary["verdict"], "BACKEND_ERROR")
            self.assertEqual(summary["ticks"], 1)
            with self.assertRaises(FileExistsError):
                BranchJournal(Path(tmp), "w64200-i62200-d090", "A")
