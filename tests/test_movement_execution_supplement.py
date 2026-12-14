import unittest
import numpy as np

from diagnostics.summarize_movement_execution import circular_r, heading_statistics, service_role_masks
from movement_feature_schema import LOCAL_MOVEMENT_DIM, movement_state_dimension


class MovementExecutionSupplementTests(unittest.TestCase):
    def test_seam_is_same_direction_and_opposite_directions_cancel(self):
        self.assertGreater(circular_r([-.999, .999]), .999)
        self.assertAlmostEqual(circular_r([0, 1]), 0, places=12)
        self.assertIsNone(circular_r([0]))

    def test_roles_use_state_flags_and_reject_inconsistent_mask(self):
        state=np.zeros((3,movement_state_dimension(2)))
        state[:,1]=1; state[:,LOCAL_MOVEMENT_DIM+2]=1
        mask=np.ones((3,2),dtype=bool)
        roles=service_role_masks(state,mask)
        self.assertTrue(roles['FOV_only'][:,0].all())
        self.assertFalse(roles['FOV_only'][:,1].any())
        self.assertTrue(roles['COM_only'][:,1].all())
        with self.assertRaisesRegex(ValueError,'ownership'):
            service_role_masks(state,np.zeros_like(mask))

    def test_temporal_and_simultaneous_concentration_are_distinct(self):
        state=np.zeros((4,movement_state_dimension(2)))
        state[:,1]=1; state[:,LOCAL_MOVEMENT_DIM+1]=1
        proposed=np.zeros((4,2,3)); proposed[:,1,1]=1
        mask=np.ones((4,2),dtype=bool)
        stats,rows=heading_statistics(proposed,state,mask)
        self.assertEqual(stats['all_policy_owned']['temporal_R'],1)
        self.assertAlmostEqual(stats['all_policy_owned']['within_interval_coherence_R'],0,places=12)
        self.assertIsNone(stats['COM_only']['temporal_R'])
        self.assertEqual(len(rows),8)

    def test_actual_zero_displacement_headings_are_excluded(self):
        state=np.zeros((4,movement_state_dimension(2)))
        state[:,1]=1; state[:,LOCAL_MOVEMENT_DIM+1]=1
        proposed=np.zeros((4,2,3))
        actual=np.zeros_like(proposed); actual[2:,:,0]=-1
        actual[2:,:,1]=1
        stats,rows=heading_statistics(proposed,state,np.ones((4,2),dtype=bool),command=proposed,actual=actual)
        self.assertEqual(stats['all_policy_owned']['actual_moving_uav_intervals'],4)
        self.assertEqual(stats['all_policy_owned']['actual_moving_temporal_R'],1)
        self.assertEqual(rows[0]['actual_moving_interval_count'],2)


if __name__=='__main__':
    unittest.main()
