import tempfile
import unittest
from pathlib import Path
import json
from types import SimpleNamespace

import numpy as np

from movement_control_diagnostics import HeightControlEpisodeSummary, persist_height_control_summary


class HeightControlSummaryTests(unittest.TestCase):
    def test_legacy_snapshot_controller_cannot_silently_miss_height_mapping(self):
        from movement_diagnosis_runner import DiagnosisController
        controller=DiagnosisController.__new__(DiagnosisController)
        with self.assertRaisesRegex(ValueError,'does not support height_feasible_antisat'):
            controller.configure_models({'movement_agent':SimpleNamespace(
                movement_control_variant='height_feasible_antisat')})

    def test_warmup_does_not_invent_actor_statistics(self):
        summary=HeightControlEpisodeSummary(3.)
        mask=np.zeros(16,dtype=bool);mask[1]=True
        raw=np.zeros(48,dtype=np.float32);command=raw.copy();command[5]=-.5
        z=np.full(16,150.);low=np.full(16,50.);high=np.full(16,150.)
        summary.observe_command(policy_parameter=raw,feasible_command=command,movement_mask=mask,
            heights=z,lower_bounds=low,upper_bounds=high,action_source='warmup_random')
        z[1]=149.;summary.observe_execution(z)
        result=summary.finish()
        self.assertEqual(result['counts']['mapping_calls'],1)
        self.assertEqual(result['counts']['random_intervals'],1)
        self.assertEqual(result['counts']['feasible_vertical_outward_at_boundary'],0)
        self.assertIsNone(result['behavior_actor_vertical_logit_exceed_fraction'])
        self.assertEqual(result['mean_commanded_abs_vertical_mps'],1.)
        self.assertEqual(result['mean_actual_abs_vertical_mps'],1.)

    def test_losses_and_active_coordinate_population_are_distinct(self):
        summary=HeightControlEpisodeSummary(3.)
        summary.observe_update(dict(actor_updated=False))
        summary.observe_update(dict(actor_updated=True,actor_q_loss=-2.,actor_saturation_loss=9.,
            actor_saturation_weighted_loss=.009,actor_loss=-1.991,actor_gradient_norm_before_clip=8.,
            active_vertical_count=4,active_vertical_logit_exceed_fraction=.5,
            active_vertical_raw_saturation_fraction=.75))
        summary.observe_update(dict(actor_updated=True,actor_q_loss=-1.,actor_saturation_loss=0.,
            actor_saturation_weighted_loss=0.,actor_loss=-1.,actor_gradient_norm_before_clip=2.,
            active_vertical_count=0,active_vertical_logit_exceed_fraction=0.,
            active_vertical_raw_saturation_fraction=0.))
        result=summary.finish()
        self.assertEqual(result['counts']['actor_updates'],2)
        self.assertEqual(result['actor_update_means']['actor_q_loss'],-1.5)
        self.assertAlmostEqual(result['actor_update_means']['actor_loss'],-1.4955)
        self.assertEqual(result['actor_update_active_vertical_logit_exceed_fraction'],.5)
        self.assertEqual(result['actor_update_active_vertical_raw_saturation_fraction'],.75)
        self.assertEqual(result['actor_update_maxima']['actor_gradient_norm_before_clip'],8.)
        with tempfile.TemporaryDirectory() as folder:
            persist_height_control_summary(folder,2,'scenario',result)
            record=json.loads((Path(folder)/'movement_control_summaries/ep_000002.json').read_text())
            self.assertEqual(record['episode'],2)
            self.assertNotIn('state',record)

    def test_all_zero_mask_has_no_behavior_ratios(self):
        summary=HeightControlEpisodeSummary(3.)
        action=np.zeros(48);mask=np.zeros(16,dtype=bool);z=np.full(16,100.)
        summary.observe_command(policy_parameter=action,feasible_command=action,movement_mask=mask,
            heights=z,lower_bounds=np.full(16,50.),upper_bounds=np.full(16,150.),action_source='actor',
            actor_diagnostics={'actor_action':action,'actor_logits':np.full(48,20.)})
        summary.observe_execution(z)
        result=summary.finish()
        self.assertEqual(result['counts']['actor_vertical_logits_over_limit'],0)
        self.assertIsNone(result['behavior_actor_raw_vertical_saturation_fraction'])
        self.assertIsNone(result['mean_actual_abs_vertical_mps'])


if __name__=='__main__':unittest.main()
