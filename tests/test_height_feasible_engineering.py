"""Independent engineering observer catches wrong stage or double mapping."""
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

from diagnostics.run_height_feasible_engineering import (
    EngineeringObserver,compact_metrics,ensure_source_inventory,protected_source_check,REPO,
)


def transition_fixture(height=150.):
    mask=np.zeros(16,dtype=bool);mask[1]=True
    raw=np.tile(np.array([-1.,0.,0.],dtype=np.float32),(16,1));raw[1]=[.3,.4,0.]
    bounds=np.tile(np.array([50.,150.]),(16,1));heights=np.full(16,100.);heights[1]=height
    command=raw.copy();low=max(-2.,50.-height);high=min(2.,150.-height)
    command[1,2]=(low+.5*(high-low))/2.
    state=np.zeros(619,dtype=np.float32);state[18]=1.;state[23]=(height-50.)/100.
    return dict(policy_parameter_action=raw.reshape(-1),replay_policy_command_action=command.reshape(-1),
        current_movement_mask=mask,policy_heights_m=heights,policy_height_bounds_m=bounds,state=state,
        action_source='actor_plus_gaussian_exploration',done=False)


class EngineeringObserverTests(unittest.TestCase):
    def test_fresh_reproduction_creates_and_checks_immutable_inventory(self):
        with tempfile.TemporaryDirectory(dir=REPO) as directory:
            base=Path(directory);source=base/'source';output=base/'output'
            source.mkdir();output.mkdir()
            for name in ('resolved_config.json','scenario_manifest.json'):(source/name).write_text('{}')
            checkpoint=source/'checkpoints/models/ep_0200';checkpoint.mkdir(parents=True)
            (checkpoint/'metadata.json').write_text('{}');(checkpoint/'models.pt').write_bytes(b'fixture')
            ensure_source_inventory(output,source)
            self.assertEqual(protected_source_check(output)['count'],4)
            (checkpoint/'models.pt').write_bytes(b'modified')
            with self.assertRaisesRegex(AssertionError,'source asset changed'):protected_source_check(output)

    def test_true_command_replay_and_single_mapping_witness_are_checked(self):
        with tempfile.TemporaryDirectory() as directory:
            observer=EngineeringObserver(Path(directory));row=transition_fixture()
            observer.joint=SimpleNamespace(action=np.asarray([row['replay_policy_command_action']]).copy(),ptr=1,max_size=1)
            for _ in range(4):observer.transition(row)
            self.assertEqual(observer.counts['movement_intervals'],4)
            self.assertEqual(observer.counts['single_vs_double_mapping_distinguishable_uav_intervals'],4)
            self.assertEqual(len(observer.witnesses),3)
            self.assertEqual(observer.witnesses[0]['command'][2],-.5)
            self.assertEqual(observer.witnesses[0]['incorrect_double_mapping_command'][2],-.75)

    def test_accidental_second_height_mapping_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            observer=EngineeringObserver(Path(directory));row=transition_fixture()
            row['replay_policy_command_action'][5]=-.75
            observer.joint=SimpleNamespace(action=np.asarray([row['replay_policy_command_action']]).copy(),ptr=1,max_size=1)
            with self.assertRaises(AssertionError):observer.transition(row)

    def test_state_quantization_is_measured_separately_from_actual_height(self):
        with tempfile.TemporaryDirectory() as directory:
            observer=EngineeringObserver(Path(directory));row=transition_fixture(149.999997)
            observer.joint=SimpleNamespace(action=np.asarray([row['replay_policy_command_action']]).copy(),ptr=1,max_size=1)
            observer.transition(row)
            self.assertGreater(observer.maxima['height_state_reconstruction_error_m'],0)
            self.assertLess(observer.maxima['height_state_reconstruction_error_m'],2e-5)

    def test_packet_history_is_not_in_episode_compact_output(self):
        result=compact_metrics({'episode':1,'reward':2.,'packets':[{'id':3}],
            'movement_control_summary':{'actor_q_loss':1.},'raw_gradient_tensor':[1.,2.]})
        self.assertNotIn('packets',result);self.assertNotIn('raw_gradient_tensor',result)
        self.assertIn('movement_control_summary',result)


if __name__=='__main__':unittest.main()
