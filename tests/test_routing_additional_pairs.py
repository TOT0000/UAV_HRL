"""Predeclared source-only selection and hard additional-rollout budget."""
from pathlib import Path
import copy
import hashlib
import json
import sys
import tempfile
import unittest
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from diagnostics.routing_additional_pairs import (
    choose_alternative,select_stratum,select_targeted,make_plan,validate_candidate,stable_priority,candidate_key,
)


def candidate(group='A',scene=0,slot=200,selected=16):
    return dict(group=group,source_scene_index=scene,uid=4,slot_index=slot,time_seconds=slot*.25,
        selected_using_tail_outcome=False,selected_action=selected,legal_forward_actions=[1,2,16],
        positive_capacity_legal_forward_actions=[1,2,16],
        receiver_gs_distance_m={'1':100.,'2':200.,'16':0.},
        state_sha256='a'*64,mask_sha256='b'*64,mask=[True]*17,selected_prefix={},held_actions={},
        bound_valid_for_deadline=True,hol=dict(decision_not_overdue=True,deadline_remaining_seconds=.01,natural_key=['UAV',4,'FOV','0x0p0','x','1']),
        optimistic_held_action_lower_bound_seconds={'1':.02,'2':.005,'16':.001})


class AdditionalPlanTests(unittest.TestCase):
    def test_general_rule_uses_gs_or_farthest_distinct_receiver(self):
        self.assertEqual(choose_alternative(candidate(selected=1),'general'),16)
        self.assertEqual(choose_alternative(candidate(selected=16),'general'),2)

    def test_targeted_switches_pre_service_deadline_bound_class(self):
        self.assertEqual(choose_alternative(candidate(selected=16),'targeted'),1)
        self.assertEqual(choose_alternative(candidate(selected=1),'targeted'),16)
        row=candidate();row['hol']['decision_not_overdue']=False
        with self.assertRaises(ValueError):choose_alternative(row,'targeted')
        row=candidate();row['optimistic_held_action_lower_bound_seconds']={str(a):.001 for a in [1,2,16]}
        with self.assertRaises(ValueError):choose_alternative(row,'targeted')

    def test_general_selection_is_hash_based_and_never_uses_tail_values(self):
        rows=[candidate(slot=k) for k in range(200,240)]
        expected=min(rows,key=stable_priority)
        for i,row in enumerate(rows):row.update(delta_D=999-i,delta_F=i)
        self.assertEqual(select_stratum(rows,'general'),expected)
        self.assertEqual(select_stratum(list(reversed(rows)),'general'),expected)

    def test_held_bound_priority_is_fixed_before_alternative_outcomes(self):
        row=candidate(slot=200);other=candidate(slot=201)
        other['hol']['deadline_remaining_seconds']=.006
        self.assertEqual(select_stratum([row,other],'targeted'),other)

    def test_targeted_fallback_is_explicit_and_excludes_general_state_action(self):
        first=candidate(slot=201);second=candidate(slot=202)
        first['optimistic_held_action_lower_bound_seconds']={'1':.008,'2':.005,'16':.001}
        second['optimistic_held_action_lower_bound_seconds']={'1':.009,'2':.006,'16':.001}
        row,alternative,label=select_targeted([],[first,second])
        self.assertEqual((row,alternative,label),(second,1,'heuristic_urgency_not_proven_sensitive'))
        row,alternative,label=select_targeted([],[first,second],[(candidate_key(second),1)])
        self.assertEqual((row,alternative),(first,1))
        first['hol']['decision_not_overdue']=False;second['hol']['decision_not_overdue']=False
        self.assertEqual(select_targeted([],[first,second]),(None,None,None))

    def test_strict_sensitive_pool_takes_precedence_over_fallback(self):
        strict=candidate(slot=210);heuristic=candidate(slot=211)
        heuristic['optimistic_held_action_lower_bound_seconds']={'1':.009,'2':.005,'16':.001}
        row,alternative,label=select_targeted([strict],[heuristic])
        self.assertEqual((row,alternative,label),(strict,1,'strict_deadline_lower_bound_straddle'))

    def test_validation_and_outcome_selected_candidates_are_rejected(self):
        for changed in [dict(source_scene_index=1),dict(group='B'),dict(selected_using_tail_outcome=True)]:
            row=candidate();row.update(changed)
            with self.assertRaises(ValueError):validate_candidate(row,'A',0)
        row=candidate();row['positive_capacity_legal_forward_actions']=[1,1]
        with self.assertRaises(ValueError):validate_candidate(row,'A',0)

    def setup_fixture(self,directory):
        root=Path(directory);replay=root/'existing';replay.mkdir();ref=replay/'A_scene000_m0050/reference';ref.mkdir(parents=True)
        source_plan=root/'source_plan.json';source_pair=root/'source_pair.json'
        base_job=dict(group='A',scenario_index=0)
        source_plan.write_text(json.dumps({'pairs':[dict(pair_id='A_scene000_m0050',base_job=base_job,checkpoint_paths=[])]}))
        source_pair.write_text(json.dumps({'records':[dict(F_tail_non_delay=12,whole_episode_violated_packets=2,whole_episode_eligible_packets=10)]}))
        (ref/'candidates.json').write_text(json.dumps({'general':[candidate()],'sensitive':[candidate()]}))
        (ref/'result.json').write_text(json.dumps({'terminal':True}))
        for name in ['terminal_index.sqlite','slot_summaries.json','trajectory.npz']:(ref/name).write_bytes(b'fixture-only')
        (replay/'plan.json').write_text(json.dumps({'pairs':[dict(pair_id='A_scene000_m0050',directory=str(ref.parent),source_plan=str(source_plan),source_pair_result=str(source_pair))]}))
        return root,replay,ref

    def test_plan_preserves_strata_and_hard_budget_without_running(self):
        with tempfile.TemporaryDirectory() as directory:
            root,replay,ref=self.setup_fixture(directory)
            result=make_plan(replay,root/'new',root/'cpu',max_pairs=12)
            self.assertEqual(result['planned_pairs'],2)
            self.assertEqual({r['stratum'] for r in result['pairs']},{'general','targeted'})
            self.assertFalse(result['calibration_write_enabled'])
            self.assertEqual(result['true_terminal_seconds'],500)
            self.assertTrue(result['reference_reused'])
            self.assertFalse((root/'new/pairs').exists())
            with self.assertRaises(ValueError):make_plan(replay,root/'too_many',root/'cpu',max_pairs=13)
            with self.assertRaises(ValueError):make_plan(replay,root/'budget_one',root/'cpu',max_pairs=1)
            with self.assertRaises(FileExistsError):make_plan(replay,root/'new',root/'cpu')

    def test_missing_targeted_is_reported_and_incomplete_reference_rejects(self):
        with tempfile.TemporaryDirectory() as directory:
            root,replay,ref=self.setup_fixture(directory)
            (ref/'candidates.json').write_text(json.dumps({'general':[candidate()],'sensitive':[]}))
            result=make_plan(replay,root/'new',root/'cpu')
            self.assertEqual(result['planned_pairs'],2)
            self.assertEqual(result['pairs'][1]['selection_basis'],'heuristic_urgency_not_proven_sensitive')
            # No eligible fresh fallback remains once the packet is overdue.
            stale=candidate();stale['hol']['decision_not_overdue']=False
            (ref/'candidates.json').write_text(json.dumps({'general':[stale],'sensitive':[]}))
            result2=make_plan(replay,root/'missing',root/'cpu')
            self.assertEqual(result2['planned_pairs'],1);self.assertEqual(len(result2['missing_strata']),1)
            (ref/'result.json').write_text(json.dumps({'terminal':False}))
            with self.assertRaises(ValueError):make_plan(replay,root/'incomplete',root/'cpu')

    def test_repaired_census_requires_bit_exact_reference_and_complete_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            root,replay,ref=self.setup_fixture(directory);repair=root/'repair';repair.mkdir()
            np.savez(ref/'trajectory.npz',state=np.array([[1.,2.]],np.float32),exogenous_rng_digest=np.array(['fixed']))
            np.savez(repair/'trajectory.npz',state=np.array([[1.,2.]],np.float32),exogenous_rng_digest=np.array(['fixed']))
            (repair/'candidates.json').write_text((ref/'candidates.json').read_text())
            result=make_plan(replay,root/'new',root/'cpu',census_overrides={'A:0':str(repair)})
            self.assertEqual(result['pairs'][0]['reference_directory'],str(ref))
            self.assertEqual(result['pairs'][0]['census_reference_directory'],str(repair))
            np.savez(repair/'trajectory.npz',state=np.array([[1.,3.]],np.float32),exogenous_rng_digest=np.array(['fixed']))
            with self.assertRaises(AssertionError):make_plan(replay,root/'changed',root/'cpu',census_overrides={'A:0':str(repair)})
            with self.assertRaises(ValueError):make_plan(replay,root/'validation',root/'cpu',census_overrides={'A:1':str(repair)})


if __name__=='__main__':unittest.main(verbosity=2)
