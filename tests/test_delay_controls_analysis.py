import unittest
import copy
import json
from pathlib import Path
import tempfile

from diagnostics.analyze_delay_critic_controls import (
    paired_interval,paired_snapshot_effect,common_objective_cells,select_outcome,validate_result,sha,
)


class PairedAnalysisTests(unittest.TestCase):
    def test_paired_constant_effect_is_preserved_by_crossed_resampling(self):
        cells = [dict(seed=seed, scenario_index=scene, effect=2.) for seed in [11, 12, 13] for scene in [1, 2, 4]]
        result = paired_interval(cells, 'effect')
        self.assertEqual(result['value'], 2.)
        self.assertEqual(result['ci95_exploratory'], [2., 2.])
        self.assertEqual(result['paired_experiment_seeds'], 3)
        self.assertEqual(result['heldout_source_scenes'], 3)

    def test_pairing_does_not_weight_a_seed_more_heavily(self):
        cells = [dict(seed=seed, scenario_index=scene, effect=effect) for seed, effect in [(1, -3.), (2, 0.), (3, 6.)] for scene in [4, 5, 6]]
        self.assertEqual(paired_interval(cells, 'effect')['value'], 1.)

    def test_duplicate_and_missing_seed_scene_cells_are_rejected(self):
        cells=[dict(seed=s,scenario_index=c,effect=1.) for s in (1,2,3) for c in (1,2,4)]
        with self.assertRaisesRegex(ValueError,'duplicate'):
            paired_interval(cells+[cells[0]],'effect')
        with self.assertRaisesRegex(ValueError,'missing'):
            paired_interval(cells[1:],'effect')

    def test_none_uses_same_state_valid_intersection_without_zero_imputation(self):
        a=[dict(snapshot_id=str(i),scenario_index=1,spearman=v) for i,v in enumerate((None,.8,.5,.3))]
        b=[dict(snapshot_id=str(i),scenario_index=1,spearman=v) for i,v in enumerate((.1,.2,None,.1))]
        r=paired_snapshot_effect(a,b,1,'spearman')
        self.assertEqual(r['valid_snapshot_pairs'],2)
        self.assertAlmostEqual(r['value'],.4)
        self.assertEqual(r['excluded_snapshot_ids'],['0','2'])

    def test_unavailable_scene_is_excluded_for_all_seeds_and_reported(self):
        cells=[dict(seed=s,scenario_index=c,effect=2.) for s in (1,2,3) for c in (1,2,4)]
        cells[0]['effect']=None
        r=paired_interval(cells,'effect')
        self.assertEqual(r['excluded_scenes_unavailable_metric'],[1])
        self.assertEqual(r['heldout_source_scenes'],2)
        self.assertEqual(r['ci95_exploratory'],[2.,2.])

    def test_selector_uses_full_episode_ee_and_names_group_original_reward(self):
        selected=dict(candidate_id='actor',scenario_index=1)
        actual=dict(complete_ee_mbit_per_j=.0002,episode_B_mbit=200.,episode_energy_j=1e6,
                    B_mbit=1.,energy_j=1.,dvp=.1,system_violated_packets=1,system_eligible_packets=10,
                    fov_quality=.5,prefix_reward=20.,reward_sum=-2.)
        r=select_outcome({('A','snap','actor'):actual},'A','snap',selected,1,'always_actor')
        self.assertEqual(r['complete_ee_bit_per_j'],200.)
        self.assertEqual(r['B_mbit'],200.)
        self.assertEqual(r['original_group_full_reward'],18.)
        self.assertNotIn('common_full_reward',r)

    def test_h1_main_contrast_uses_common_objective_not_alternative_reward_units(self):
        snapshots=[dict(snapshot_id=str(i),scenario_index=1,spearman=.5,top1_correct=1.,selection_regret=2.) for i in range(4)]
        first={'validation_common_original_objective':{'snapshots':snapshots},
               'validation':{'snapshots':[dict(r,selection_regret=10000.) for r in snapshots]}}
        second={'validation_common_original_objective':{'snapshots':copy.deepcopy(snapshots)},
                'validation':{'snapshots':[dict(r,selection_regret=.001) for r in snapshots]}}
        rows=common_objective_cells(first,second,[1],group='A',seed=1,condition='mc_episode_ratio',baseline='mc_fixed')
        self.assertEqual(rows[0]['delta_selection_regret'],0.)
        self.assertEqual(rows[0]['delta_spearman'],0.)


class ExecutionEligibilityTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        self.job=self.root/'critics'/'A_1_td_fixed'
        self.evidence=self.job/'execution_evidence'
        self.evidence.mkdir(parents=True)
        self.runtime=self.root/'runtime'
        (self.runtime/'torch').mkdir(parents=True)
        (self.runtime/'torch'/'__init__.py').write_text('CPU fixture',encoding='utf8')
        package={str(self.runtime/'torch'/'__init__.py'):sha(self.runtime/'torch'/'__init__.py')}
        fr=[]
        train=[]
        for scene in (1,2,4):
            for time in (50,150,300,450):
                for candidate in ('actor','random_1','random_2','random_3','random_4'):
                    fr.append(dict(snapshot_id=f'A_s{scene}_t{time}',candidate_id=candidate,scenario_index=scene))
                    train.append(dict(snapshot_id=f'T_s{scene}_t{time}',candidate_id=candidate,scenario_index=scene))
        self.plan=dict(steps=4000,execution_runtime=dict(path=str(self.runtime),torch_version='2.13.0+cpu',selected_package_sha256=package))
        self.gp=dict(first_rows=dict(validation=fr,train=train),train=dict(sha256='train'),validation=dict(sha256='validation'),schedules={'1':{'sha256':'schedule'}})
        self.dump(self.root/'plan.json',self.plan)
        def snapshots(rows):
            return [dict(snapshot_id=s,scenario_index=next(r['scenario_index'] for r in rows if r['snapshot_id']==s),
                         selection_regret=1.,top1_correct=0.,spearman=.1)
                    for s in sorted({r['snapshot_id'] for r in rows})]
        observations=[]; predictions=[]
        for step in range(0,4001,200):
            observations.append(dict(step=step,validation={'snapshots':snapshots(fr)},
                                     validation_common_original_objective={'snapshots':snapshots(fr)},train={'snapshots':snapshots(train)}))
            predictions.extend(dict(**r,step=step,predicted_q1=1.,return_own=2.,return_common=2.) for r in fr)
        self.result=dict(status='COMPLETED',optimizer_steps=4000,group='A',seed=1,condition='td_fixed',
                         plan_sha256=sha(self.root/'plan.json'),source_checkpoint_unchanged=True,actor_updates=0,routing_updates=0,
                         production_state_loaded_for_resume=False,data_sha256={'train':'train','validation':'validation'},schedule_sha256='schedule',
                         observations=observations,validation_predictions=predictions,torch_version='2.13.0+cpu',cpu_only=True)
        program=['run_delay_critic_controls.py','--output-dir',str(self.root),'--phase','job','--group','A','--seed','1','--condition','td_fixed']
        self.process=dict(exit_code=0,unsigned_exit_code=0,command=['python','cpu_diagnosis_launcher.py','--runtime',str(self.runtime),'--',*program])
        self.proof=dict(**self.plan['execution_runtime'],torch_file=str(self.runtime/'torch'/'__init__.py'),cuda_compiled=False,torch_version_cuda=None,program=program)
        self.dump(self.evidence/'process_result.json',self.process)
        self.dump(self.job/'runtime_proof.json',self.proof)
        (self.evidence/'stderr.log').write_text('',encoding='utf8')

    @staticmethod
    def dump(path,value):
        path.write_text(json.dumps(value),encoding='utf8')

    def verify(self,result=None):
        return validate_result(self.root,self.plan,self.gp,'A',1,'td_fixed',self.result if result is None else result)

    def test_valid_wrapped_cpu_child_is_eligible(self):
        self.assertGreaterEqual(len(self.verify()),3)

    def test_completed_json_does_not_override_native_exit_or_fatal_stderr(self):
        self.process['exit_code']=-1073741819
        self.dump(self.evidence/'process_result.json',self.process)
        with self.assertRaisesRegex(ValueError,'exit cleanly'):
            self.verify()
        self.process['exit_code']=0
        self.dump(self.evidence/'process_result.json',self.process)
        (self.evidence/'stderr.log').write_text('Windows fatal exception: access violation',encoding='utf8')
        with self.assertRaisesRegex(ValueError,'fatal evidence'):
            self.verify()

    def test_wrong_runtime_or_job_identity_is_rejected(self):
        self.proof['cuda_compiled']=True
        self.dump(self.job/'runtime_proof.json',self.proof)
        with self.assertRaisesRegex(ValueError,'CPU runtime'):
            self.verify()
        self.proof['cuda_compiled']=False
        self.proof['program'][-1]='mc_fixed'
        self.dump(self.job/'runtime_proof.json',self.proof)
        with self.assertRaisesRegex(ValueError,'identity'):
            self.verify()

    def test_missing_duplicate_final_prediction_and_schedule_are_rejected(self):
        incomplete=copy.deepcopy(self.result)
        incomplete['validation_predictions'].pop()
        with self.assertRaisesRegex(ValueError,'prediction grid'):
            self.verify(incomplete)
        duplicate=copy.deepcopy(self.result)
        duplicate['validation_predictions'].append(duplicate['validation_predictions'][-1])
        with self.assertRaisesRegex(ValueError,'duplicate'):
            self.verify(duplicate)
        wrong=copy.deepcopy(self.result);wrong['schedule_sha256']='other'
        with self.assertRaisesRegex(ValueError,'schedule'):
            self.verify(wrong)


if __name__ == '__main__':
    unittest.main()
