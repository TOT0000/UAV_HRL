"""Actual routing-slot seam: new costs may not remove physical candidates."""
import sys
from pathlib import Path
import unittest
from unittest import mock
from types import SimpleNamespace
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from HRL_task_aware import _run_routing_slot
from Packet_scheduler_v1 import PacketEngine
from Simulator import Simulator
from episode_rate_global import EpisodeRateLedger
from rng_contract import NamedRNGStreams


class Captured(Exception):pass


def capture_empty_masks(mode):
    env=Simulator(16,rng_streams=NamedRNGStreams(2026120917))
    env.num_GT=2;env.reset_environment();env.source_uavs=set()
    engine=PacketEngine(16,step_time=.25)
    captured={}
    def select(_router,states,masks,**kwargs):
        captured.update({uid:np.asarray(mask).copy() for uid,mask in masks.items()})
        raise Captured()
    with mock.patch('HRL_task_aware._select_routing_actions',side_effect=select):
        try:
            _run_routing_slot(env,engine,SimpleNamespace(lambda_cost=1.,episode_rate_K_route=1.),None,None,
                current_time=0.,done=False,delay_bound_steps=20,violation_stats={},epsilon=0.,write_replay=False,
                traffic_rate_overrides={'FOV':0.,'COM':0.},mutual_next_hop_guard=True,
                episode_rate_ledger=EpisodeRateLedger() if mode=='episode_rate_global' else None)
        except Captured:pass
    return captured


class PreselectionPhysicsTests(unittest.TestCase):
    def test_global_cost_mode_preserves_empty_sender_preselection_candidates(self):
        legacy=capture_empty_masks('legacy');rate=capture_empty_masks('episode_rate_global')
        self.assertEqual(set(legacy),set(range(16)))
        self.assertTrue(any(np.count_nonzero(mask)>1 for mask in legacy.values()))
        for uid in legacy:
            np.testing.assert_array_equal(rate[uid],legacy[uid],err_msg=f'empty sender {uid}: cost mode removed a physical candidate')


if __name__=='__main__':unittest.main(verbosity=2)
