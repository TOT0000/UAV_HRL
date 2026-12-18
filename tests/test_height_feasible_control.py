"""Physical mapping, original observation normalization and differentiability."""
import unittest

import numpy as np
import torch

from centralized_movement import project_joint_action
from movement_control import (
    HEIGHT_FEASIBLE_ANTISAT, movement_control_metadata,
    normalize_movement_control_config, policy_to_feasible_command,
    vertical_antisaturation_loss,
)


class HeightFeasibleControlTest(unittest.TestCase):
    def setUp(self):
        self.bounds = np.tile([50., 150.], (16, 1))
        self.mask = np.ones(16, dtype=bool)

    def mapped(self, az, heights, **kwargs):
        action = np.zeros(48, dtype=np.float64)
        action[2::3] = az
        return policy_to_feasible_command(action, heights=np.broadcast_to(heights, (16,)),
            height_bounds=self.bounds, movement_mask=self.mask, **kwargs).reshape(16, 3)

    def test_exact_edges_interior_and_continuous_near_edges(self):
        cases = [(50., [0., .5, 1.]), (150., [-1., -.5, 0.]),
                 (100., [-1., 0., 1.]), (50.5, [-.25, .375, 1.]),
                 (149.5, [-1., -.375, .25])]
        for height, expected in cases:
            for raw, command in zip((-1., 0., 1.), expected):
                result = self.mapped(raw, height)
                np.testing.assert_array_equal(result[:, 2], command)
                future = height + 2*result[:, 2]
                self.assertTrue(((future >= 50) & (future <= 150)).all())
        left=self.mapped(.37,149.5-1e-6)[:,2]
        right=self.mapped(.37,149.5+1e-6)[:,2]
        self.assertLess(np.max(np.abs(left-right)),2e-6)

    def test_actual_nonuniform_bounds_and_duration(self):
        self.bounds = np.array([[40+i, 160+2*i] for i in range(16)],dtype=float)
        height=self.bounds[:,1]-.1
        result=self.mapped(1.,height,command_seconds=.5)
        np.testing.assert_allclose(result[:,2]*2,.2,atol=1e-12)
        np.testing.assert_allclose(height+result[:,2]*2*.5,self.bounds[:,1],atol=1e-12)

    def test_noise_domain_projection_and_inactive_neutral_commands(self):
        raw=np.tile([.31,1.2,1.7],16).astype(np.float32)
        self.mask[[0,3,7]]=False
        projected=project_joint_action(raw,movement_mask=self.mask)
        mapped=policy_to_feasible_command(projected,heights=np.full(16,150.),
            lower_bounds=self.bounds[:,0],upper_bounds=self.bounds[:,1],movement_mask=self.mask)
        np.testing.assert_array_equal(mapped.reshape(16,3)[:,:2],projected.reshape(16,3)[:,:2])
        np.testing.assert_array_equal(mapped.reshape(16,3)[~self.mask],np.tile([-1.,0.,0.],(3,1)))
        np.testing.assert_array_equal(mapped.reshape(16,3)[self.mask,2],0.)

    def test_numpy_torch_batch_parity_and_gradients(self):
        rng=np.random.default_rng(718)
        action=rng.uniform(-1,1,(4,48));heights=rng.uniform(50,150,(4,16))
        heights[0,:]=50.;heights[1,:]=150.;heights[2,:]=149.7
        mask=rng.integers(0,2,(4,16)).astype(bool)
        n=policy_to_feasible_command(action,heights=heights,height_bounds=self.bounds,movement_mask=mask)
        t=torch.tensor(action,dtype=torch.float64,requires_grad=True)
        result=policy_to_feasible_command(t,heights=heights,height_bounds=self.bounds,movement_mask=mask)
        np.testing.assert_allclose(n,result.detach().numpy(),rtol=0,atol=1e-12)
        result.sum().backward()
        grad=t.grad.reshape(4,16,3).numpy()
        np.testing.assert_array_equal(grad[:,:,:2],1.)
        self.assertTrue((grad[:,:,2]>0).all())

    def test_state_normalization_uses_each_uavs_real_bounds(self):
        self.bounds=np.array([[40+i,160+2*i] for i in range(16)],dtype=float)
        normalized=np.linspace(0,1,16)
        heights=self.bounds[:,0]+normalized*(self.bounds[:,1]-self.bounds[:,0])
        state=np.zeros(619,dtype=np.float64);state[6:16*17:17]=normalized
        raw=np.tile([.23,-.19,.61],16)
        explicit=policy_to_feasible_command(raw,heights=heights,height_bounds=self.bounds,movement_mask=self.mask)
        recovered=policy_to_feasible_command(torch.tensor(raw),state=torch.tensor(state),height_bounds=self.bounds,movement_mask=self.mask)
        np.testing.assert_allclose(explicit,recovered.numpy(),rtol=0,atol=1e-12)
        # Original float32 observations quantize normalized height. This is not
        # claimed to reconstruct arbitrary physical double coordinates exactly.
        physical_heights=np.full(16,159.123456789)
        self.bounds=np.tile([40.,160.],(16,1))
        state32=np.zeros(619,dtype=np.float32);state32[6:16*17:17]=(physical_heights-40)/120
        explicit=policy_to_feasible_command(raw.astype(np.float32),heights=physical_heights,height_bounds=self.bounds,movement_mask=self.mask)
        recovered=policy_to_feasible_command(torch.tensor(raw,dtype=torch.float32),state=torch.tensor(state32),height_bounds=self.bounds,movement_mask=self.mask)
        np.testing.assert_allclose(explicit,recovered.numpy(),rtol=0,atol=2e-5)

    def test_mapping_is_deliberately_not_idempotent_and_legacy_is_identity(self):
        raw=np.zeros(48,dtype=np.float32)
        first=policy_to_feasible_command(raw,heights=np.full(16,150.),height_bounds=self.bounds,movement_mask=self.mask)
        second=policy_to_feasible_command(first,heights=np.full(16,150.),height_bounds=self.bounds,movement_mask=self.mask)
        self.assertEqual(first[2],-.5);self.assertEqual(second[2],-.75)
        self.assertIs(policy_to_feasible_command(raw,movement_mask=None,variant='legacy'),raw)

    def test_malformed_geometry_state_and_mask_are_rejected(self):
        for height in (49.,151.):
            with self.assertRaisesRegex(ValueError,'in-bounds'):
                self.mapped(0.,height)
        with self.assertRaisesRegex(ValueError,'actual per-UAV'):
            policy_to_feasible_command(np.zeros(48),heights=np.full(16,100),movement_mask=self.mask)
        with self.assertRaisesRegex(ValueError,'mask'):
            policy_to_feasible_command(np.zeros((2,48)),heights=np.full((2,16),100),height_bounds=self.bounds,movement_mask=self.mask)
        with self.assertRaisesRegex(ValueError,'domain-projected'):
            self.mapped(1.1,100.)

    def test_pre_tanh_loss_only_active_vertical_and_zero_mask(self):
        logits=torch.zeros((2,48),dtype=torch.float64,requires_grad=True)
        with torch.no_grad():
            logits[:,2]=20.;logits[:,5]=-40.;logits[:,0]=100.
        mask=torch.zeros((2,16),dtype=torch.bool);mask[:,0]=True
        loss=vertical_antisaturation_loss(logits,mask,3.)
        self.assertEqual(loss.item(),17.**2)
        loss.backward()
        self.assertEqual(logits.grad[0,2].item(),17.)
        self.assertEqual(logits.grad[0,0].item(),0.)
        self.assertEqual(logits.grad[0,5].item(),0.)
        logits.grad=None
        zero=vertical_antisaturation_loss(logits,torch.zeros_like(mask),3.)
        self.assertEqual(zero.item(),0.);zero.backward()
        self.assertTrue(torch.equal(logits.grad,torch.zeros_like(logits)))

    def test_metadata_defaults_and_parameter_validation(self):
        legacy=movement_control_metadata({})
        self.assertEqual(legacy['movement_control_variant'],'legacy')
        self.assertEqual(legacy['movement_antisat_logit_limit'],3.)
        new=movement_control_metadata({'movement_control_variant':HEIGHT_FEASIBLE_ANTISAT},height_bounds=self.bounds)
        self.assertEqual(new['movement_height_bounds'],self.bounds.tolist())
        for values in ({'movement_antisat_beta':-1},{'movement_antisat_logit_limit':float('nan')},
                       {'movement_control_variant':'unknown'}):
            with self.assertRaises(ValueError):normalize_movement_control_config(values)


if __name__=='__main__':unittest.main()
