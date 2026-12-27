import unittest
import sys
import types
from unittest.mock import patch
import numpy as np
import torch
from .gpu_validation import scenarios,fault_masks,FaultSchedule,MaskedHistory,absolute_pose,replan,load_layouts,edge_candidates,TrialQueue,effective_worlds,oom_error,batch
from .gpu_observer_sampling import BatchedCameraHistory
from .map_routes import load_grid

class GPUScreenTests(unittest.TestCase):
    def test_deterministic_balanced_modes(self):
        a=scenarios(132,9,'mixed');self.assertEqual(a,scenarios(132,9,'mixed'))
        self.assertEqual(len({x['id'] for x in a}),132)
        self.assertEqual(len({x['mode'] for x in a}),22)
        self.assertEqual({x['board'] for x in a},{'exam','expert','random'})
    def test_faults_independent_and_repeated(self):
        rows=[dict(mode=m,fault_at_tick=20,duration_ticks=16) for m in ('camera','wifi','compound','repeat_camera','markers_00','markers_15')]
        c,w,m=fault_masks(rows,20,'cpu');self.assertEqual(c.tolist(),[True,False,True,True,False,False]);self.assertEqual(w.tolist(),[False,True,True,False,False,False]);self.assertEqual(m.tolist(),[15,15,15,15,0,15])
        for k in range(4):self.assertTrue(fault_masks(rows,20+45*k,'cpu')[0][3])
        self.assertFalse(fault_masks(rows,20+45*4,'cpu')[0][3]);self.assertEqual(fault_masks(rows,145,'cpu')[2].tolist(),[15]*6)
    def test_tensor_schedule_matches_reference(self):
        rows=scenarios(132,23,'mixed');schedule=FaultSchedule(rows,'cpu')
        for tick in range(225):
            for a,b in zip(schedule(tick),fault_masks(rows,tick,'cpu')):torch.testing.assert_close(a,b)
    def test_clean_history_matches_training(self):
        a=MaskedHistory(3,'cpu');b=BatchedCameraHistory(3,'cpu');gen=torch.Generator().manual_seed(2)
        for tick in range(40):
            pose=torch.randn(3,3,generator=gen)*.1;delay=torch.tensor([.01,.08,.14]);previous=torch.randn(3,8,generator=gen)
            x=a.update_masked(tick,pose,delay,previous,torch.ones(3,dtype=torch.bool));y=b.update(tick,pose,delay,previous)
            for u,v in zip(x[:4],y):torch.testing.assert_close(u,v)
        self.assertFalse(bool(a.overflow))
    def test_camera_loss_never_refreshes_timestamp(self):
        a=MaskedHistory(2,'cpu');pose=torch.zeros(2,3);delay=torch.tensor([.01,.01]);previous=torch.zeros(2,8)
        for tick in range(20):
            x=a.update_masked(tick,pose,delay,previous,torch.tensor([tick<3 or tick>=15,True]))
            if tick==10:self.assertEqual(x[3].tolist(),[False,True]);self.assertEqual(a.packet_tick[0,-1].item(),2)
            if tick==16:self.assertEqual(x[3].tolist(),[True,True]);self.assertEqual(a.packet_tick[0,-1].item(),15)
    def test_pose_transform(self):
        pose=absolute_pose(torch.tensor([[1.,0.,0.]]),torch.tensor([[.1,.2,np.pi/2]]));torch.testing.assert_close(pose,torch.tensor([[.1,.3,np.pi/2]]))
    def test_edge_replan_preserves_blue_and_rejects_far(self):
        g=np.full((5,5),2);g[0,0]=4;g[4,4]=3;g[1,0]=1
        p=replan(g,np.array([-.364,-.28,0.]),1)
        np.testing.assert_allclose(p[0],[-.364,-.28]);np.testing.assert_allclose(p[-1],[.28,-.28]);self.assertFalse(any(np.allclose(row,[-.28,.28]) for row in p[1:]))
        with self.assertRaises(ValueError):replan(g,np.array([-.40,-.28,0.]),1)
    def test_named_and_edge_layouts(self):
        layouts,poses=load_layouts(scenarios(6,12,'edge'));self.assertEqual(len(layouts),6)
        for layout,pose in zip(layouts,poses):
            self.assertAlmostEqual(float(np.max(np.abs(pose[:2]))),.364,places=5);self.assertEqual(layout.grid[layout.path[-1]],3);self.assertEqual(layout.path[0],layout.path[1])
    def test_actual_pair_batched_inference(self):
        from pathlib import Path
        from kkwak_core.latent_control import load_policy
        from kkwak_core.camera_observer import load_observer
        from .route_tensor_ops import batched_tokens
        from app.real_observer.model_pair import verify_pair
        pair=Path(__file__).resolve().parents[1]/'runs/local_train_joint6000/latest_pair'
        a,o=verify_pair(pair);actor=load_policy(a);observer=load_observer(o,a);torch.set_num_threads(1)
        seq=torch.zeros(16,12,15);ext=torch.zeros(16,3)
        with torch.inference_mode():
            state,offset,_=observer(seq,ext);pose=absolute_pose(offset,torch.zeros(16,3));route=torch.zeros(16,65,2);red=torch.zeros(16,25,2)
            tok=batched_tokens(pose[:,:2],pose[:,2],route,torch.full((16,),2),torch.ones(16,dtype=torch.long),red,torch.zeros(16,dtype=torch.long))
            h=state[:,None].expand(-1,4,-1);act=actor(h,tok)[0];single=torch.cat([actor(h[i:i+1],tok[i:i+1])[0] for i in range(16)])
        self.assertTrue(torch.isfinite(act).all());torch.testing.assert_close(act,single,atol=1e-5,rtol=1e-5)
class RollingPoolTests(unittest.TestCase):
    def test_requested_limit_and_oom_classification(self):
        self.assertEqual(effective_worlds(7680,7680),7680)
        self.assertEqual(effective_worlds(6000,7680),6000)
        self.assertEqual(effective_worlds(8000,128),128)
        self.assertTrue(oom_error(RuntimeError('CUDA_ERROR_OUT_OF_MEMORY')))
        self.assertFalse(oom_error(RuntimeError('Warp capacity overflow')))
        with self.assertRaises(ValueError):effective_worlds(0,2)

    def test_queue_refills_and_tail(self):
        q=TrialQueue(7680,3840)
        self.assertEqual(q.finish(779),779);self.assertEqual(q.started,4619)
        self.assertEqual(q.finish(3000),3000);self.assertEqual(q.pending,61)
        self.assertEqual(q.finish(100),61);self.assertEqual(q.pending,0)
        self.assertEqual(q.finish(3801),0);self.assertEqual(q.completed,7680)
        with self.assertRaises(RuntimeError):q.finish(1)

    def test_individual_fault_clock_and_new_trial_id(self):
        rows=[dict(mode='camera',fault_at_tick=2,duration_ticks=3),dict(mode='wifi',fault_at_tick=2,duration_ticks=3),dict(mode='markers_00',fault_at_tick=2,duration_ticks=3)]
        schedule=FaultSchedule(rows,'cpu')
        c,w,m=schedule(torch.tensor([3,0]),torch.tensor([0,2]));self.assertEqual(c.tolist(),[True,False]);self.assertEqual(m.tolist(),[15,15])
        c,w,m=schedule(torch.tensor([0,3]),torch.tensor([1,2]));self.assertEqual(w.tolist(),[False,False]);self.assertEqual(m.tolist(),[15,0])
        c,w,m=schedule(torch.tensor([2,128]),torch.tensor([1,2]));self.assertEqual(w.tolist(),[True,False]);self.assertEqual(m.tolist(),[15,15])

    def test_history_reset_clears_pending_and_preserves_other_slot(self):
        a=MaskedHistory(2,'cpu');p=torch.ones(2,3);previous=torch.ones(2,8);cap=torch.ones(2,dtype=torch.bool)
        for tick in range(6):a.update_masked(tick,p,torch.tensor([.08,.08]),previous,cap)
        old={k:getattr(a,k)[1].clone() for k in ('pending_tick','packet_tick','row_pose','row_action','row_valid')}
        a.reset_slots(torch.tensor([0]));self.assertTrue((a.pending_tick[0]==-1).all());self.assertTrue((a.packet_tick[0]==-1).all());self.assertFalse(a.row_valid[0].any())
        for k,v in old.items():torch.testing.assert_close(getattr(a,k)[1],v)
        x=a.update_masked(6,p*2,torch.tensor([.08,.08]),previous*0,cap)
        self.assertFalse(x[3][0]);self.assertTrue(x[3][1]);self.assertFalse(x[0][0].any())
        a.update_masked(7,p*2,torch.tensor([.08,.08]),previous*0,cap)
        x=a.update_masked(8,p*2,torch.tensor([.08,.08]),previous*0,cap)
        self.assertTrue(x[3][0]);self.assertEqual(a.packet_tick[0,-1].item(),6);torch.testing.assert_close(x[2][0],p[0]*2)

    def test_full_scheduler_with_fake_cpu_physics(self):
        # Executes production batch() with the real camera, route, counter and
        # recycling logic; only Warp plant and model inference are mocked.
        from .diverse_layouts import Layout
        fake=types.ModuleType(__package__+'.warp_latent_routes');wp=types.ModuleType('warp');wp.synchronize_device=lambda _:None
        resets=[]
        class World:
            def __init__(self,n,device,seed,**kw):
                self.motor_v6=True;self.legacy=False;self.command_step=0;self.wp_device='cpu';self.ids=torch.arange(n);self.all_worlds=torch.ones(n,dtype=torch.bool);self.layout_order=torch.arange(kw['map_bank_size']);self.next_layout=torch.zeros((),dtype=torch.long);self.layout_id=torch.zeros(n,dtype=torch.long)
                self._fill_layout_table(seed,kw['map_bank_size']);self.qpos=torch.zeros(n,15);self.position=torch.zeros(n,2);self.yaw=torch.zeros(n);self.route=torch.zeros(n,65,2);self.red=torch.zeros(n,25,2);self.grid=torch.zeros(n,25,dtype=torch.long);self.length=torch.ones(n,dtype=torch.long);self.index=torch.ones_like(self.length);self.red_count=torch.zeros_like(self.length);self.visited=torch.zeros_like(self.length);self.steps=torch.zeros_like(self.length)
                self.neutral_deg=torch.full((8,),90.);self.scale_deg=torch.full((8,),40.);self.neutral=torch.zeros(8);self.lo=torch.full((8,),-2.);self.hi=torch.full((8,),2.);self.accepted_deg=torch.full((n,8),90.);self.previous=torch.zeros(n,8);self.play_target=torch.zeros(n,8);self.warp_targets=torch.zeros(n,8);self.zero_offset=torch.zeros(n,8);self.play_width=torch.zeros(n,8);self.touches=torch.zeros(n);self.warp_touches=self.touches
            def tensor(self,v,dtype=torch.float32):return torch.as_tensor(v,dtype=dtype)
            def reset(self,mask):
                ids=self.ids[mask];start=int(self.next_layout);trial=self.layout_order[start:start+len(ids)];self.next_layout+=len(ids);self.layout_id[ids]=trial;self.route[ids]=self.route_bank[trial];self.red[ids]=self.red_bank[trial];self.length[ids]=self.layout_sizes[trial,0];self.red_count[ids]=self.layout_sizes[trial,1];self.grid[ids]=self.grid_bank[trial];self.index[ids]=1;self.visited[ids]=0;self.steps[ids]=0;self.previous[ids]=0;self.accepted_deg[ids]=90;self.play_target[ids]=0;resets.extend(trial.tolist())
            def _physics_chunk(self):self.steps+=1
            def _observe(self):
                # Even trials fall after one tick; odd trials reach timeout.
                fall=(self.layout_id%2==0)&(self.steps>=4)
                return self.position.clone(),self.yaw.clone(),torch.zeros(len(self.ids),38),torch.zeros(len(self.ids)),fall
            def capacity_failures(self):return False
        fake.WarpRoutes=World
        g=np.full((5,5),2);g[4,4]=3
        rows=[dict(id=i,seed=i,mode='camera',board='random',fault_at_tick=1,duration_ticks=2) for i in range(9)]
        layouts=[Layout(g,(2,2),[(2,2),(2,3),(4,4)],'open') for _ in rows]
        def observer(seq,ext):return torch.zeros(len(seq),38),torch.zeros(len(seq),3),None
        def actor(h,t):return torch.zeros(len(h),8),None
        checkpoints=[]
        with patch.dict(sys.modules,{'warp':wp,fake.__name__:fake}),patch(__package__+'.gpu_validation.load_layouts',return_value=(layouts,np.zeros((len(rows),3),np.float32))),patch('torch.cuda.synchronize'),patch('torch.cuda.mem_get_info',return_value=(1,2)),patch('torch.cuda.max_memory_allocated',return_value=0):
            result,meta=batch(rows,actor,observer,torch.device('cpu'),.16,2,'eager',worlds=3,checkpoint=lambda b:checkpoints.extend(b))
        self.assertEqual(resets,list(range(9)));self.assertEqual([r['id'] for r in result],list(range(9)))
        self.assertEqual(meta['slot_reuses'],6);self.assertEqual(meta['worlds'],3);self.assertEqual(len(checkpoints),9)
        for r in result:
            self.assertEqual(r['ticks'],1 if r['id']%2==0 else 4)
            self.assertEqual(r['status'],'fall' if r['id']%2==0 else 'time_limit')
            self.assertEqual(r['camera_fault_ticks'],0 if r['id']%2==0 else 2)
        self.assertLess(meta['pool_ticks'],12)

class EdgePreparationTests(unittest.TestCase):
    def test_reported_disconnected_boundary(self):
        g=np.array([[1,2,2,1,2],[2,1,1,2,1],[2,1,2,4,3],[1,2,1,2,1],[2,1,2,1,2]],dtype=np.int8)
        self.assertEqual(edge_candidates(g),[])

    def test_exact_15360_trial_configuration(self):
        from .diverse_layouts import make_bank, MAX_ROUTE
        rows=scenarios(15360,92061211,'mixed')
        randoms=[r for r in rows if r['board']=='random']
        bank=make_bank(len(randoms),rows[0]['seed'])
        original={r['id']:l for r,l in zip(randoms,bank)}
        layouts,poses=load_layouts(rows)
        self.assertEqual(len(layouts),15360)
        self.assertEqual(len({r['id'] for r in rows}),15360)
        self.assertEqual(sum(r['mode']=='edge' for r in rows),698)
        for r,l,pose in zip(rows,layouts,poses):
            if r['mode']=='edge':
                self.assertTrue(edge_candidates(l.grid))
                self.assertEqual(l.path[0],l.path[1])
                self.assertEqual(l.grid[l.start],2)
                self.assertEqual(l.grid[l.path[-1]],3)
                self.assertLessEqual(len(l.path),MAX_ROUTE)
                self.assertAlmostEqual(float(np.max(np.abs(pose[:2]))),.364,places=5)
                blues={tuple(p) for p in np.argwhere(l.grid==4)}
                self.assertTrue(blues.issubset(set(l.path[:-1])))
            if r['board']=='random':
                old=original[r['id']]
                self.assertEqual(l.family,old.family)
                if not r['edge_layout_resamples']:
                    np.testing.assert_array_equal(l.grid,old.grid)
                else:
                    self.assertEqual(r['mode'],'edge')
                    self.assertFalse(edge_candidates(old.grid))
        rows2=scenarios(15360,92061211,'mixed');layouts2,poses2=load_layouts(rows2)
        self.assertEqual(rows,rows2)
        np.testing.assert_array_equal(poses,poses2)
        self.assertEqual([l.path for l in layouts],[l.path for l in layouts2])

    def test_random_resample_is_bounded_and_not_used_for_named_board(self):
        from .diverse_layouts import Layout
        bad=np.array([[1,2,2,1,2],[2,1,1,2,1],[2,1,2,4,3],[1,2,1,2,1],[2,1,2,1,2]],dtype=np.int8)
        layout=Layout(bad,(2,2),[(2,2),(2,3),(2,4)],'dense')
        row=dict(id=42,seed=123,mode='edge',board='random')
        with patch(__package__+'.diverse_layouts.make_bank',return_value=[layout]*8),patch(__package__+'.diverse_layouts.sample_board',return_value=layout) as sampler,patch(__package__+'.diverse_layouts.heldout_keys',return_value=set()),patch(__package__+'.diverse_layouts.reserved_evaluation_keys',return_value=set()):
            with self.assertRaisesRegex(ValueError,'trial=42.*resamples=128'):load_layouts([row])
            self.assertEqual(sampler.call_count,128)
        row['board']='exam'
        with patch(__package__+'.map_routes.load_grid',return_value=bad),patch(__package__+'.map_routes.policy_route',return_value=layout.path),patch(__package__+'.diverse_layouts.sample_board') as sampler:
            with self.assertRaisesRegex(ValueError,'board=exam.*resamples=0'):load_layouts([row])
            sampler.assert_not_called()

if __name__=='__main__':unittest.main()
