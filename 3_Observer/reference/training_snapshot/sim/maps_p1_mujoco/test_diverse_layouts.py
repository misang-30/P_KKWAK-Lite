import unittest
import numpy as np
import torch
from .diverse_layouts import make_bank, pack_bank, audit, board_key, heldout_keys, FAMILIES, centers
from .route_tensor_ops import batched_tokens, board_progress

class DiverseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bank=make_bank(4096,822376)

    def test_bank(self):
        excluded=heldout_keys(); keys=set()
        for x in self.bank:
            g=x.grid; path=x.path; start=x.start
            self.assertNotIn(board_key(g),excluded)
            key=(g.tobytes(),start); self.assertNotIn(key,keys); keys.add(key)
            self.assertEqual(path[0],start); self.assertEqual(g[start],2)
            self.assertEqual(g[path[-1]],3)
            self.assertTrue(all(g[p] not in (1,3) for p in path[:-1]))
            self.assertTrue(all(tuple(p) in path for p in np.argwhere(g==4)))
            self.assertTrue(all(abs(a[0]-b[0])+abs(a[1]-b[1])==1 for a,b in zip(path,path[1:])))
        a=audit(self.bank)
        self.assertEqual(a['unique_board_start'],4096)
        self.assertEqual(a['start_cells'],25); self.assertEqual(a['goal_cells'],25)
        self.assertEqual(set(a['families']),set(FAMILIES))
        self.assertEqual(set(a['families'].values()),{512})
        self.assertGreater(a['route_steps']['max'],3)
        self.assertGreaterEqual(a['revisit_maps'],512)

    def test_pack_reproducibility_and_validation_split(self):
        a=make_bank(32,1); b=make_bank(32,1)
        for p,q in zip(pack_bank(a),pack_bank(b)): np.testing.assert_array_equal(p,q)
        keys={board_key(x.grid) for x in self.bank}
        validation=make_bank(128,190191,excluded=keys)
        self.assertFalse(keys & {board_key(x.grid) for x in validation})

    def test_full_route_and_nearest_four(self):
        x=max(self.bank,key=lambda x:len(x.path)); r,red,sizes,_,_=pack_bank([x])
        ix=8; pos=torch.tensor(r[:,ix-1]); yaw=torch.zeros(1)
        t=batched_tokens(pos,yaw,torch.tensor(r),torch.tensor(sizes[:,0]),torch.tensor([ix]),torch.tensor(red),torch.tensor(sizes[:,1]))
        self.assertEqual(t.shape,(1,8,8))
        np.testing.assert_allclose(t[0,:4,:2].numpy(),(r[0,ix:ix+4]-pos.numpy())/.1,atol=1e-6)
        order=np.argsort(((red[0,:sizes[0,1]]-pos.numpy())**2).sum(axis=1),kind='stable')[:4]
        np.testing.assert_allclose(t[0,4:4+len(order),:2].numpy(),(red[0,order]-pos.numpy())/.1,atol=1e-6)
        for count in (0,1,12):
            out=batched_tokens(pos,yaw,torch.tensor(r),torch.tensor(sizes[:,0]),torch.tensor([sizes[0,0]-1]),torch.tensor(red),torch.tensor([count]))
            self.assertEqual(int(out[0,:4,-1].sum()),1)
            self.assertEqual(int(out[0,4:,-1].sum()),min(count,4))

    def test_blue_once_early_green_red_and_boundary(self):
        g=torch.full((1,25),2); g[0,1]=4; g[0,2]=4; g[0,3]=3; g[0,4]=1
        v=torch.zeros(1,dtype=torch.long)
        def step(p):
            nonlocal v
            v,*flags=board_progress(torch.tensor(p).reshape(1,2),g,v)
            return [bool(a.item()) for a in flags]
        self.assertEqual(step(centers([(0,3)])),[False,False,True,False,False])
        self.assertEqual(step(centers([(0,1)])),[False,False,False,True,False])
        self.assertEqual(step(centers([(0,1)])),[False,False,False,False,False])
        self.assertEqual(step(centers([(0,2)])),[False,False,False,True,True])
        self.assertEqual(step(centers([(0,3)])),[False,False,False,False,True])
        self.assertEqual(step(centers([(0,4)])),[False,True,False,False,True])
        self.assertEqual(step([.36,0]),[True,False,False,False,True])

if __name__=='__main__': unittest.main()
