import unittest

import torch

from on_isleme.modeller.uzman_v4 import denge, kontrast, zor_kayip


class SonDeney(unittest.TestCase):
    def test_denge(self):
        self.assertGreater(denge(70,30,10),0.5)
        self.assertLess(denge(70,10,30),0.5)
        self.assertEqual(denge(0,0,0),0.5)

    def test_zor_negatif(self):
        x=torch.tensor([[4.,0,0],[0,4.,0],[0,4.,0],[0,0,4.]],requires_grad=True)
        zor_kayip((x,torch.zeros_like(x)),torch.tensor([1,1,1,2]),.5).backward()
        self.assertGreater(x.grad[0,0],0)
        self.assertEqual(x.grad[1:].abs().sum(),0)

    def test_kontrast(self):
        y=torch.tensor([0,0,1,1])
        z=torch.tensor([[1.,0],[1.,0],[0.,1],[0.,1]])
        self.assertLess(kontrast(z,y),kontrast(z[[0,2,1,3]],y))
        self.assertEqual(kontrast(z[:2],torch.tensor([0,1])),0)
