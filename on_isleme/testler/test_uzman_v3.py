import unittest

import torch

from on_isleme.modeller.uzman_v3 import kayip_kur, odak_kaybi


class OdakTesti(unittest.TestCase):
    def setUp(self):
        self.k = kayip_kur([10,10,10])

    def ek(self, z, g):
        cikti = (torch.tensor([z],dtype=torch.float32), torch.zeros(1,3))
        y = torch.tensor([0])
        return (odak_kaybi(cikti,y,self.k,torch.tensor([g],dtype=torch.float32))
                - self.k(cikti,y)).item()

    def test_zor_menenjiyom(self):
        g = [0,6,0]
        self.assertGreater(self.ek([0,5,0], g), self.ek([5,0,0],g))

    def test_yanlis_ogretmen_reddedilir(self):
        z = [0,1,0]
        self.assertAlmostEqual(self.ek(z,[0,6,0]),self.ek(z,[0,0,0]))
        self.assertGreater(self.ek(z,[6,0,0]), self.ek(z,[0,6,0]))
