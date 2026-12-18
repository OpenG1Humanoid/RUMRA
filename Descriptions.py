import torch

class JointDescription():
    def __init__(self, dim:int):
        self._tensor = torch.tensor(
            shape = dim,
            dtype = torch.float32
        )
        

class JointObservation():
    def __init__(self, dim:int = 3):
        self._tensor = torch.tensor(
            shape = dim,
            dtype = torch.float32
        )


    


