import torch
import math

from Descriptions import JointDescription, JointObservation

class JointObservationEncoder(torch.nn.Module):
    def __init__(self, inDim:int, outDim:int):
        super().__init__()

        self._l1 = torch.nn.Linear(
            in_features  = inDim,
            out_features = outDim
        )
        self._ac1 = torch.nn.ELU()

    def forward(self, x:torch.Tensor) -> torch.Tensor:
        return self._ac1(
            self._l1(x)
        )
        
class JointDescriptionEncoder(torch.nn.Module):
    def __init__(self, inDim:int, hiddenDim:int, outDim:int):
        super().__init__()

        self._l1 = torch.nn.Linear(
            in_features  = inDim,
            out_features = hiddenDim
        )
        self._l1LayerNorm  = torch.nn.LayerNorm()
        self._l1Activation = torch.nn.ELU()

        self._l2 = torch.nn.Linear(
            in_features  = hiddenDim,
            out_features = outDim
        )
        self._l2Tanh    = torch.nn.Tanh()

    def forward(self, x:torch.Tensor) -> torch.Tensor:
        return self._l2Tanh(
            input = self._l2(
                input = self._l1Activation(
                    input = self._l1LayerNorm(
                        input = self._l1(
                            input = x
                        )
                    )
                )
            )
        )

class JointEncoder(torch.nn.Module):
    def __init__(self, observationDim:int, descriptionDim:int, slotDim:int = 64, valueDim = 4, descriptionHiddenDim:int = 64, tauInit:float = 1.0, tauMin:float = 0.015):
        super().__init__()
        
        self._jointObservationEncoder = JointObservationEncoder(
            inDim  = observationDim,
            outDim = valueDim
        )
        self._jointDescriptionEncoder = JointDescriptionEncoder(
            inDim     = descriptionDim,
            hiddenDim = descriptionHiddenDim,
            outDim    = slotDim
        )

        self._tauMin = tauMin
        self._logTau = torch.nn.Parameter(
            data = torch.tensor(
                data = [math.log(tauInit - tauMin)]
            )
        )

        self._outDim = slotDim * valueDim

    def _getTau(self) -> torch.Tensor:
        return torch.exp(input = self._logTau) + self._tauMin

    def forward(self, jointObservation:torch.Tensor, jointDescription:torch.Tensor, jointMask:torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        zDescription = torch.softmax(
            input = self._jointDescriptionEncoder(x = jointDescription) / self._getTau(),
            dim   = -1
        )
        zObservation = self._jointObservationEncoder(x = jointObservation)

        z = zDescription.unsqueeze(dim = -1) * zObservation.unsqueeze(dim = -2)
        z = z.flatten(start_dim = -2)

        zJoints = torch.sum(
            input = z * jointMask.unsqueeze(dim = -1).to(dtype = z.dtype),
            dim   = -2 
        )

        return zJoints, zDescription, zObservation