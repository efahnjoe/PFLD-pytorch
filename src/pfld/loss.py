import torch
from torch import nn
import math

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class PFLDLoss(nn.Module):
    """PFLD loss combining landmark L2 loss with attribute and angle weights."""

    def __init__(self):
        super(PFLDLoss, self).__init__()

    def forward(
        self,
        attribute_gt,
        landmark_gt,
        euler_angle_gt,
        angle,
        landmarks,
    ):
        """
        Args:
            attribute_gt: Binary attributes (batch, 6)
            landmark_gt: Ground truth landmarks (batch, 196)
            euler_angle_gt: Ground truth Euler angles in degrees (batch, 3)
            angle: Predicted Euler angles in radians (batch, 3)
            landmarks: Predicted landmarks (batch, 196)

        Returns:
            weighted_loss: Loss weighted by attribute and angle
            l2_loss: Unweighted L2 loss for monitoring
        """
        # Convert Euler angles from degrees to radians
        euler_angle_gt_rad = euler_angle_gt * (math.pi / 180.0)
        weight_angle = torch.sum(1 - torch.cos(angle - euler_angle_gt_rad), axis=1)
        weight_angle = torch.clamp(weight_angle, min=1.0)

        attributes_w_n = attribute_gt[:, 1:6].float()

        # Compute inverse frequency weights for rare attributes.
        # Cap at 10.0 to prevent gradient domination by rare attributes.
        mat_ratio = torch.mean(attributes_w_n, axis=0)
        mat_ratio = torch.Tensor(
            [min(1.0 / x, 10.0) if x > 0 else 1.0 for x in mat_ratio]
        ).to(device)

        # Weight = 1.0 (base) + sum(attr * inverse_freq), capped at 10.0
        weight_attribute = torch.clamp(
            torch.sum(attributes_w_n.mul(mat_ratio), axis=1) + 1.0,
            max=10.0,
        )

        l2_distant = torch.mean(
            (landmark_gt - landmarks) * (landmark_gt - landmarks), axis=1
        )
        return torch.mean(weight_angle * weight_attribute * l2_distant), torch.mean(
            l2_distant
        )


def smoothL1(y_true, y_pred, beta=1):
    """
    Smooth L1 loss (Huber loss).

    Args:
        y_true: Ground truth values
        y_pred: Predicted values
        beta: Threshold where loss transitions from L2 to L1
    """
    mae = torch.abs(y_true - y_pred)
    loss = torch.sum(
        torch.where(mae > beta, mae - 0.5 * beta, 0.5 * mae**2 / beta), axis=-1
    )
    return torch.mean(loss)


def wing_loss(y_true, y_pred, w=10.0, epsilon=2.0, N_LANDMARK=98):
    """
    Wing loss for facial landmark detection.

    Uses logarithmic scaling for small errors (smooth near zero) and
    linear scaling for large errors (robust to outliers).

    Args:
        y_true: Ground truth landmarks (batch, N_LANDMARK*2)
        y_pred: Predicted landmarks (batch, N_LANDMARK*2)
        w: Wing width parameter
        epsilon: Wing curvature parameter
        N_LANDMARK: Number of landmarks
    """
    y_pred = y_pred.reshape(-1, N_LANDMARK, 2)
    y_true = y_true.reshape(-1, N_LANDMARK, 2)
    x = y_true - y_pred
    c = w * (1.0 - math.log(1.0 + w / epsilon))
    absolute_x = torch.abs(x)
    losses = torch.where(
        w > absolute_x, w * torch.log(1.0 + absolute_x / epsilon), absolute_x - c
    )
    return torch.mean(torch.sum(losses, axis=[1, 2]), axis=0)
