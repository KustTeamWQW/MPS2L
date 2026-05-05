import torch

# Focal Loss
# https://zhuanlan.zhihu.com/p/562641889
# https://zhuanlan.zhihu.com/p/655659598
class FocalLoss(torch.nn.Module):
    def __init__(self, gamma: float = 0., alpha: torch.Tensor = None):
        super(FocalLoss, self).__init__()
        self.gamma = gamma
        self.alpha = alpha  # 常数或[num_classes, 1]

    def forward(self, pred_logit: torch.Tensor, label: torch.Tensor) -> torch.Tensor:
        # pred_logit [B, C]  or  [B, C, X1, X2, ...]
        # label [B, 1]  or  [B, X1, X2, ...]
        B, C = pred_logit.shape[:2]  # batch size and number of categories
        if pred_logit.dim() > 2:
            # e.g. pred_logit.shape is [B, C, X1, X2]   
            pred_logit = pred_logit.reshape(B, C, -1)  # [B, C, X1, X2] => [B, C, X1*X2]
            pred_logit = pred_logit.transpose(1, 2)    # [B, C, X1*X2] => [B, X1*X2, C]
            pred_logit = pred_logit.reshape(-1, C)   # [B, X1*X2, C] => [B*X1*X2, C]   set N = B*X1*X2
        label = label.reshape(-1)  # [N, 1]

        log_p = torch.log_softmax(pred_logit, dim=-1)  # [N, C]
        log_p = log_p.gather(1, label[:, None]).squeeze()  # [N,]
        p = torch.exp(log_p)  # [N,]
        
        if self.alpha is None:
            alpha = torch.ones(label.shape[0])
        else:
            alpha = self.alpha.gather(0, label)  # [N,]
        
        loss = -1 * alpha * torch.pow(1 - p, self.gamma) * log_p

        return loss.sum() / alpha.sum()


# Dice loss & f1 score
# 无ignore_pix且分类数为2的简单版本，只计算前景
def compute_dice(pred_, target_, epsilon):
    temp_pred = pred_.flatten()
    temp_target = target_.flatten().float()

    inter = torch.dot(temp_pred, temp_target)
    sets_sum = torch.sum(temp_pred) + torch.sum(temp_target)
    if sets_sum == 0:
        sets_sum = 2 * inter

    return (2 * inter + epsilon) / (sets_sum + epsilon)

class DiceLoss(torch.nn.Module):
    def __init__(self, epsilon: float=1e-6):
        super(DiceLoss, self).__init__()
        self.epsilon = epsilon

    def forward(self, pred, target):
        batch_size = pred.shape[0]
        # pred [B, 2, W, H] -> channel_select:[B, 1, W, H]
        # target [B, W, H] -> one_hot:[B, W, H, 2] -> channel_select:[B, 1, W, H]
        pred_ = torch.softmax(pred, dim=1)[:, 1, ...]
        target_ = torch.nn.functional.one_hot(target, 2).permute(0, 3, 1, 2)[:, 1, ...]

        dice_loss_sum = torch.sum(torch.tensor([ compute_dice(pred_[i], target_[i], self.epsilon) for i in range(batch_size) ]))

        return 1 - dice_loss_sum/batch_size


# IoU loss
# 1-iou，只计算前景iou
class IouLoss():
    def __init__(self):
        pass
    def __call__(self, comfusion_matrix):
        h = comfusion_matrix.float()
        iou = torch.diag(h) / (h.sum(1) + h.sum(0) - torch.diag(h))
        
        return 1-iou[1]


class FocalAndDice():
    def __init__(self, alpha=None, gamma=0.):
        self.focal_fn = FocalLoss(alpha=alpha, gamma=gamma)
        self.dice_fn = DiceLoss()

    def __call__(self, pred, target):
        return self.focal_fn(pred, target) + self.dice_fn(pred, target)