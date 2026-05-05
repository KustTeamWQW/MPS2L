import json
import torch
from tqdm import tqdm

# 行为GT，列为Pred，和Wz讲混淆矩阵的视频不一样
class ConfusionMatrix(object):
    def __init__(self, num_classes):
        self.num_classes = num_classes
        self.mat = None

    def update(self, a, b):
        n = self.num_classes
        if self.mat is None:
            # 创建混淆矩阵
            self.mat = torch.zeros((n, n), dtype=torch.int64, device=a.device)
        with torch.no_grad():
            # 寻找GT中为目标的像素索引
            k = (a >= 0) & (a < n) # 这个是去掉类似255这种填充的
            # 统计像素真实类别a[k]被预测成类别b[k]的个数(这里的做法很巧妙)
            inds = n * a[k].to(torch.int64) + b[k] # 视频里讲展平后便于计算混淆矩阵
            self.mat += torch.bincount(inds, minlength=n**2).reshape(n, n) # 统计直方图reshape即可得到混淆矩阵
    
    def conpute(self):
        h = self.mat.float()
        acc = torch.diag(h).sum() / h.sum()
        precision = torch.diag(h) / h.sum(1) # 计算每个类别的准确率
        recall = torch.diag(h) / h.sum(0) # 计算每个类别的召回率
        iou = torch.diag(h) / (h.sum(1) + h.sum(0) - torch.diag(h)) # 计算每个类别预测与真实目标的iou
        f1_score = 2 * (precision * recall) / (precision + recall)

        row_sum, col_sum = h.sum(0), h.sum(1)
        pc = torch.sum(torch.tensor([ row_sum[i]*col_sum[i] for i in range(h.shape[0]) ])) / (h.sum()**2)
        kappa = (h.diag().sum()/h.sum()-pc)/(1-pc)
        
        return {
            'acc':round(acc.item() * 100, 2),
            'precision':['{:.2f}'.format(i) for i in (precision * 100).tolist()],
            'recall':['{:.2f}'.format(i) for i in (recall * 100).tolist()],
            'iou':['{:.2f}'.format(i) for i in (iou * 100).tolist()],
            # 'miou':iou.mean().item() * 100,
            'f1_score':['{:.2f}'.format(i) for i in (f1_score * 100).tolist()],
            'kappa':round(kappa.item()*100, 2)
        }    


def evaluate(model, data_loader, device, epoch):
    model.eval()
    confmat = ConfusionMatrix(num_classes=2)
    data_loader = tqdm(data_loader, position=0)
    data_loader.desc = "[epoch {} val]".format(epoch)
    
    with torch.no_grad():
        for data in data_loader:
            t1, t2, label = data
            label = label.to(device)
            pred = model(t1.to(device), t2.to(device))
            confmat.update(label.flatten(), pred.argmax(1).flatten())
            
    return confmat.conpute()

def val_one_epoch(model, criterion, data_loader, device, epoch):
    model.eval()
    confmat = ConfusionMatrix(num_classes=2)
    data_loader = tqdm(data_loader, position=0)
    mean_loss = torch.zeros(1).to(device)
    
    with torch.no_grad():
        for step, data in enumerate(data_loader):
            t1, t2, label = data
            label = label.to(device)
            pred = model(t1.to(device), t2.to(device))
            loss = criterion(pred, label)
            confmat.update(label.flatten(), pred.argmax(1).flatten())

            mean_loss = (mean_loss * step + loss.detach()) / (step + 1)
            data_loader.desc = "[epoch {} val] mean loss {}".format(epoch, round(mean_loss.item(), 3))
            


    return mean_loss, confmat.conpute()

# self-train model的输出要包含loss, criterion把loss剔出来就行
def train_one_epoch(model, criterion, optimizer, scheduler, data_loader, device, epoch, scaler=None):
    model.train()
    data_loader = tqdm(data_loader, position=0)
    mean_loss = torch.zeros(1).to(device)
    optimizer.zero_grad()
    
    for step, data in enumerate(data_loader):
        t1, t2, label = data
        label = label.to(device)
        
        if scaler is not None:
            with torch.cuda.amp.autocast():
                pred = model(t1.to(device), t2.to(device))
                loss = criterion(pred, label)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            pred = model(t1.to(device), t2.to(device))
            loss = criterion(pred, label)
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
        mean_loss = (mean_loss * step + loss.detach()) / (step + 1)
        data_loader.desc = "[epoch {} train] mean loss {}".format(epoch, round(mean_loss.item(), 3))
        if scheduler: # warm up
            scheduler.step() 
    # if scheduler:
        # scheduler.step()

    return mean_loss

def mim_train_one_epoch(model, optimizer, scheduler, data_loader, device, epoch, scaler=None):
    model.train()
    data_loader = tqdm(data_loader, position=0)
    mean_loss = torch.zeros(1).to(device)
    optimizer.zero_grad()
    
    for step, data in enumerate(data_loader):
        t1, t2, _ = data
        if scaler is not None:
            with torch.cuda.amp.autocast():
                loss = model(t1.to(device), t2.to(device))
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss = model(t1.to(device), t2.to(device))
            # loss = model(t1.to(device)) + model(t2.to(device))
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
        mean_loss = (mean_loss * step + loss.detach()) / (step + 1)
        data_loader.desc = "[epoch {} train] mean loss {}".format(epoch, round(mean_loss.item(), 3))
        if scheduler: # warm up
            scheduler.step() 
    # if scheduler:
    #     scheduler.step()

    return mean_loss

import torch.nn.functional as F
def regression_loss(x, y):
    x = F.normalize(x, dim=1)
    y = F.normalize(y, dim=1)
    return 2 - 2 * (x * y).sum(dim=-1)

def byol_train_one_epoch(model, optimizer, scheduler, data_loader, device, epoch, scaler=None):
    data_loader = tqdm(data_loader, position=0)
    mean_loss = torch.zeros(1).to(device)
    optimizer.zero_grad()

    for step, data in enumerate(data_loader):
        t1v1, t1v2, t2v1, t2v2 = data
        t1v1, t1v2, t2v1, t2v2 = t1v1.to(device), t1v2.to(device), t2v1.to(device), t2v2.to(device)

        pt1v1 = model['predictor'](model['online_network'](t1v1))
        pt1v2 = model['predictor'](model['online_network'](t1v2))
        pt2v1 = model['predictor'](model['online_network'](t2v1))
        pt2v2 = model['predictor'](model['online_network'](t2v2))
        with torch.no_grad():
            tt1v1 = model['target_network'](t1v1)
            tt1v2 = model['target_network'](t1v2)
            tt2v1 = model['target_network'](t2v1)
            tt2v2 = model['target_network'](t2v2)
        loss = regression_loss(pt1v1, tt1v1)        
        loss += regression_loss(pt1v2, tt1v2)        
        loss += regression_loss(pt2v1, tt2v1)        
        loss += regression_loss(pt2v2, tt2v2)        
        loss = loss.mean()
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        with torch.no_grad():
            m = 0.996
            for param_q, param_k in zip(model['online_network'].parameters(), model['target_network'].parameters()):
                param_k.data = param_k.data * m + param_q.data * (1. - m)
        mean_loss = (mean_loss * step + loss.detach()) / (step + 1)
        data_loader.desc = "[epoch {} train] mean loss {}".format(epoch, round(mean_loss.item(), 3))
    
    return mean_loss

def siam_train_one_epoch(model, optimizer, scheduler, data_loader, device, epoch, scaler=None):
    data_loader = tqdm(data_loader, position=0)
    mean_loss = torch.zeros(1).to(device)
    optimizer.zero_grad()
    criterion = torch.nn.CosineSimilarity(dim=1)
    for step, data in enumerate(data_loader):
        t1v1, t1v2, t2v1, t2v2 = data
        t1v1, t1v2, t2v1, t2v2 = t1v1.to(device), t1v2.to(device), t2v1.to(device), t2v2.to(device)
        pt1v1, pt1v2, zt1v1, zt1v2 = model(t1v1, t1v2)
        pt2v1, pt2v2, zt2v1, zt2v2 = model(t2v1, t2v2)
        loss = -(criterion(pt1v1, zt1v2).mean() + criterion(pt1v2, zt1v1).mean())
        loss += -(criterion(pt2v1, zt2v2).mean() + criterion(pt2v2, zt2v1).mean())
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        mean_loss = (mean_loss * step + loss.detach()) / (step + 1)
        data_loader.desc = "[epoch {} train] mean loss {}".format(epoch, round(mean_loss.item(), 3))
    return mean_loss


def create_lr_scheduler(optimizer,
                        num_step: int,
                        epochs: int,
                        warmup=True,
                        warmup_epochs=1,
                        warmup_factor=1e-3):
    assert num_step > 0 and epochs > 0
    if warmup is False:
        warmup_epochs = 0

    def f(x):
        """
        根据step数返回一个学习率倍率因子，
        注意在训练开始之前，pytorch会提前调用一次lr_scheduler.step()方法
        """
        if warmup is True and x <= (warmup_epochs * num_step):
            alpha = float(x) / (warmup_epochs * num_step)
            # warmup过程中lr倍率因子从warmup_factor -> 1
            return warmup_factor * (1 - alpha) + alpha
        else:
            # warmup后lr倍率因子从1 -> 0
            # 参考deeplab_v2: Learning rate policy
            return (1 - (x - warmup_epochs * num_step) / ((epochs - warmup_epochs) * num_step)) ** 0.9

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=f)


def get_optimizer(name, parameters, lr, weight_decay=0.0, momentum=None):
    if name == 'SGD':
        optimizer = torch.optim.SGD(parameters, lr=lr, weight_decay=weight_decay, momentum=momentum)
    elif name == 'Adam':
        optimizer = torch.optim.Adam(parameters, lr=lr, weight_decay=weight_decay)
    elif name == 'AdamW':
        optimizer = torch.optim.AdamW(parameters, lr=lr, weight_decay=weight_decay)

    return optimizer

def get_criterion(name, device, weight=None):
    if weight is not None:
        weight = torch.Tensor(json.loads(weight)).to(device)

    if name == 'CE':
        criterion = torch.nn.CrossEntropyLoss(weight=weight)

    return criterion

def get_model(name, pretrain=False, path=None, **kwargs):
    if name == 'snunet':
        from models.snunet import UperNet as SNUNet
        model = SNUNet()
        weights_path = ''
    elif name == 'fc_ef':
        from models.fc_ef import UNet
        model = UNet(in_ch=6, out_ch=2)
        weights_path = ''
    elif name == 'siamunet_conc':
        from models.siamunet_conc import SiamUNet_conc
        model = SiamUNet_conc(in_ch=3, out_ch=2)
        weights_path = ''
    elif name == 'siamunet_diff':
        from models.siamunet_diff import SiamUNet_diff
        model = SiamUNet_diff(in_ch=3, out_ch=2)
        weights_path = ''
    elif name == 'changeformer':
        from models.changeformer import ChangeFormerV6
        model = ChangeFormerV6()
        weights_path = ''
    # elif name == 'stanet':
    #     from models.stanet import STANet
    #     model = STANet(in_ch=3)
    #     weights_path = ''
    elif name == 'bit':
        from models.bit import BIT
        model = BIT(in_ch=3, out_c=2)
        weights_path = ''
    elif name == 'cdnet':
        from models.cdnet import CDNet
        model = CDNet(in_ch=6, out_ch=2)
        weights_path = ''
    elif name == 'ussfcnet':
        from models.ussfcnet import USSFCNet
        model = USSFCNet()
        weights_path = ''
    elif name == 'mpnet':
        from models.mpcdnet import MPNet
        stage = kwargs.get('stage')
        model = MPNet(stage=stage)
        if stage != 'Early':
            model.mask_ratio = 0.5
            for para in model.encoder.layers[0].parameters():
                para.requires_grad = False
            for para in model.encoder.layers[1].parameters():
                para.requires_grad = False
        else:
            for para in model.encoder.ex_layers.parameters():
                para.requires_grad = False
        model.encoder.ex_ratio = json.loads(kwargs.get('ex_ratio'))
        weights_path = ''
    elif name == 'mpcdnet':
        from models.mpcdnet import MPCDNet
        model = MPCDNet()
        is_frozen = kwargs.get('is_frozen')
        if is_frozen:
            for para in model.encoder.layers[0].parameters():
                para.requires_grad = False
            for para in model.encoder.layers[1].parameters():
                para.requires_grad = False
        weights_path = ''
    elif name == 'mae':
        from models.mae import MaskedAutoencoderViT
        model = MaskedAutoencoderViT()
        weights_path = ''
    elif name == 'cd_mae':
        from models.mae import CDMAE
        model = CDMAE()
        weights_path = ''
    elif name == 'byol':
        from models.byol import ResNet18, MLPHead
        online_network = ResNet18()
        predictor = MLPHead(in_channels=online_network.projetion.net[-1].out_features)
        target_network = ResNet18()
        model = {
            'online_network':online_network,
            'predictor':predictor,
            'target_network':target_network
        }
    elif name == 'cd-byol':
        from models.byol import CDBYOL
        model = CDBYOL()
        weights_path = ''
    elif name == 'siamsim':
        from models.siamsim import SimSiam
        model = SimSiam()
        weights_path = ''
    elif name == 'cd-siam':
        from models.siamsim import CDSiam
        model = CDSiam()
        weights_path = ''

    if pretrain:
        if path:
            weights_path = path
        pretrain_weights = torch.load(weights_path, map_location=torch.device('cpu'))
        # model_weight = model.state_dict()
        # updated_dict = {k: v for k, v in pretrain_weights.items() if k in model_weight}
        # model.load_state_dict(updated_dict, strict=False)
        model.load_state_dict(pretrain_weights, strict=True)
        # print('pretrain')

    return model

